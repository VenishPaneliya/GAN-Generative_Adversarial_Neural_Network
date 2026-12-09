# Atelier Latent: a conditional GAN for Fashion-MNIST

Generate 28×28 clothing images and choose what to make: a sneaker, a dress, a bag. The project has three parts:

- **`backend/`**: a Python package with the model, a training CLI, and a FastAPI inference service.
- **`frontend/`**: a React + TypeScript web app for generating images, morphing between them and reading the training curves.
- **Docker Compose**: one command runs the stack behind nginx.

This started as a single Colab notebook (kept, unchanged, in [`legacy/`](legacy/colab_notebook_export.py)). Version 2 rebuilds it as an application. See [What changed from v1](#what-changed-from-v1).

```
┌────────────┐  /api/*   ┌──────────────────────┐   loads   ┌──────────────────────┐
│  React UI  │ ────────► │  FastAPI (uvicorn)   │ ◄──────── │ artifacts/           │
│  (nginx)   │ ◄──────── │  GeneratorService    │           │  generator.keras     │
└────────────┘   JSON +  └──────────────────────┘           │  metadata.json       │
                 PNG data URIs                               │  samples/epoch_*.png │
                                                             └──────────▲───────────┘
                                                  python -m fashiongan.ml.train
```

## Quick start (local development)

You need Python 3.11–3.13 and Node 20+.

```bash
# 1. Backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 2. Train (writes backend/artifacts/). Each epoch is saved, so you can stop at any time.
python -m fashiongan.ml.train --epochs 30

# 3. Serve the API on :8000 (interactive docs at http://localhost:8000/api/docs)
uvicorn fashiongan.api.main:app --app-dir src --reload

# 4. Frontend, in a second terminal, at http://localhost:5173 (proxies /api to :8000)
cd frontend
npm install
npm run dev
```

Without a trained model the API still starts. It serves a randomly initialised generator and the UI shows a warning banner, so you can work on the frontend before training. Set `GAN_ALLOW_UNTRAINED=false` in production to refuse to start instead.

> **Training speed.** TensorFlow has not supported GPUs on native Windows since 2.10. On a laptop CPU an epoch (70k images) takes about 10 minutes. With a CUDA GPU (Linux, or WSL2 on Windows) it takes seconds. Recognisable clothes appear after about 5 epochs; 20–30 epochs look good.

## Production (Docker)

```bash
docker compose run --rm trainer          # optional: train inside Docker → backend/artifacts
docker compose up --build -d             # UI + API at http://localhost:8080
```

- `frontend` is nginx (unprivileged). It serves the built app with security headers and long-lived caching for hashed assets, and proxies `/api` to `backend`. Browser and API share one origin, so CORS is not needed.
- `backend` is uvicorn running as a non-root user, with a health check. It mounts `backend/artifacts` read-only.
- Scale by running more `backend` containers. Each process holds its own copy of TensorFlow, so add containers rather than uvicorn workers.
- On Linux, the trainer container runs as UID 10001. If it cannot write to `backend/artifacts`, run `sudo chown 10001 backend/artifacts` first.

## Training CLI

```
python -m fashiongan.ml.train [--epochs 30] [--batch-size 128] [--g-lr 2e-4] [--d-lr 2e-4]
                              [--label-smoothing 0.1] [--seed 42] [--output-dir artifacts]
                              [--limit N] [--resume]
```

| Output | Purpose |
| --- | --- |
| `generator.keras` | The served model. It uses only built-in layers, so it loads with no custom code. |
| `discriminator.keras` | Needed only to resume training. |
| `metadata.json` | Epochs trained, loss and diversity history, config. It is written last, so it marks a complete save. |
| `samples/epoch_NNN.png` | A 10×10 grid with one row per class. Each column uses the same noise, so the rows show the class label at work. |

Each epoch logs **diversity**: the average within-class pixel standard deviation of 640 fixed samples. Compare it to the real-data value logged at the start (about 0.19). If it drops towards 0, the generator is collapsing, even when the losses look healthy. The UI's Training Ledger shows both numbers.

`--resume` continues from the saved models and adds `--epochs` more. Optimizer moments restart, which is harmless. Ctrl+C keeps the last completed epoch.

## Evaluating a model

GAN losses say little about image quality, so there is a separate scoring command:

```bash
python -m fashiongan.ml.evaluate --model-dir artifacts
```

It trains a small Fashion-MNIST classifier once (the "judge", cached as `judge.keras`, about 89% accurate on real test images). It then generates 1,000 images per class and reports:

| Metric | Meaning | Best possible |
| --- | --- | --- |
| Conditional accuracy | How often the judge recognises the class that was asked for | About the judge's own accuracy on real images |
| Fréchet distance | Distance between generated and real images in the judge's feature space (FID-style). Compare runs of this project with it, not published FID numbers | The "floor": two halves of the real set |
| Diversity | Within-class pixel variety | The real-data value (about 0.19) |

It also gives per-class accuracy, the class each one is most often mistaken for, and diversity. The results are written to `evaluation.json` and `evaluation_grid.png`. Shirt, Pullover and T-shirt/top score lowest. Even real images of these classes are often confused with each other.

## API

All endpoints are under `/api/v1`. The OpenAPI docs are at `/api/docs`.

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness and whether the model is loaded and trained |
| GET | `/model` | Classes, latent size, training history, server limits |
| POST | `/generate` | `{count, class_id?, seed?, truncation?}` → PNG data URIs |
| POST | `/interpolate` | `{seed_start, seed_end, class_start, class_end, steps}` → frames |

```bash
curl -s localhost:8000/api/v1/generate -H 'content-type: application/json' \
     -d '{"count": 4, "class_id": 7, "seed": 42}'
```

Generation is deterministic: image `i` of a batch uses seed `seed + i`. Any single image can therefore be reproduced, or used as a morph endpoint, from its own seed.

### Configuration (environment variables)

| Variable | Default | |
| --- | --- | --- |
| `GAN_MODEL_DIR` | `artifacts` | Directory with `generator.keras` and `metadata.json` |
| `GAN_ALLOW_UNTRAINED` | `true` | Serve random weights when no model exists. Use `false` in production. |
| `GAN_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated list; empty disables CORS |
| `GAN_MAX_IMAGES` / `GAN_MAX_FRAMES` | `64` / `48` | Per-request limits |
| `GAN_LOG_LEVEL` | `INFO` | |
| `GAN_ENABLE_DOCS` | `true` | Expose `/api/docs` |

## Model

A **conditional DCGAN**: both networks receive the clothing class.

- **Generator.** Input: noise (128) plus a one-hot class vector → Dense(64) embedding. These are concatenated, then Dense → 7×7×128 → ConvTranspose 64 (14×14) → ConvTranspose 32 (28×28) → Conv 1, tanh. Each layer uses BatchNorm and LeakyReLU.
- **Discriminator.** The image plus the class projected to a 28×28 channel → Conv 64/s2 → Conv 128/s2 (LeakyReLU, Dropout 0.3) → **minibatch standard deviation** → Conv 128 → a single logit.
- **Why minibatch stddev.** Without it the discriminator judges each image on its own. The first trained model learned to ignore its noise and drew exactly one garment per class (intra-class mode collapse), with diversity 0.013 against 0.190 for real data. The extra feature map tells D how varied a batch is, so a batch of identical fakes is easy to reject.
- **Training.** Adam (2e-4, β₁ = 0.5), non-saturating BCE loss computed from logits, and one-sided label smoothing (real = 0.9). Each step makes one generator forward pass and uses it for both updates.
- **Why one-hot instead of an Embedding layer.** A Dense layer on a one-hot vector is the same as an embedding lookup, but it also accepts *blended* labels. That is what lets the Morph view turn a sneaker into an ankle boot.
- **Serving extras.** The truncation trick (resampling noise beyond ±kσ gives cleaner, less varied output) and spherical interpolation in latent space (straight lines cut through low-density regions and give washed-out frames).

## Development

```bash
cd backend  && ruff check . && ruff format --check . && pytest   # 26 tests, about 1 min on CPU
cd frontend && npm run typecheck && npm test && npm run build
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs both suites and builds the Docker images on every push and pull request.

```
backend/
  src/fashiongan/ml/    config, data, models, trainer, metrics, artifacts, imaging,
                        train (CLI), evaluate (CLI)
  src/fashiongan/api/   main (app factory), routes, schemas, service, settings
  tests/
frontend/
  src/components/       Masthead, Studio, ContactSheet, Morph, Ledger
  src/lib/              grid layout, seeds, PNG export
legacy/                 the original Colab notebook export
```

## What changed from v1

The original notebook could only run in Colab: it used `!pip` lines and a Google Drive mount. It also had several bugs, which v2 fixes:

| v1 issue | Fix in v2 |
| --- | --- |
| Noise had shape `(128, 128, 1)` and went into `Dense(input_dim=128)`: the wrong rank | Noise is `(batch, latent_dim)` |
| The fake batch was hardcoded to 128, so it did not match the last real batch of 96 | Equal batches, sized from the input |
| The monitor sampled *uniform* noise while training used normal noise | One noise function, shared everywhere |
| The 4×4 preview indexed `imgs[(r+1)*(c+1)-1]`, which repeats and skips images | Proper grid tiling |
| `tensorflow-gpu` (deprecated), Colab Drive paths | Pinned requirements, configurable paths |
| No control over what is generated | Class-conditional generation, seeds, truncation, morphing |
| Weights only (`.h5`) that needed the model code to load | A self-contained `.keras` model and metadata, saved atomically every epoch |
| No way to tell whether training was working | Per-epoch D accuracy and a diversity metric that catches mode collapse |
