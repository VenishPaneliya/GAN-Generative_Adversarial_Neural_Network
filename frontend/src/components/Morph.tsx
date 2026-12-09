import { useCallback, useEffect, useRef, useState } from "react";
import { api, isAbort } from "../api";
import { downloadSheet, parseSeed, randomSeed } from "../lib/sheet";
import type { Endpoint, Frame, ModelInfo } from "../types";

interface Props {
  model: ModelInfo;
  endpoints: { a: Endpoint; b: Endpoint };
  onChange: (next: { a: Endpoint; b: Endpoint }) => void;
}

function EndpointCard({
  slot,
  value,
  model,
  onChange,
}: {
  slot: "A" | "B";
  value: Endpoint;
  model: ModelInfo;
  onChange: (e: Endpoint) => void;
}) {
  const [seedText, setSeedText] = useState(String(value.seed));
  useEffect(() => setSeedText(String(value.seed)), [value.seed]);
  const invalid = parseSeed(seedText) == null;

  return (
    <div className="endpoint">
      <span className="endpoint__slot">{slot}</span>
      <label className="field">
        <span className="label">Cloth</span>
        <select value={value.class_id} onChange={(e) => onChange({ ...value, class_id: Number(e.target.value) })}>
          {model.classes.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span className="label">Seed</span>
        <span className="seed">
          <input
            type="text"
            inputMode="numeric"
            value={seedText}
            aria-invalid={invalid}
            onChange={(e) => {
              setSeedText(e.target.value);
              const s = parseSeed(e.target.value);
              if (s != null) onChange({ ...value, seed: s });
            }}
          />
          <button
            type="button"
            className="icon-btn"
            aria-label={`Roll seed ${slot}`}
            onClick={() => onChange({ ...value, seed: randomSeed() })}
          >
            ⚄
          </button>
        </span>
      </label>
    </div>
  );
}

export function Morph({ model, endpoints, onChange }: Props) {
  const [steps, setSteps] = useState(Math.min(24, model.max_frames));
  const [frames, setFrames] = useState<Frame[]>([]);
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inflight = useRef<AbortController | null>(null);

  const run = useCallback(async () => {
    inflight.current?.abort();
    const ctrl = new AbortController();
    inflight.current = ctrl;
    setBusy(true);
    setError(null);
    try {
      const res = await api.interpolate(
        {
          seed_start: endpoints.a.seed,
          seed_end: endpoints.b.seed,
          class_start: endpoints.a.class_id,
          class_end: endpoints.b.class_id,
          steps,
          truncation: null,
        },
        ctrl.signal,
      );
      setFrames(res.frames);
      setPos(0);
      setPlaying(true);
    } catch (err) {
      if (!isAbort(err)) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (inflight.current === ctrl) setBusy(false);
    }
  }, [endpoints, steps]);

  // Re-thread automatically when the endpoints change (e.g. pinned from the contact sheet).
  useEffect(() => {
    const id = setTimeout(() => void run(), 250);
    return () => clearTimeout(id);
  }, [run]);

  // Ping-pong playback.
  const dir = useRef(1);
  useEffect(() => {
    if (!playing || frames.length < 2) return;
    const id = setInterval(() => {
      setPos((p) => {
        let next = p + dir.current;
        if (next >= frames.length || next < 0) {
          dir.current *= -1;
          next = p + dir.current;
        }
        return next;
      });
    }, 90);
    return () => clearInterval(id);
  }, [playing, frames.length]);

  useEffect(() => () => inflight.current?.abort(), []);

  const current = frames[Math.min(pos, frames.length - 1)];
  const nameOf = (id: number) => model.classes[id]?.name ?? String(id);

  return (
    <section className="section" id="morph" aria-labelledby="morph-title">
      <div className="section__head">
        <span className="section__num">II.</span>
        <h2 id="morph-title">The Morph</h2>
        <p>
          A walk through latent space: the noise travels along a great circle while the cloth label
          blends from one class into the other.
        </p>
      </div>

      <div className="morph">
        <div className="morph__ends">
          <EndpointCard slot="A" value={endpoints.a} model={model} onChange={(a) => onChange({ ...endpoints, a })} />
          <EndpointCard slot="B" value={endpoints.b} model={model} onChange={(b) => onChange({ ...endpoints, b })} />
          <label className="field">
            <span className="label">
              Frames <output>{steps}</output>
            </span>
            <input
              type="range"
              min={2}
              max={model.max_frames}
              value={steps}
              onChange={(e) => setSteps(Number(e.target.value))}
            />
          </label>
          <button
            className="link-btn"
            onClick={() => onChange({ a: endpoints.b, b: endpoints.a })}
            title="Swap A and B"
          >
            ⇄ Swap ends
          </button>
          {error && (
            <p className="hint hint--error" role="alert">
              {error}
            </p>
          )}
        </div>

        <div className={`morph__stage ${busy ? "is-busy" : ""}`}>
          <figure className="viewer">
            {current ? <img src={current.image} alt="Interpolation frame" /> : <div className="viewer__blank" />}
            <figcaption>
              <span>{nameOf(endpoints.a.class_id)}</span>
              <span className="mono">t = {current ? current.t.toFixed(2) : "—"}</span>
              <span>{nameOf(endpoints.b.class_id)}</span>
            </figcaption>
          </figure>
          <div className="scrub">
            <button
              className="icon-btn"
              onClick={() => setPlaying((p) => !p)}
              aria-label={playing ? "Pause" : "Play"}
              disabled={frames.length < 2}
            >
              {playing ? "❚❚" : "▶"}
            </button>
            <input
              type="range"
              min={0}
              max={Math.max(0, frames.length - 1)}
              value={pos}
              aria-label="Frame"
              onChange={(e) => {
                setPlaying(false);
                setPos(Number(e.target.value));
              }}
            />
            <button
              className="link-btn"
              disabled={!frames.length}
              onClick={() => void downloadSheet(frames.map((f) => f.image), "atelier-latent-morph.png", 112, 6)}
            >
              Strip ↓
            </button>
          </div>
          <ol className="strip" aria-label="All frames">
            {frames.map((f, i) => (
              <li key={f.index}>
                <button
                  className={i === pos ? "is-on" : ""}
                  onClick={() => {
                    setPlaying(false);
                    setPos(i);
                  }}
                  aria-label={`Frame ${i + 1}`}
                >
                  <img src={f.image} alt="" />
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}
