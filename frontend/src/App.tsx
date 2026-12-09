import { useCallback, useEffect, useState } from "react";
import { api, isAbort } from "./api";
import { Ledger } from "./components/Ledger";
import { Masthead } from "./components/Masthead";
import { Morph } from "./components/Morph";
import { Studio } from "./components/Studio";
import type { Endpoint, ModelInfo } from "./types";

export default function App() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [endpoints, setEndpoints] = useState<{ a: Endpoint; b: Endpoint }>({
    a: { seed: 7, class_id: 7 },
    b: { seed: 2024, class_id: 9 },
  });

  const loadModel = useCallback((signal?: AbortSignal) => {
    setModelError(null);
    api
      .model(signal)
      .then(setModel)
      .catch((err: unknown) => {
        if (!isAbort(err)) setModelError(err instanceof Error ? err.message : String(err));
      });
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    loadModel(ctrl.signal);
    return () => ctrl.abort();
  }, [loadModel]);

  const pin = useCallback((slot: "a" | "b", endpoint: Endpoint) => {
    setEndpoints((prev) => ({ ...prev, [slot]: endpoint }));
    document.getElementById("morph")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  return (
    <div className="page">
      <Masthead model={model} />

      {modelError && (
        <div className="banner banner--error" role="alert">
          <span>{modelError}</span>
          <button className="link-btn" onClick={() => loadModel()}>
            Retry
          </button>
        </div>
      )}
      {model && !model.trained && (
        <div className="banner" role="status">
          No trained model is loaded, so the generator is producing noise. Train one with{" "}
          <code>python -m fashiongan.ml.train</code> and restart the API.
        </div>
      )}

      {model && (
        <main>
          <Studio model={model} onPin={pin} />
          <Morph model={model} endpoints={endpoints} onChange={setEndpoints} />
          <Ledger model={model} />
        </main>
      )}
      {!model && !modelError && <p className="loading-line">Threading the needle…</p>}

      <footer className="colophon">
        <span>Atelier Latent · conditional DCGAN on Fashion-MNIST · 28×28 grayscale</span>
        <a href="/api/docs" target="_blank" rel="noreferrer">
          API reference ↗
        </a>
      </footer>
    </div>
  );
}
