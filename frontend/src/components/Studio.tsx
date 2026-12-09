import { useCallback, useEffect, useRef, useState } from "react";
import { api, isAbort } from "../api";
import { parseSeed, randomSeed } from "../lib/sheet";
import type { Endpoint, GenerateResponse, ModelInfo } from "../types";
import { ContactSheet } from "./ContactSheet";

interface Props {
  model: ModelInfo;
  onPin: (slot: "a" | "b", endpoint: Endpoint) => void;
}

export function Studio({ model, onPin }: Props) {
  const [classId, setClassId] = useState<number | null>(null);
  const [count, setCount] = useState(16);
  const [seedText, setSeedText] = useState("");
  const [truncOn, setTruncOn] = useState(false);
  const [truncation, setTruncation] = useState(1.2);
  const [result, setResult] = useState<GenerateResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inflight = useRef<AbortController | null>(null);

  const seed = parseSeed(seedText);
  const seedInvalid = seed === undefined;
  const maxCount = Math.min(model.max_images, 64);

  const generate = useCallback(async () => {
    if (seedInvalid) return;
    inflight.current?.abort();
    const ctrl = new AbortController();
    inflight.current = ctrl;
    setBusy(true);
    setError(null);
    try {
      const res = await api.generate(
        { count, class_id: classId, seed: seed ?? null, truncation: truncOn ? truncation : null },
        ctrl.signal,
      );
      setResult(res);
    } catch (err) {
      if (!isAbort(err)) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (inflight.current === ctrl) setBusy(false);
    }
  }, [count, classId, seed, seedInvalid, truncOn, truncation]);

  // First batch on arrival, so the page never opens empty. The effect owns its request: if the
  // component unmounts (or StrictMode remounts it) the request is aborted and re-issued.
  const generateRef = useRef(generate);
  generateRef.current = generate;
  useEffect(() => {
    void generateRef.current();
    return () => inflight.current?.abort();
  }, []);

  // "G" generates from anywhere except while typing.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (e.key.toLowerCase() !== "g" || e.metaKey || e.ctrlKey || e.altKey) return;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      void generate();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [generate]);

  return (
    <section className="section" aria-labelledby="studio-title">
      <div className="section__head">
        <span className="section__num">I.</span>
        <h2 id="studio-title">The Cutting Table</h2>
        <p>Choose a class, or leave it to chance, and cut a batch.</p>
      </div>

      <div className="studio">
        <form
          className="controls"
          onSubmit={(e) => {
            e.preventDefault();
            void generate();
          }}
        >
          <fieldset className="field">
            <legend className="label">Cloth</legend>
            <div className="tags" role="radiogroup" aria-label="Clothing class">
              <button
                type="button"
                role="radio"
                aria-checked={classId === null}
                className={`tag ${classId === null ? "is-on" : ""}`}
                onClick={() => setClassId(null)}
              >
                <span className="tag__num">∗</span>Any
              </button>
              {model.classes.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  role="radio"
                  aria-checked={classId === c.id}
                  className={`tag ${classId === c.id ? "is-on" : ""}`}
                  onClick={() => setClassId(c.id)}
                >
                  <span className="tag__num">{String(c.id).padStart(2, "0")}</span>
                  {c.name}
                </button>
              ))}
            </div>
          </fieldset>

          <label className="field">
            <span className="label">
              Pieces <output>{count}</output>
            </span>
            <input
              type="range"
              min={1}
              max={maxCount}
              value={Math.min(count, maxCount)}
              onChange={(e) => setCount(Number(e.target.value))}
            />
          </label>

          <div className="field">
            <label className="label label--check">
              <input type="checkbox" checked={truncOn} onChange={(e) => setTruncOn(e.target.checked)} />
              Truncation <output>{truncOn ? `±${truncation.toFixed(1)}σ` : "off"}</output>
            </label>
            <input
              type="range"
              min={0.5}
              max={3}
              step={0.1}
              value={truncation}
              disabled={!truncOn}
              aria-label="Truncation threshold"
              onChange={(e) => setTruncation(Number(e.target.value))}
            />
            <p className="hint">Lower trims outliers: cleaner pieces, less variety.</p>
          </div>

          <label className="field">
            <span className="label">Seed</span>
            <span className="seed">
              <input
                type="text"
                inputMode="numeric"
                placeholder="random"
                value={seedText}
                aria-invalid={seedInvalid}
                onChange={(e) => setSeedText(e.target.value)}
              />
              <button
                type="button"
                className="icon-btn"
                title="Roll a seed"
                aria-label="Roll a random seed"
                onClick={() => setSeedText(String(randomSeed()))}
              >
                ⚄
              </button>
            </span>
            {seedInvalid && <span className="hint hint--error">Whole number, 0 – 4294967295</span>}
          </label>

          <button className="cta" type="submit" disabled={busy || seedInvalid}>
            {busy ? "Cutting…" : "Cut a batch"}
            <kbd>G</kbd>
          </button>
          {error && (
            <p className="hint hint--error" role="alert">
              {error}
            </p>
          )}
        </form>

        <ContactSheet result={result} busy={busy} onPin={onPin} onReuseSeed={(s) => setSeedText(String(s))} />
      </div>
    </section>
  );
}
