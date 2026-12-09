import { useState } from "react";
import { downloadSheet, gridDims } from "../lib/sheet";
import type { Endpoint, GenerateResponse } from "../types";

interface Props {
  result: GenerateResponse | null;
  busy: boolean;
  onPin: (slot: "a" | "b", endpoint: Endpoint) => void;
  onReuseSeed: (seed: number) => void;
}

export function ContactSheet({ result, busy, onPin, onReuseSeed }: Props) {
  const [saving, setSaving] = useState(false);
  const images = result?.images ?? [];
  const { cols } = gridDims(images.length);

  const save = async () => {
    if (!result) return;
    setSaving(true);
    try {
      await downloadSheet(
        images.map((i) => i.image),
        `atelier-latent-${result.seed}.png`,
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className={`sheet ${busy ? "is-busy" : ""}`} aria-busy={busy}>
      <div className="sheet__bar">
        <span>
          Batch seed{" "}
          {result ? (
            <button className="link-btn mono" onClick={() => onReuseSeed(result.seed)} title="Use this seed">
              {result.seed}
            </button>
          ) : (
            "—"
          )}
        </span>
        <span>{images.length} pcs</span>
        <button className="link-btn" onClick={save} disabled={!result || saving}>
          {saving ? "Saving…" : "Download sheet ↓"}
        </button>
      </div>

      {images.length === 0 ? (
        <div className="sheet__empty">{busy ? "Cutting the first batch…" : "Nothing cut yet."}</div>
      ) : (
        <ol className="sheet__grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
          {images.map((img, i) => (
            <li
              key={`${result!.seed}-${img.index}`}
              className="tile"
              style={{ animationDelay: `${Math.min(i, 40) * 18}ms` }}
            >
              <img src={img.image} alt={`Generated ${img.label}`} width={28} height={28} />
              <div className="tile__cap">
                <span>No.{String(img.index + 1).padStart(2, "0")}</span>
                <span>{img.label}</span>
              </div>
              <div className="tile__actions">
                <button onClick={() => onPin("a", { seed: img.seed, class_id: img.class_id })} title="Use as morph start">
                  A
                </button>
                <button onClick={() => onPin("b", { seed: img.seed, class_id: img.class_id })} title="Use as morph end">
                  B
                </button>
              </div>
            </li>
          ))}
        </ol>
      )}
      <p className="hint">Hover a piece and press A or B to send it to the morph.</p>
    </div>
  );
}
