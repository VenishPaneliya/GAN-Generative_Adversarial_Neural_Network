import type { HistoryPoint, ModelInfo } from "../types";

const W = 640;
const H = 220;
const PAD = { l: 40, r: 16, t: 16, b: 28 };

function LossChart({ history }: { history: HistoryPoint[] }) {
  const xs = history.map((h) => h.epoch);
  const ys = history.flatMap((h) => [h.d_loss, h.g_loss]);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMin = Math.min(0, ...ys);
  const yMax = Math.max(...ys) * 1.1 || 1;
  const x = (v: number) => PAD.l + ((v - xMin) / (xMax - xMin || 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => H - PAD.b - ((v - yMin) / (yMax - yMin)) * (H - PAD.t - PAD.b);
  const path = (key: "d_loss" | "g_loss") =>
    history.map((h, i) => `${i ? "L" : "M"}${x(h.epoch).toFixed(1)},${y(h[key]).toFixed(1)}`).join(" ");
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * (yMax - yMin));
  const step = Math.max(1, Math.ceil(xs.length / 8));
  const xTicks = xs.filter((_, i) => i % step === 0 || i === xs.length - 1);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Generator and discriminator loss per epoch">
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="chart__grid" />
          <text x={PAD.l - 8} y={y(t) + 4} textAnchor="end">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      {xTicks.map((t) => (
        <text key={t} x={x(t)} y={H - 8} textAnchor="middle">
          {t}
        </text>
      ))}
      <path d={path("d_loss")} className="chart__line chart__line--d" />
      <path d={path("g_loss")} className="chart__line chart__line--g" />
      {history.length === 1 &&
        (["d_loss", "g_loss"] as const).map((k) => (
          <circle key={k} cx={x(history[0]!.epoch)} cy={y(history[0]![k])} r={4} className={`chart__dot--${k[0]}`} />
        ))}
    </svg>
  );
}

export function Ledger({ model }: { model: ModelInfo }) {
  const { history } = model;
  const last = history.at(-1);
  const totalMin = history.reduce((s, h) => s + (h.seconds ?? 0), 0) / 60;

  return (
    <section className="section" aria-labelledby="ledger-title">
      <div className="section__head">
        <span className="section__num">III.</span>
        <h2 id="ledger-title">The Training Ledger</h2>
        <p>
          Two networks in a contest: the discriminator (D) learns to spot fakes while the generator
          (G) learns to fool it. Healthy training keeps both losses bounded, with neither winning
          outright.
        </p>
      </div>

      {history.length === 0 ? (
        <p className="hint">No training history yet. Run the trainer to fill this ledger.</p>
      ) : (
        <div className="ledger">
          <div className="ledger__chart">
            <div className="legend">
              <span className="legend__d">D loss</span>
              <span className="legend__g">G loss</span>
            </div>
            <LossChart history={history} />
          </div>
          <dl className="ledger__facts">
            <div>
              <dt>Epochs</dt>
              <dd>{model.epochs_trained}</dd>
            </div>
            <div>
              <dt>Last D / G loss</dt>
              <dd>
                {last!.d_loss.toFixed(3)} / {last!.g_loss.toFixed(3)}
              </dd>
            </div>
            {last!.d_acc_real != null && last!.d_acc_fake != null && (
              <div>
                <dt>D accuracy real / fake</dt>
                <dd>
                  {Math.round(last!.d_acc_real * 100)}% / {Math.round(last!.d_acc_fake * 100)}%
                </dd>
              </div>
            )}
            {last!.diversity != null && (
              <div title="Within-class pixel variety of generated samples. Near zero means the generator draws the same garment every time (mode collapse).">
                <dt>Sample diversity</dt>
                <dd>
                  {last!.diversity.toFixed(3)}
                  {model.real_diversity != null && (
                    <span className="dim"> / real {model.real_diversity.toFixed(3)}</span>
                  )}
                </dd>
              </div>
            )}
            <div>
              <dt>Machine time</dt>
              <dd>{totalMin < 90 ? `${totalMin.toFixed(0)} min` : `${(totalMin / 60).toFixed(1)} h`}</dd>
            </div>
            {model.updated_at && (
              <div>
                <dt>Last saved</dt>
                <dd>{new Date(model.updated_at).toLocaleString()}</dd>
              </div>
            )}
          </dl>
        </div>
      )}
    </section>
  );
}
