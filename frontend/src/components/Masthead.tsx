import type { ModelInfo } from "../types";

export function Masthead({ model }: { model: ModelInfo | null }) {
  const status = !model
    ? { tone: "idle", text: "Connecting" }
    : model.trained
      ? { tone: "ok", text: `Trained · ${model.epochs_trained} epoch${model.epochs_trained === 1 ? "" : "s"}` }
      : { tone: "warn", text: "Untrained weights" };

  return (
    <header className="masthead">
      <div className="masthead__meta">
        <span>Vol. II</span>
        <span>Generative Collection</span>
        <span className={`status status--${status.tone}`}>
          <i aria-hidden="true" />
          {status.text}
        </span>
      </div>
      <h1 className="masthead__title">
        Atelier <em>Latent</em>
      </h1>
      <p className="masthead__lede">
        A conditional adversarial network cuts garments from{" "}
        {model ? model.latent_dim : 128} dimensions of noise. Pick the cloth, set the seed, and
        watch one piece turn into another.
      </p>
    </header>
  );
}
