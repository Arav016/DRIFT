import { useState } from "react";
import DrugPairInputs from "./DrugPairInputs.jsx";
import { predictPair, checkLiterature } from "../api.js";

export default function PredictionView() {
  const [pair, setPair] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const [lit, setLit] = useState(null);
  const [litBusy, setLitBusy] = useState(false);
  const [litError, setLitError] = useState(null);

  async function onSubmit(a, b) {
    setPair({ a, b });
    setBusy(true);
    setError(null);
    setResult(null);
    setLit(null);
    setLitError(null);
    try {
      setResult(await predictPair(a.drugId, b.drugId));
    } catch {
      setError("Prediction failed. Is the API running and the model trained?");
    } finally {
      setBusy(false);
    }
  }

  async function onCheckLiterature() {
    setLitBusy(true);
    setLitError(null);
    setLit(null);
    try {
      setLit(await checkLiterature(pair.a.drugId, pair.b.drugId));
    } catch {
      setLitError("Literature lookup failed — PubMed may be unreachable.");
    } finally {
      setLitBusy(false);
    }
  }

  return (
    <div className="tool-view">
      <header className="tool-head">
        <h1>Drug Interaction Prediction</h1>
        <p>
          Score any two drugs for a likely interaction with the GraphSAGE model, then check the
          published literature for supporting evidence.
        </p>
      </header>

      <DrugPairInputs actionLabel="Predict" onSubmit={onSubmit} busy={busy} />
      {error && <div className="status error">{error}</div>}

      {result && (
        <>
          <PredictionResult r={result} />
          <div className="lit-actions">
            <button className="lit-button" onClick={onCheckLiterature} disabled={litBusy}>
              {litBusy ? "Searching PubMed…" : "Check literature on PubMed"}
            </button>
            <span className="lit-hint">See whether published studies discuss this pair.</span>
          </div>
          {litError && <div className="status error">{litError}</div>}
          {lit && <LiteraturePanel lit={lit} />}
        </>
      )}
    </div>
  );
}

function PredictionResult({ r }) {
  const known = r.isKnownInteraction;
  const pct = known ? 100 : Math.round(r.confidence * 100);
  const positive = known || r.predictedInteraction;

  return (
    <div className="result-card">
      <div className="pair-title">
        {r.drug1Name} <span className="plus">+</span> {r.drug2Name}
      </div>
      <div className="confidence">
        <div className={`conf-value ${positive ? "pos" : "neg"}`}>{pct}%</div>
        <div className="conf-bar">
          {!known && <div className="conf-threshold-mark" style={{ left: `${r.threshold * 100}%` }} />}
          <div className={`conf-fill ${positive ? "pos" : "neg"}`} style={{ width: `${pct}%` }} />
        </div>
        <div className="conf-caption">
          {known
            ? "documented interaction"
            : `predicted probability · threshold ${Math.round(r.threshold * 100)}%`}
        </div>
      </div>
      <div className={`verdict ${positive ? "pos" : "neg"}`}>
        {known ? "Known interaction" : positive ? "Likely interaction" : "Unlikely interaction"}
      </div>
      {known && r.interactionTypes.length > 0 && (
        <div className="interaction-result">
          <span className="ir-label">
            Interaction {r.interactionTypes.length > 1 ? "effects" : "effect"}
          </span>
          <div className="ir-tags">
            {r.interactionTypes.map((t) => (
              <span className="ir-tag" key={t}>{t}</span>
            ))}
          </div>
        </div>
      )}
      {!known && (
        <div className="known-note">Not in the dataset — this would be a novel prediction.</div>
      )}
    </div>
  );
}

const CLASSIFICATION_LABEL = {
  supported: "Supported by literature",
  conflicting: "Conflicting evidence",
  absent: "No literature evidence",
};

function LiteraturePanel({ lit }) {
  return (
    <div className="lit-panel">
      <div className={`lit-verdict ${lit.classification}`}>
        {CLASSIFICATION_LABEL[lit.classification] || lit.classification}
      </div>
      <div className="lit-counts">
        <span><b>{lit.articleCount.toLocaleString()}</b> co-mentioning articles</span>
        <span><b>{lit.supportingArticles}</b> supporting</span>
        <span><b>{lit.conflictingArticles}</b> conflicting</span>
        <span><b>{lit.coMentionOnly}</b> co-mention only</span>
      </div>
      {lit.evidence.length > 0 ? (
        <ul className="lit-list">
          {lit.evidence.map((e) => (
            <li key={e.pmid}>
              <span className={`lit-tag ${e.label}`}>{e.label.replace("_", " ")}</span>
              <a href={`https://pubmed.ncbi.nlm.nih.gov/${e.pmid}/`} target="_blank" rel="noreferrer">
                {e.title || `PMID ${e.pmid}`}
              </a>
            </li>
          ))}
        </ul>
      ) : (
        <div className="props-none">No co-mentioning abstracts were found on PubMed.</div>
      )}
    </div>
  );
}
