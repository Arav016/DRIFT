import { useState } from "react";
import DrugSearch from "./DrugSearch.jsx";

export default function DrugPairInputs({ actionLabel, onSubmit, busy }) {
  const [drugA, setDrugA] = useState(null);
  const [drugB, setDrugB] = useState(null);

  return (
    <div className="pair-form">
      <div className="pair-field">
        <span className="pair-label">Drug A</span>
        <DrugSearch onSelect={setDrugA} />
      </div>
      <span className="pair-plus">+</span>
      <div className="pair-field">
        <span className="pair-label">Drug B</span>
        <DrugSearch onSelect={setDrugB} />
      </div>
      <button
        className="pair-submit"
        disabled={!drugA || !drugB || busy}
        onClick={() => onSubmit(drugA, drugB)}
      >
        {busy ? "…" : actionLabel}
      </button>
    </div>
  );
}
