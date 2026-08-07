export default function DrugProperties({ properties, loading }) {
  if (loading) {
    return <aside className="props-panel"><div className="props-loading">Loading properties…</div></aside>;
  }
  if (!properties) return null;

  const descriptors = [
    { label: "Molecular weight", value: fmt(properties.molecularWeight, "g/mol") },
    { label: "LogP", value: fmt(properties.logp) },
    { label: "TPSA", value: fmt(properties.tpsa, "Å²") },
    { label: "H-bond donors", value: fmt(properties.hbd) },
    { label: "H-bond acceptors", value: fmt(properties.hba) },
    { label: "Rotatable bonds", value: fmt(properties.rotatableBonds) },
  ];

  return (
    <aside className="props-panel">
      <div className="props-head">
        <h3>{properties.name}</h3>
        <span className="props-id">{properties.drugId}</span>
      </div>

      <div className="props-section">
        <div className="props-section-title">Physicochemical</div>
        <dl className="props-list">
          {descriptors.map((d) => (
            <div className="props-row" key={d.label}>
              <dt>{d.label}</dt>
              <dd>{d.value}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="props-section">
        <div className="props-section-title">Structural alerts</div>
        {properties.structuralAlerts.length > 0 ? (
          <div className="alert-tags">
            {properties.structuralAlerts.map((a) => (
              <span className="alert-tag" key={a}>{a}</span>
            ))}
          </div>
        ) : (
          <div className="props-none">None detected</div>
        )}
      </div>

      {(properties.smiles || properties.pubchemCid) && (
        <div className="props-section">
          <div className="props-section-title">Identity</div>
          {properties.pubchemCid && (
            <div className="props-row">
              <dt>PubChem CID</dt>
              <dd>
                <a href={`https://pubchem.ncbi.nlm.nih.gov/compound/${properties.pubchemCid}`} target="_blank" rel="noreferrer">
                  {properties.pubchemCid}
                </a>
              </dd>
            </div>
          )}
          {properties.smiles && <code className="props-smiles">{properties.smiles}</code>}
        </div>
      )}
    </aside>
  );
}

function fmt(value, unit) {
  if (value === null || value === undefined) return "—";
  return unit ? `${value} ${unit}` : `${value}`;
}
