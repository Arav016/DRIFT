import { useState } from "react";
import DrugSearch from "./DrugSearch.jsx";
import GraphExplorer from "./GraphExplorer.jsx";
import DrugProperties from "./DrugProperties.jsx";
import GraphHero from "./GraphHero.jsx";
import { getNeighbors, getProperties } from "../api.js";

const EDGE_LIMITS = [25, 50, 100, 200];

export default function Dashboard() {
  const [selected, setSelected] = useState(null);
  const [data, setData] = useState(null);
  const [properties, setProperties] = useState(null);
  const [limit, setLimit] = useState(50);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function loadDrug(drug, edgeLimit) {
    setSelected(drug);
    setLoading(true);
    setError(null);
    setProperties(null);
    try {
      const [neighbors, props] = await Promise.all([
        getNeighbors(drug.drugId, { limit: edgeLimit }),
        getProperties(drug.drugId),
      ]);
      setData(neighbors);
      setProperties(props);
    } catch {
      setData(null);
      setError("Could not load this drug. Is the API (and Neo4j) running?");
    } finally {
      setLoading(false);
    }
  }

  const onSelect = (drug) => loadDrug(drug, limit);
  const onLimitChange = (value) => {
    setLimit(value);
    if (selected) loadDrug(selected, value);
  };

  return (
    <div className="dashboard">
      <div className="dash-search">
        <DrugSearch onSelect={onSelect} />
        {selected && (
          <label className="limit-control">
            Max interactions
            <select value={limit} onChange={(e) => onLimitChange(Number(e.target.value))}>
              {EDGE_LIMITS.map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
        )}
      </div>

      {!selected && (
        <section className="hero">
          <div className="hero-left">
            <h1 className="hero-title">
              drift maps how<br />your drugs <em>interact</em>
            </h1>
            <p className="hero-sub">
              Your body doesn't process drugs in isolation — they interact. Search any of 1,868
              drugs to explore its interaction network and molecular profile, then click any node
              to travel across the graph.
            </p>
          </div>
          <div className="hero-right">
            <GraphHero />
          </div>
        </section>
      )}

      {loading && !data && <div className="status">Loading…</div>}
      {error && <div className="status error">{error}</div>}

      {selected && data && (
        <div className="explorer-layout">
          <div className="explorer-main">
            <div className="focus-summary">
              <div>
                <h2>{data.drug.name}</h2>
                <span className="focus-id">{data.drug.drugId}</span>
              </div>
              <div className="focus-stats">
                <Stat value={data.totalInteractions.toLocaleString()} label="total interactions" />
                <Stat value={data.neighbors.length.toLocaleString()} label="drugs shown" />
                <Stat value={data.returned.toLocaleString()} label="edges shown" />
              </div>
            </div>
            <GraphExplorer data={data} onNodeClick={onSelect} />
          </div>
          <DrugProperties properties={properties} loading={loading} />
        </div>
      )}
    </div>
  );
}

function Stat({ value, label }) {
  return (
    <div className="stat">
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
    </div>
  );
}
