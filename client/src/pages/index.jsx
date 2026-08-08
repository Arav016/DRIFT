import { useState } from "react";
import Dashboard from "../components/Dashboard.jsx";
import PredictionView from "../components/PredictionView.jsx";

const NAV = [
  { id: "dashboard", label: "Dashboard" },
  { id: "predict", label: "Drug Interaction Prediction" },
];

const TICKER_ITEMS = [
  "EXPLORE",
  "1,868 DRUGS",
  "222,646 INTERACTIONS",
  "114 INTERACTION TYPES",
  "KNOWLEDGE GRAPH",
];

export default function Index() {
  const [view, setView] = useState("dashboard");

  return (
    <div className="app">
      <div className="ticker">
        <div className="ticker-track">
          {[...TICKER_ITEMS, ...TICKER_ITEMS, ...TICKER_ITEMS, ...TICKER_ITEMS].map((t, i) => (
            <span key={i}>
              <b>DRIFT</b> · {t}
            </span>
          ))}
        </div>
      </div>

      <header className="nav">
        <button className="brand" onClick={() => setView("dashboard")}>DRIFT</button>
        <nav className="nav-links">
          {NAV.map((n) => (
            <button
              key={n.id}
              className={`nav-link ${view === n.id ? "active" : ""}`}
              onClick={() => setView(n.id)}
            >
              {n.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="main">
        {view === "dashboard" && <Dashboard />}
        {view === "predict" && <PredictionView />}
      </main>
    </div>
  );
}
