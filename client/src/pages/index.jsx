import Dashboard from "../components/Dashboard.jsx";

const TICKER_ITEMS = [
  "EXPLORE",
  "1,868 DRUGS",
  "222,646 INTERACTIONS",
  "114 INTERACTION TYPES",
  "KNOWLEDGE GRAPH",
];

export default function Index() {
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
        <span className="brand">drift</span>
        <span className="brand-sub">Drug Relationship &amp; Interaction Forecasting Tool</span>
      </header>

      <main className="main">
        <Dashboard />
      </main>
    </div>
  );
}
