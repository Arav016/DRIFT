import { useEffect, useRef, useState } from "react";
import { searchDrugs } from "../api.js";

export default function DrugSearch({ onSelect }) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [error, setError] = useState(null);
  const boxRef = useRef(null);

  useEffect(() => {
    const q = query.trim();
    if (q.length === 0) {
      setResults([]);
      setError(null);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const found = await searchDrugs(q, 10);
        setResults(found);
        setActive(-1);
        setOpen(true);
        setError(null);
      } catch {
        setResults([]);
        setError("Search unavailable — is the API running?");
      }
    }, 220);
    return () => clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    const onClick = (e) => {
      if (boxRef.current && !boxRef.current.contains(e.target)) setOpen(false);
    };
    document.addEventListener("mousedown", onClick);
    return () => document.removeEventListener("mousedown", onClick);
  }, []);

  const choose = (drug) => {
    setQuery(drug.name);
    setResults([]);
    setOpen(false);
    onSelect(drug);
  };

  const onKeyDown = (e) => {
    if (!open || results.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((a) => Math.min(a + 1, results.length - 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((a) => Math.max(a - 1, 0));
    } else if (e.key === "Enter" && active >= 0) {
      e.preventDefault();
      choose(results[active]);
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  };

  return (
    <div className="search" ref={boxRef}>
      <svg className="search-icon" viewBox="0 0 24 24" aria-hidden="true">
        <path d="M21 21l-4.3-4.3M11 19a8 8 0 110-16 8 8 0 010 16z" />
      </svg>
      <input
        className="search-input"
        type="text"
        value={query}
        placeholder="Search a drug — e.g. Warfarin, Ibuprofen, Simvastatin…"
        onChange={(e) => setQuery(e.target.value)}
        onFocus={() => results.length > 0 && setOpen(true)}
        onKeyDown={onKeyDown}
        autoComplete="off"
        spellCheck="false"
      />
      {open && results.length > 0 && (
        <ul className="search-results">
          {results.map((d, i) => (
            <li
              key={d.drugId}
              className={i === active ? "active" : ""}
              onMouseEnter={() => setActive(i)}
              onMouseDown={() => choose(d)}
            >
              <span className="result-name">{d.name}</span>
              <span className="result-meta">
                {d.drugId} · {d.degree.toLocaleString()} interactions
              </span>
            </li>
          ))}
        </ul>
      )}
      {error && <div className="search-error">{error}</div>}
    </div>
  );
}
