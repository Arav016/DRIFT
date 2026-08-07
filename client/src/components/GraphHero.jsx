
const NODES = {
  warfarin: { x: 300, y: 250, r: 48, tag: "DRUG", name: "Warfarin", initial: "W", accent: true },
  aspirin: { x: 110, y: 120, r: 40, tag: "DRUG", name: "Aspirin", initial: "A" },
  amiodarone: { x: 470, y: 110, r: 42, tag: "DRUG", name: "Amiodarone", initial: "Am" },
  simvastatin: { x: 505, y: 330, r: 42, tag: "DRUG", name: "Simvastatin", initial: "S" },
  ibuprofen: { x: 150, y: 400, r: 40, tag: "DRUG", name: "Ibuprofen", initial: "Ib" },
  clarithromycin: { x: 350, y: 470, r: 40, tag: "ANTIBIOTIC", name: "Clarithromycin", initial: "C" },
};

const EDGES = [
  ["warfarin", "aspirin", "anticoagulant", false],
  ["warfarin", "amiodarone", "metabolism", false],
  ["warfarin", "ibuprofen", "bleeding risk", false],
  ["amiodarone", "simvastatin", "myopathy risk", false],
  ["simvastatin", "clarithromycin", "serum concentration", true],
];

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export default function GraphHero() {
  return (
    <svg className="graph-hero" viewBox="0 0 600 540" role="img" aria-label="Drug interaction knowledge graph">
      {EDGES.map(([from, to, label, dashed]) => {
        const a = NODES[from];
        const b = NODES[to];
        const m = midpoint(a, b);
        return (
          <g key={`${from}-${to}`}>
            <line className={`gh-edge ${dashed ? "dashed" : ""}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
            <text className="gh-edge-label" x={m.x} y={m.y - 4} textAnchor="middle">{label}</text>
          </g>
        );
      })}

      {Object.entries(NODES).map(([key, n]) => (
        <g key={key}>
          <circle className={`gh-disc ${n.accent ? "accent" : ""}`} cx={n.x} cy={n.y} r={n.r} />
          <text className={`gh-initial ${n.accent ? "on-accent" : ""}`} x={n.x} y={n.y + 8}>{n.initial}</text>
          
          <g className="gh-tag" transform={`translate(${n.x - n.r - 6}, ${n.y - n.r - 4})`}>
            <rect width={n.tag.length * 6.6 + 14} height="18" rx="4" />
            <text x="7" y="13">{n.tag}</text>
          </g>
          <text className="gh-name" x={n.x} y={n.y + n.r + 16}>{n.name}</text>
        </g>
      ))}
    </svg>
  );
}
