const W = 640;
const H = 240;
const PAD = { l: 44, r: 14, t: 14, b: 30 };

function niceDomain(min, max) {
  if (min === max) return [min - 1, max + 1];
  const span = max - min;
  return [min - span * 0.08, max + span * 0.08];
}

export default function LineChart({ data, xKey, lines, yMin, yMax, height = 240, ticks = 5 }) {
  const xs = data.map((d) => d[xKey]);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const values = data.flatMap((d) => lines.map((l) => d[l.key])).filter(Number.isFinite);
  const [lo, hi] = yMin !== undefined && yMax !== undefined
    ? [yMin, yMax]
    : niceDomain(Math.min(...values), Math.max(...values));

  const px = (x) => PAD.l + ((x - xMin) / (xMax - xMin || 1)) * (W - PAD.l - PAD.r);
  const py = (y) => PAD.t + (1 - (y - lo) / (hi - lo || 1)) * (H - PAD.t - PAD.b);

  const yTicks = Array.from({ length: ticks }, (_, i) => lo + ((hi - lo) * i) / (ticks - 1));
  const xTicks = Array.from({ length: Math.min(6, xMax - xMin + 1) }, (_, i) =>
    Math.round(xMin + ((xMax - xMin) * i) / (Math.min(6, xMax - xMin + 1) - 1 || 1))
  );

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{ width: "100%", height: "auto", display: "block" }}
      role="img"
      aria-label="Training curve"
    >
      {yTicks.map((t, i) => (
        <g key={i}>
          <line
            x1={PAD.l}
            x2={W - PAD.r}
            y1={py(t)}
            y2={py(t)}
            stroke="rgba(233,237,245,0.07)"
            strokeWidth="1"
          />
          <text
            x={PAD.l - 8}
            y={py(t) + 3.5}
            textAnchor="end"
            fontSize="10"
            fontFamily="var(--font-mono)"
            fill="#5d6678"
          >
            {t.toFixed(t < 1 ? 2 : 1)}
          </text>
        </g>
      ))}
      {xTicks.map((t, i) => (
        <text
          key={i}
          x={px(t)}
          y={H - 8}
          textAnchor="middle"
          fontSize="10"
          fontFamily="var(--font-mono)"
          fill="#5d6678"
        >
          {t}
        </text>
      ))}
      {lines.map((l) => {
        let d = "";
        let pen = false;
        data.forEach((row) => {
          const y = row[l.key];
          if (!Number.isFinite(y)) {
            pen = false;
            return;
          }
          d += `${pen ? "L" : "M"}${px(row[xKey]).toFixed(1)} ${py(y).toFixed(1)}`;
          pen = true;
        });
        return (
          <path
            key={l.key}
            d={d}
            fill="none"
            stroke={l.color}
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        );
      })}
    </svg>
  );
}
