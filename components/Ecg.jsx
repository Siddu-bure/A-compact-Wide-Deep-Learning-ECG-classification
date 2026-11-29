const SEG = [
  [0, 0],
  [5, 0],
  [7, -3],
  [10, -5],
  [13, -3],
  [15, 0],
  [19, 0],
  [21, 2],
  [22, 7],
  [23, -26],
  [25, 11],
  [27, 3],
  [29, 0],
  [36, 0],
  [41, -4],
  [46, -6],
  [51, -4],
  [55, 0],
  [61, 0],
];

function buildPath(beats, width, height) {
  const beatW = width / beats;
  const sx = beatW / 61;
  const cy = height * 0.52;
  const sy = height / 78;
  let d = "";
  for (let b = 0; b < beats; b += 1) {
    SEG.forEach(([x, y], i) => {
      const px = (b * beatW + x * sx).toFixed(1);
      const py = (cy + y * sy).toFixed(1);
      d += `${b === 0 && i === 0 ? "M" : "L"}${px} ${py}`;
    });
  }
  return d;
}

export default function Ecg({ beats = 14, height = 130, ghost = true }) {
  const d = buildPath(beats, 1200, height);
  return (
    <svg viewBox={`0 0 1200 ${height}`} preserveAspectRatio="none" aria-hidden="true">
      {ghost && <path className="wave-line ghost" d={d} pathLength="1000" />}
      <path className="wave-line run" d={d} pathLength="1000" />
    </svg>
  );
}
