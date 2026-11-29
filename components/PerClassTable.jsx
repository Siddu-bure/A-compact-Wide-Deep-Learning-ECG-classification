"use client";

import { useMemo, useState } from "react";

const COLS = [
  { key: "name", label: "Finding", numeric: false },
  { key: "abbr", label: "Abbr", numeric: false },
  { key: "support", label: "Support", numeric: true },
  { key: "auroc", label: "AUROC", numeric: true },
  { key: "f1", label: "F1", numeric: true },
  { key: "recall", label: "Recall", numeric: true },
];

export default function PerClassTable({ rows }) {
  const [sort, setSort] = useState({ key: "auroc", dir: "desc" });

  const sorted = useMemo(() => {
    const copy = [...rows];
    copy.sort((a, b) => {
      const av = a[sort.key];
      const bv = b[sort.key];
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      if (typeof av === "string") return sort.dir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      return sort.dir === "asc" ? av - bv : bv - av;
    });
    return copy;
  }, [rows, sort]);

  const click = (key) => {
    setSort((s) => (s.key === key ? { key, dir: s.dir === "asc" ? "desc" : "asc" } : { key, dir: "desc" }));
  };

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {COLS.map((c) => (
              <th key={c.key} onClick={() => click(c.key)} title={`Sort by ${c.label}`}>
                {c.label}
                {sort.key === c.key ? (sort.dir === "asc" ? " ↑" : " ↓") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => (
            <tr key={r.code}>
              <td className="name">{r.name}</td>
              <td>
                <span className="pill">{r.abbr}</span>
              </td>
              <td>{r.support}</td>
              <td>
                {r.auroc === null ? (
                  "—"
                ) : (
                  <span className="auroc-cell">
                    <span className="auroc-bar">
                      <i style={{ width: `${Math.max(2, r.auroc * 100)}%` }} />
                    </span>
                    {r.auroc.toFixed(3)}
                  </span>
                )}
              </td>
              <td>{r.f1 === null ? "—" : r.f1.toFixed(3)}</td>
              <td>{r.recall === null ? "—" : r.recall.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
