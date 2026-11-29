"use client";

import { useState } from "react";

const pct = (v) => (v * 100).toFixed(1);

function ScoreCards({ items }) {
  return (
    <div className="score-grid">
      {items.map((s) => (
        <div className="score" key={s.k}>
          <div className="k">{s.k}</div>
          <div className={`v${s.hero ? " hero-score" : ""}`}>{s.v.toFixed(4)}</div>
          <div className="n">{s.n}</div>
        </div>
      ))}
    </div>
  );
}

function Compare({ items, max = 0.62 }) {
  return (
    <div className="compare">
      {items.map((s) => (
        <div className="compare-row" key={s.name}>
          <span className="name">{s.name}</span>
          <span className="compare-track">
            <span
              className={`compare-fill${s.ref ? " ref" : s.mint ? " mint" : ""}`}
              style={{ width: `${(s.value / max) * 100}%` }}
            />
          </span>
          <span className="val">{s.value.toFixed(4)}</span>
        </div>
      ))}
    </div>
  );
}

export default function ResultsTabs({ results }) {
  const [tab, setTab] = useState("full");

  const cpc = results.cpc;
  const full = results.full;

  return (
    <div>
      <div className="tabs" role="tablist" aria-label="Cohort">
        <button
          role="tab"
          aria-selected={tab === "full"}
          className={tab === "full" ? "on" : ""}
          onClick={() => setTab("full")}
        >
          43k multi-hospital
        </button>
        <button
          role="tab"
          aria-selected={tab === "cpc"}
          className={tab === "cpc" ? "on" : ""}
          onClick={() => setTab("cpc")}
        >
          8.7k CPSC
        </button>
      </div>

      {tab === "full" ? (
        <>
          <ScoreCards
            items={[
              {
                k: "Challenge score · fine ensemble",
                v: full.ensemble_fine.challenge_metric,
                hero: true,
                n: "3 folds, tuned thresholds",
              },
              {
                k: "Challenge score · mean ensemble",
                v: full.ensemble_mean.challenge_metric,
                n: "3 folds, mean vote",
              },
              { k: "F-beta", v: full.ensemble_fine.Fbeta_measure, n: "fine ensemble" },
              { k: "G-beta", v: full.ensemble_fine.Gbeta_measure, n: "fine ensemble" },
            ]}
          />
          <div className="chart-card" style={{ marginTop: 16 }}>
            <div className="chart-head">
              <h4>Against the challenge-winning reference</h4>
              <span>test challenge score</span>
            </div>
            <Compare
              items={[
                { name: "Reference · 13.6M params", value: 0.533, ref: true },
                { name: "Ours · mean ensemble", value: full.ensemble_mean.challenge_metric, mint: true },
                { name: "Ours · fine ensemble", value: full.ensemble_fine.challenge_metric },
              ]}
            />
          </div>
        </>
      ) : (
        <>
          <ScoreCards
            items={[
              {
                k: "345k single model",
                v: cpc.single_345k.challenge_metric,
                hero: true,
                n: "held-out test",
              },
              {
                k: "11M fine ensemble",
                v: cpc.ensemble_fine.challenge_metric,
                n: "3 folds, tuned thresholds",
              },
              { k: "11M mean ensemble", v: cpc.ensemble_mean.challenge_metric, n: "3 folds, mean vote" },
              { k: "11M OR ensemble", v: cpc.ensemble_or.challenge_metric, n: "positive if any fold" },
            ]}
          />
          <div className="chart-card" style={{ marginTop: 16 }}>
            <div className="chart-head">
              <h4>Against the challenge-winning reference</h4>
              <span>test challenge score</span>
            </div>
            <Compare
              items={[
                { name: "Reference · 13.6M params", value: 0.533, ref: true },
                { name: "Ours · 345k single", value: cpc.single_345k.challenge_metric },
                { name: "Ours · 11M fine ensemble", value: cpc.ensemble_fine.challenge_metric, mint: true },
              ]}
            />
          </div>
        </>
      )}

      <div className="hero-meta" style={{ marginTop: 18 }}>
        <span>
          <b>F-beta</b> {pct((tab === "full" ? full.ensemble_fine : cpc.ensemble_fine).Fbeta_measure)}%
        </span>
        <span>
          <b>G-beta</b> {pct((tab === "full" ? full.ensemble_fine : cpc.ensemble_fine).Gbeta_measure)}%
        </span>
        <span>
          <b>Geometric mean</b> {pct((tab === "full" ? full.ensemble_fine : cpc.ensemble_fine).geom_mean)}%
        </span>
        <span>
          <b>Metric</b> official PhysioNet 2020 generalized weighted accuracy
        </span>
      </div>
    </div>
  );
}
