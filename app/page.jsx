import Nav from "@/components/Nav";
import RevealController from "@/components/RevealController";
import { site } from "@/lib/site";

import perClass from "@/data/per-class.json";
import training from "@/data/training.json";
import results from "@/data/results.json";

const bibtex = `@inproceedings{bure2026compact,
  title     = {A Compact Wide and Deep NN--LSTM--Transformer
               Network for 12-Lead ECG Classification},
  author    = {Bure, Siddardha and Sake, Akshay and Das, Debasis},
  year      = {2026},
  note      = {Indian Institute of Technology Jodhpur}
}`;

const foldRows = Array.from({ length: 50 }, (_, i) => ({
  epoch: i,
  fold3: training.folds["3"][i]?.val_auroc ?? null,
  fold4: training.folds["4"][i]?.val_auroc ?? null,
  fold6: training.folds["6"][i]?.val_auroc ?? null,
})).filter((r) => r.fold3 !== null);

const reproduce = [
  {
    cmd: `git clone ${site.repo}`,
    note: "Everything runs from a fresh clone — no cluster paths, no hidden setup.",
  },
  {
    cmd: `cd A-compact-Wide-Deep-Learning-ECG-classification`,
  },
  {
    cmd: `python -m venv .venv && source .venv/bin/activate`,
  },
  {
    cmd: `pip install -r requirements.txt`,
    note: "Python 3.10+, PyTorch, wfdb, biosppy. CPU works for evaluation; training wants a GPU.",
  },
  {
    cmd: `python train_12ECG_classifier.py unified_data/ results/8.7k_345k/`,
    note: "8.7k cohort, 345k model. Point unified_data/ at your local copy of the Challenge 2020 waveforms.",
  },
  {
    cmd: `ECG_FOLD=3 python train_43k_fold_345k.py unified_data/ results/43k_345k/`,
    note: "43k cohort, one fold. Repeat for folds 4 and 6, then ensemble.",
  },
  {
    cmd: `python ensemble_fine.py`,
    note: "Mean vote, then per-class threshold tuning — the 0.5774 configuration.",
  },
];

export default function Page() {
  return (
    <>
      <Nav />
      <RevealController />
      <main id="top">
        {/* ---------------- hero ---------------- */}
        <section className="hero">
          <div className="hero-glow" aria-hidden="true" />
          <div className="wrap">
            <span className="eyebrow">
              <span className="dot" />
              PhysioNet / CinC Challenge 2020 · 12-lead ECG
            </span>
            <h1>
              A <em>compact</em> network that reads the heart&rsquo;s electrical signal.
            </h1>
            <p className="hero-sub">
              A wide &amp; deep <strong>NN–LSTM–Transformer</strong> that labels 27 cardiac
              findings from 12-lead ECGs. <strong>{site.numbers.params} parameters</strong> — roughly
              40× fewer than the 13.6M-parameter challenge winner — and a higher test score.
            </p>
            <div className="hero-actions">
              <a className="btn btn-primary" href={site.repo} target="_blank" rel="noreferrer">
                Clone the repository
                <span aria-hidden="true">↗</span>
              </a>
              <a className="btn btn-ghost" href={site.dataset} target="_blank" rel="noreferrer">
                Download the dataset
                <span aria-hidden="true">↓</span>
              </a>
              <a className="btn btn-ghost" href="/docs/paper.pdf" target="_blank" rel="noreferrer">
                Read the paper
              </a>
            </div>
            <div className="hero-meta">
              <span>
                <b>{site.numbers.patients}</b> patients
              </span>
              <span>
                <b>{site.numbers.hospitals}</b> hospitals
              </span>
              <span>
                <b>{site.numbers.classes}</b> classes
              </span>
              <span>
                <b>3-fold</b> ensemble
              </span>
              <span>
                <b>MIT</b> code · ODC-BY data
              </span>
            </div>
          </div>
        </section>

        <div className="wave-band" aria-hidden="true">
          <svg viewBox={`0 0 1200 130`} preserveAspectRatio="none" aria-hidden="true">
            <path className="wave-line ghost" d="M0 0 L0 130 L1200 130 L1200 0 Z" fill="rgba(233,237,245,0.12)" />
            <path className="wave-line run" d="M0 65 L600 0 L1200 65 L1200 130 Z" fill="none" stroke="var(--accent)" strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
          </svg>
        </div>

        <div className="wrap">
          <div className="metrics reveal">
            <div className="metric lead">
              <div className="k">Challenge score</div>
              <div className="v">{site.numbers.score}</div>
              <div className="n">
                <span className="up">{site.numbers.delta}</span> over the reference
              </div>
            </div>
            <div className="metric">
              <div className="k">Parameters</div>
              <div className="v">{site.numbers.params}</div>
              <div className="n">40× smaller than 13.6M</div>
            </div>
            <div className="metric">
              <div className="k">Cardiac findings</div>
              <div className="v">{site.numbers.classes}</div>
              <div className="n">multi-label, per record</div>
            </div>
            <div className="metric">
              <div className="k">Best validation AUROC</div>
              <div className="v">0.9143</div>
              <div className="n">43k cohort · fold 6</div>
            </div>
          </div>
        </div>

        {/* ---------------- problem ---------------- */}
        <section className="section" id="problem">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">01</span>
              <h2>The problem</h2>
              <span className="rule" />
            </div>
            <p className="section-intro reveal">
              Cardiovascular disease is the leading cause of death worldwide. Early diagnosis
              depends on reading a 12-lead ECG — a signal with many overlapping, sometimes rare
              abnormalities. The 2020 PhysioNet/CinC Challenge asked teams to label each record
              with <strong>27 cardiac findings</strong> and scored them with a generalized
              weighted accuracy that rewards rare-class recall.
            </p>
            <div className="grid-3">
              <div className="card reveal">
                <div className="label">Global burden</div>
                <div className="big-stat">
                  17.9<small>M / year</small>
                </div>
                <p>Deaths attributed to cardiovascular disease — early, accurate triage matters.</p>
              </div>
              <div className="card reveal">
                <div className="label">Label space</div>
                <div className="big-stat">
                  {site.numbers.classes}
                  <small>findings</small>
                </div>
                <p>
                  Multi-label classification over rhythm, conduction, hypertrophy and
                  ischaemia-related findings.
                </p>
              </div>
              <div className="card reveal">
                <div className="label">Cohort</div>
                <div className="big-stat">
                  43,217<small>patients</small>
                </div>
                <p>Six hospital datasets pooled into one 12-lead cohort with a 10-fold split.</p>
              </div>
            </div>
          </div>
        </section>

        {/* ---------------- method ---------------- */}
        <section className="section" id="method">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">02</span>
              <h2>How it works</h2>
              <span className="rule" />
            </div>
            <p className="section-intro reveal">
              Keep the reference&rsquo;s wide-and-deep idea, drop its convolutions, and add
              recurrence. Hand-crafted features bypass the deep stack; the waveform is
              downsampled with a parameter-free average pool, projected, passed through an LSTM,
              then encoded by a small Transformer.
            </p>

            <figure className="plate reveal">
              <img
                src="/img/architecture.png"
                alt="Architecture: 12-lead ECG is downsampled, projected, passed through an LSTM and a 4-layer Transformer, concatenated with 22 wide features, and classified into 27 findings."
              />
              <figcaption>
                Figure 1 — deep path from the raw waveform, wide path from hand-crafted features,
                shared 27-way sigmoid head.
              </figcaption>
            </figure>

            <div className="steps">
              <div className="step reveal">
                <div className="idx">01</div>
                <h4>Wide path</h4>
                <p>
                  22 hand-crafted features: the random-forest top-20 ECG statistics plus age and
                  sex. Z-scored and fed straight to the classifier.
                </p>
              </div>
              <div className="step reveal">
                <div className="idx">02</div>
                <h4>Average pool ×20</h4>
                <p>
                  A parameter-free pool replaces the reference&rsquo;s convolutional
                  downsampling. Same ≈20× reduction, zero learned weights.
                </p>
              </div>
              <div className="step reveal">
                <div className="idx">03</div>
                <h4>LSTM + attention</h4>
                <p>
                  Per-timestep linear projection, a 16-unit LSTM, then a 4-layer, 4-head
                  Transformer encoder with positional encoding.
                </p>
              </div>
              <div className="step reveal">
                <div className="idx">04</div>
                <h4>Shared head</h4>
                <p>
                  Deep embedding concatenated with the wide features, projected to 64, and a
                  27-way sigmoid output trained with binary cross-entropy.
                </p>
              </div>
            </div>

            <div className="chart-card reveal" style={{ marginTop: 16 }}>
              <div className="chart-head">
                <h4>Parameter budget</h4>
                <span>trainable parameters</span>
              </div>
              <div className="params">
                <div className="param-row">
                  <span className="name">Ours · 345k (main)</span>
                  <span className="param-track">
                    <span className="param-fill" style={{ width: "2.5%" }} />
                  </span>
                  <span className="val">345,709</span>
                </div>
                <div className="param-row">
                  <span className="name">Ours · 11M (full width)</span>
                  <span className="param-track">
                    <span className="param-fill mint" style={{ width: "81.9%" }} />
                  </span>
                  <span className="val">11,134,829</span>
                </div>
                <div className="param-row">
                  <span className="name">Reference · 13.6M</span>
                  <span className="param-track">
                    <span className="param-fill dim" style={{ width: "100%" }} />
                  </span>
                  <span className="val">13,600,000</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ---------------- results ---------------- */}
        <section className="section" id="results">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">03</span>
              <h2>Results</h2>
              <span className="rule" />
            </div>
            <p className="section-intro reveal">
              Two cohorts, one design. On the 8.7k CPSC cohort a single 345k model already
              clears the reference; on the full 43k cohort a 3-fold ensemble with tuned
              thresholds reaches <strong>0.5774</strong>.
            </p>

            <div className="reveal">
              <ResultsTabs results={results} />
            </div>

            <div className="chart-card reveal" style={{ marginTop: 16 }}>
              <div className="chart-head">
                <h4>43k cohort — validation AUROC per fold</h4>
                <span>folds 3 / 4 / 6</span>
              </div>
              <LineChart
                data={foldRows}
                xKey="epoch"
                yMin={0.5}
                yMax={1}
                lines={[
                  { key: "fold3", color: "#ff4d3d" },
                  { key: "fold4", color: "#f5c56b" },
                  { key: "fold6", color: "#35e0b0" },
                ]}
              />
              <div className="legend">
                <span>
                  <i style={{ background: "#ff4d3d" }} />
                  fold 3 · 0.9064
                </span>
                <span>
                  <i style={{ background: "#f5c56b" }} />
                  fold 4 · 0.9106
                </span>
                <span>
                  <i style={{ background: "#35e0b0" }} />
                  fold 6 · 0.9143
                </span>
              </div>
            </div>

            <div className="grid-2" style={{ marginTop: 16 }}>
              <div className="chart-card reveal">
                <div className="chart-head">
                  <h4>8.7k — loss</h4>
                  <span>345k single</span>
                </div>
                <LineChart
                  data={training.single}
                  xKey="epoch"
                  lines={[
                    { key: "trn_loss", color: "#ff4d3d" },
                    { key: "val_loss", color: "#35e0b0" },
                  ]}
                />
                <div className="legend">
                  <span>
                    <i style={{ background: "#ff4d3d" }} />
                    train
                  </span>
                  <span>
                    <i style={{ background: "#35e0b0" }} />
                    validation
                  </span>
                </div>
              </div>
              <div className="chart-card reveal">
                <div className="chart-head">
                  <h4>8.7k — AUROC</h4>
                  <span>345k single</span>
                </div>
                <LineChart
                  data={training.single}
                  xKey="epoch"
                  yMin={0.4}
                  yMax={1}
                  lines={[
                    { key: "trn_auroc", color: "#ff4d3d" },
                    { key: "val_auroc", color: "#35e0b0" },
                  ]}
                />
                <div className="legend">
                  <span>
                    <i style={{ background: "#ff4d3d" }} />
                    train
                  </span>
                  <span>
                    <i style={{ background: "#35e0b0" }} />
                    validation
                  </span>
                </div>
              </div>
            </div>

            <div className="reveal" style={{ marginTop: 46 }}>
              <div className="chart-head">
                <h4>Per-class performance</h4>
                <span>8.7k · 345k single · held-out test</span>
              </div>
              <PerClassTable rows={perClass} />
              <p className="section-intro" style={{ marginTop: 14, marginBottom: 0 }}>
                Sort any column. Findings with zero support in this cohort show no AUROC; the
                43k ensemble covers the long tail far better.
              </p>
            </div>
          </div>
        </section>

        {/* ---------------- dataset ---------------- */}
        <section className="section" id="dataset">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">04</span>
              <h2>The dataset</h2>
              <span className="rule" />
            </div>
            <p className="section-intro reveal">
              Cohort metadata, fold assignments, the random-forest ranking, precomputed wide
              features, per-patient predictions and every score table — one archive, plus the
              trained checkpoints as separate assets.
            </p>

            <div className="download-card reveal">
              <div>
                <div className="label mono" style={{ color: "var(--dim)", fontSize: 11, letterSpacing: "0.1em" }}>
                  DATASET · v1
                </div>
                <h3 style={{ marginTop: 10 }}>ecg-btp-dataset-v1.zip</h3>
                <p>
                  86 MB. Metadata and splits, wide features for five hospitals, per-patient
                  predictions, score tables and training logs. Released under the Challenge
                  data terms (ODC-BY 1.0).
                </p>
                <div className="checksum">
                  <b>sha256</b> {site.datasetSha}
                  <CopyButton text={site.datasetSha} label="copy" />
                </div>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <a className="btn btn-primary" href={site.dataset} target="_blank" rel="noreferrer">
                  Download 86 MB <span aria-hidden="true">↓</span>
                </a>
                <a className="btn btn-ghost" href={site.release} target="_blank" rel="noreferrer">
                  Release page &amp; checkpoints
                </a>
              </div>
            </div>

            <div className="file-list reveal">
              <div className="file">
                <span>metadata/</span>
                <span>43k + 8.7k CSVs · 7 MB</span>
              </div>
              <div className="file">
                <span>wide_features/</span>
                <span>5 hospitals · 85 MB</span>
              </div>
              <div className="file">
                <span>scores/</span>
                <span>per run · CSV + TXT</span>
              </div>
              <div className="file">
                <span>predictions/</span>
                <span>877 records</span>
              </div>
              <div className="file">
                <span>logs/</span>
                <span>folds 3 / 4 / 6</span>
              </div>
              <div className="file">
                <span>checkpoints</span>
                <span>4 × ctn.tar · 6 MB each</span>
              </div>
            </div>

            <div className="note reveal">
              Raw 12-lead waveforms are <b>not</b> redistributed. Download them from{" "}
              <a href={site.physionet} target="_blank" rel="noreferrer">
                PhysioNet Challenge 2020
              </a>{" "}
              (ODC-BY 1.0) and build <code>unified_data/</code> with{" "}
              <code>&lt;Patient&gt;.hea</code> and <code>&lt;Patient&gt;.mat</code>. The
              repository ships the cohort CSVs, feature tables and checkpoints needed to
              reproduce every number on this page.
            </div>
          </div>
        </section>

        {/* ---------------- reproduce ---------------- */}
        <section className="section" id="reproduce">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">05</span>
              <h2>Reproduce it</h2>
              <span className="rule" />
            </div>
            <p className="section-intro reveal">
              Clone, install, point at your data, train. No cluster paths are baked in — bring
              your own GPU. On Slurm, submit the matching script in{" "}
              <code>slurm_codes/</code> instead.
            </p>
            <div className="reveal">
              <Terminal steps={reproduce} />
            </div>
            <div className="grid-3" style={{ marginTop: 16 }}>
              <div className="card reveal">
                <div className="label">Environment</div>
                <h3>Python 3.10+</h3>
                <p>PyTorch, wfdb, biosppy, scikit-learn, scipy. A single CUDA GPU is enough.</p>
              </div>
              <div className="card reveal">
                <div className="label">Data</div>
                <h3>Challenge 2020</h3>
                <p>
                  Six hospital datasets. Build <code>unified_data/</code> from the official
                  PhysioNet release.
                </p>
              </div>
              <div className="card reveal">
                <div className="label">Outputs</div>
                <h3>Scores + predictions</h3>
                <p>
                  Thresholds, validation/test challenge scores, per-class tables and one CSV per
                  patient.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* ---------------- paper ---------------- */}
        <section className="section" id="paper">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">06</span>
              <h2>Paper &amp; talk</h2>
              <span className="rule" />
            </div>
            <div className="grid-2">
              <a className="card doc-card reveal" href="/docs/paper.pdf" target="_blank" rel="noreferrer">
                <div className="top">
                  <div>
                    <div className="label">Paper · PDF</div>
                    <h3>A Compact Wide and Deep NN–LSTM–Transformer Network for 12-Lead ECG Classification</h3>
                  </div>
                  <span className="arrow" aria-hidden="true">
                    ↗
                  </span>
                </div>
                <div className="meta">Bure, Sake, Das · IIT Jodhpur · 2026</div>
              </a>
              <a className="card doc-card reveal" href="/docs/slides.pdf" target="_blank" rel="noreferrer">
                <div className="top">
                  <div>
                    <div className="label">Presentation · PDF</div>
                    <h3>BTP defence deck — method, ablations and the 43k ensemble</h3>
                  </div>
                  <span className="arrow" aria-hidden="true">
                    ↗
                  </span>
                </div>
                <div className="meta">B.Tech project · IIT Jodhpur</div>
              </a>
            </div>
          </div>
        </section>

        {/* ---------------- team ---------------- */}
        <section className="section" id="team">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="section-num">07</span>
              <h2>Team &amp; citation</h2>
              <span className="rule" />
            </div>
            <div className="team">
              {site.authors.map((a) => (
                <div className="card person reveal" key={a.name}>
                  <div className="avatar" aria-hidden="true">
                    {a.name
                      .split(" ")
                      .map((p) => p[0])
                      .join("")}
                  </div>
                  <h4>{a.name}</h4>
                  <p>{a.role}</p>
                  <p>{site.institution}</p>
                </div>
              ))}
            </div>
            <div className="bibtex reveal">
              <CopyButton text={bibtex} label="copy bibtex" />
              <pre>{bibtex}</pre>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <div className="wrap footer-inner">
          <div>
            <div className="brand" style={{ marginBottom: 12 }}>
              <span className="brand-mark" aria-hidden="true">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M2 12h4l2-7 4 14 3-9 2 2h5"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </span>
              {site.short}
            </div>
            <p>
              Code MIT. Inherited components BSD-2. Derived data ODC-BY 1.0. Not a medical
              device — research use only.
            </p>
          </div>
          <div className="footer-links">
            <a href={site.repo} target="_blank" rel="noreferrer">
              GitHub
            </a>
            <a href={site.release} target="_blank" rel="noreferrer">
              Dataset
            </a>
            <a href="/docs/paper.pdf" target="_blank" rel="noreferrer">
              Paper
            </a>
            <a href={site.physionet} target="_blank" rel="noreferrer">
              PhysioNet
            </a>
            <a href="#top">Back to top ↑</a>
          </div>
        </div>
      </footer>
    </>
  );
}
PYEOFEOF