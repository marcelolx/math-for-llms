"""Generate the interactive GitHub Pages technical blog post (docs/index.html)
directly from verified post-peer-review v2 JSON logs in results/.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
DOCS_DIR = REPO_ROOT / "docs"


def main() -> None:
    s1 = json.loads((RESULTS_DIR / "suite1_whistle_quant_fixedrate.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS_DIR / "suite2_v2" / "summary_v2.json").read_text(encoding="utf-8"))
    s3 = json.loads((RESULTS_DIR / "suite3_paired_bootstrap.json").read_text(encoding="utf-8"))
    s3_v7 = json.loads((RESULTS_DIR / "suite3_v7_paired_bootstrap.json").read_text(encoding="utf-8"))
    s3_models = dict(s3["models"])
    s3_models["v7_muon_full"] = s3_v7["models"]["v7_muon_full"]
    payload = json.dumps({"suite1": s1, "suite2": s2["families"], "suite3": {"models": s3_models}})

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Math for Small LLMs &amp; Edge ASR — Peer-Reviewed Empirical Study</title>
  <meta name="description" content="Controlled benchmarks of Hybrid Muon, fixed-rate E8 lattice quantization, single-stage Rudin-Shapiro Hadamard rotations, fixed nGPT, and symmetry-broken 4-lane mHC across 43 Micro-LM runs and a 28.1 MiB Brazilian Portuguese ASR model." />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #0b0f17;
      --surface: #121826;
      --surface-2: #182032;
      --code-bg: #0d1320;
      --border: #263147;
      --text: #e6edf7;
      --prose: #cbd5e1;
      --muted: #93a4bf;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --purple: #a855f7;
      --red: #ef4444;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }}
    body.light {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-2: #f1f5f9;
      --code-bg: #0f172a;
      --border: #cbd5e1;
      --text: #0f172a;
      --prose: #334155;
      --muted: #64748b;
      --accent: #0284c7;
      --green: #16a34a;
      --amber: #d97706;
      --purple: #9333ea;
      --red: #dc2626;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0;
      background: var(--bg); color: var(--text);
      font-family: var(--sans); line-height: 1.72;
      transition: background 0.2s, color 0.2s;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    .topbar {{
      position: sticky; top: 0; z-index: 20;
      background: rgba(11,15,23,0.9);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }}
    body.light .topbar {{ background: rgba(248,250,252,0.92); }}
    .topbar-in {{
      max-width: 1080px; margin: 0 auto; padding: 12px 24px;
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    }}
    .brand {{ font-weight: 800; font-size: 14.5px; color: var(--text); }}
    .brand span {{ color: var(--green); }}
    .nav-links {{ display: flex; align-items: center; gap: 16px; font-size: 13px; flex-wrap: wrap; }}
    .theme-btn {{
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}

    .article {{ max-width: 1040px; margin: 0 auto; padding: 36px 24px 80px; }}
    .prose {{ max-width: 820px; }}
    .meta-row {{
      display: flex; gap: 10px; flex-wrap: wrap; align-items: center;
      font-family: var(--mono); font-size: 12px; color: var(--muted); margin-bottom: 14px;
    }}
    .pill {{
      padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 11px;
      background: rgba(34,197,94,0.14); color: var(--green); border: 1px solid rgba(34,197,94,0.35);
    }}
    .pill-amber {{
      padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 11px;
      background: rgba(245,158,11,0.14); color: var(--amber); border: 1px solid rgba(245,158,11,0.35);
    }}
    h1 {{
      margin: 0 0 14px; font-size: clamp(28px, 4.2vw, 42px); font-weight: 900;
      line-height: 1.15; letter-spacing: -0.03em;
    }}
    .lead {{ font-size: 17.5px; color: var(--prose); margin: 0 0 28px; line-height: 1.65; }}
    h2 {{
      margin: 48px 0 12px; font-size: 24px; font-weight: 800; letter-spacing: -0.02em;
      padding-top: 16px; border-top: 1px solid var(--border);
    }}
    h3 {{ margin: 24px 0 8px; font-size: 17px; font-weight: 800; }}
    p, li {{ color: var(--prose); font-size: 15.5px; }}
    p {{ margin: 0 0 16px; }}
    ul, ol {{ margin: 0 0 18px; padding-left: 22px; }}
    li {{ margin-bottom: 8px; }}
    code {{
      font-family: var(--mono); font-size: 0.88em;
      background: var(--surface-2); padding: 2px 6px; border-radius: 5px; color: var(--accent);
    }}
    pre {{
      background: var(--code-bg); border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; overflow-x: auto; font-family: var(--mono); font-size: 13px;
      line-height: 1.55; color: #e2e8f0; margin: 16px 0 22px;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px; margin: 24px 0 32px;
    }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
    }}
    .kpi .label {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }}
    .kpi .val {{ font-size: 27px; font-weight: 900; margin: 6px 0 4px; letter-spacing: -0.02em; }}
    .kpi .sub {{ font-size: 12.5px; color: var(--muted); }}
    .callout {{
      background: var(--surface); border-left: 4px solid var(--accent);
      border-top: 1px solid var(--border); border-right: 1px solid var(--border); border-bottom: 1px solid var(--border);
      border-radius: 10px; padding: 16px 20px; margin: 22px 0;
    }}
    .callout.warn {{ border-left-color: var(--amber); }}
    .callout.good {{ border-left-color: var(--green); }}
    .chart-box {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px; margin: 22px 0 28px;
    }}
    .chart-title {{ font-weight: 800; font-size: 15px; margin-bottom: 4px; }}
    .chart-sub {{ font-size: 13px; color: var(--muted); margin-bottom: 12px; }}
    table {{
      width: 100%; border-collapse: collapse; margin: 16px 0 24px; font-size: 13.5px;
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
    }}
    th, td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ background: var(--surface-2); font-weight: 700; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    td.num, th.num {{ text-align: right; font-family: var(--mono); }}
    tr.hi {{ background: rgba(34,197,94,0.08); font-weight: 700; }}
    .footer {{ margin-top: 64px; padding-top: 24px; border-top: 1px solid var(--border); font-size: 13.5px; color: var(--muted); }}
  </style>
</head>
<body>
  <nav class="topbar">
    <div class="topbar-in">
      <div class="brand">math-for-llms <span>// peer-reviewed v2</span></div>
      <div class="nav-links">
        <a href="#erratum">Peer-Review Audit</a>
        <a href="#suite2">Micro-LM Controls</a>
        <a href="#dc">Rudin-Shapiro D&middot;H</a>
        <a href="#suite1">E8 Lattices</a>
        <a href="#suite3">Whistle ASR (p=0.0018)</a>
        <a href="https://github.com/marcelolx/math-for-llms">GitHub</a>
        <button class="theme-btn" id="themeBtn">Light Mode</button>
      </div>
    </div>
  </nav>

  <main class="article">
    <div class="prose">
      <div class="meta-row">
        <span class="pill">REVISED AFTER INDEPENDENT PEER REVIEW</span>
        <span class="pill-amber">GTX 1650 (4 GB VRAM)</span>
        <span>43 Controlled Micro-LM Runs &bull; 385-Clip Suite 1 &bull; 2,418-Clip Paired Bootstrap ASR</span>
      </div>
      <h1>What Actually Works for Small LLMs &amp; On-Device ASR?</h1>
      <p class="lead">
        Inspired by recent formal-mathematics repositories and established ML theory (Muon, QuIP#/QuaRot, nGPT, mHC),
        we ran three fully controlled experimental suites on a single 4 GB GTX 1650 &mdash; then subjected every line of code
        and claim to an independent skeptical peer review, fixed three genuine bugs, and reran everything with multi-seed
        controls and paired cluster-bootstrap confidence intervals.
      </p>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Muon vs. Tuned AdamW (3 seeds)</div>
        <div class="val" style="color:var(--green)">43.52 vs 55.64</div>
        <div class="sub">&minus;21.8% Val PPL (&plusmn;0.24 vs &plusmn;3.21 std, full 282k val)</div>
      </div>
      <div class="kpi">
        <div class="label">Whistle PT-BR v7 (Full Muon)</div>
        <div class="val" style="color:var(--green)">17.33% WER</div>
        <div class="sub">&minus;1.68 pp vs v5 (p&lt;0.0001); v6 vs AdamW &minus;0.49 pp (p=0.0018)</div>
      </div>
      <div class="kpi">
        <div class="label">Single-Stage RS1 (D&middot;H) Fix</div>
        <div class="val" style="color:var(--accent)">74.48 &rarr; 57.79</div>
        <div class="sub">Eliminates 90% of plain-H DC clipping (87% from tok_emb)</div>
      </div>
      <div class="kpi">
        <div class="label">Fixed-Rate E8 (Zero Overflow)</div>
        <div class="val" style="color:var(--purple)">10.17 / 15.71 dB</div>
        <div class="sub">Top weight SNR at 2/3/4-bit &amp; best 2/3-bit Whistle NLL</div>
      </div>
    </div>

    <section id="erratum" class="prose">
      <h2>0. What Independent Peer Review Caught &amp; Changed</h2>
      <div class="callout warn">
        <strong>Transparency first:</strong> Before publishing this v2 report, an independent read-only audit caught three
        real bugs and three missing controls in our v1 draft. Fixing them flipped two claims and made the remaining four
        far stronger:
        <ul style="margin-top:10px; margin-bottom:0;">
          <li><strong>Retracted 4-lane Cayley gain:</strong> Our v1 4-lane Cayley mixer started with identical lane copies and zero skew/gate weights, keeping skew gradients identically <code>0.0</code> &mdash; bit-for-bit identical to a 1-lane <code>0.5&times;</code> branch scale. Once we broke symmetry properly, <strong>both Sinkhorn and Cayley 4-lane mixers hurt perplexity and throughput</strong> at 12.6M scale.</li>
          <li><strong>Fixed A2 bit-budget overflow:</strong> Our v1 2-bit A2 codebook split a boundary shell and accepted 19 points (2.124 bpw) instead of 16. Using exact 16/64/256 nearest-codeword lookup, <strong>E8 achieves the highest weight SNR at every bit-width and best Whistle NLL at 2- and 3-bit</strong>.</li>
          <li><strong>Corrected DC-clipping mechanism &amp; tested true single-stage <code>D&middot;H</code>:</strong> The plain-<code>H</code> CQ4 spike on <code>HadamardMLP</code> came from DC-component clipping in tied <code>tok_emb</code> (87.3% of the spike) and attention, not quantized Kronecker weights. We also verified <strong>single-stage <code>D&middot;H</code></strong> directly (1 WHT, 0 extra multiplies) alongside random-sign and 2-stage controls.</li>
          <li><strong>Added fair controls:</strong> Tuned AdamW (<code>QK-Norm + 1/&radic;(2L)</code>) dropped AdamW from <code>74.98 &rarr; 55.64 &plusmn; 3.21</code>; fixing our <code>nGPT</code> temperature/weight-norm bugs flipped <code>nGPT+AdamW</code> to a win (<strong>52.44 PPL</strong>); and Suite 3 now includes the exact 2,800-step <strong>AdamW+EMA continuation control</strong> + 10k cluster-bootstrap CIs.</li>
        </ul>
      </div>
    </section>

    <section id="suite2">
      <div class="prose">
        <h2>1. Suite 2 v2: Tuned AdamW vs. Muon, Fixed nGPT &amp; Honest 4-Lane Negative Results</h2>
        <p>
          Across <strong>43 controlled FP32 runs</strong> on WikiText-103 (8k BPE, 12.29M tokens / 1,500 steps, evaluated on the
          <strong>full 282,624-token validation split</strong>), tuning AdamW with standard GPT-2 <code>1/&radic;(2L)</code>
          residual scaling and QK-RMSNorm recovers nearly 20 PPL (<code>74.98 &rarr; 55.64 &plusmn; 3.21</code>).
          Yet <strong>Hybrid Muon + QK-Norm</strong> still reaches <strong>43.52 &plusmn; 0.24 PPL</strong> (&minus;21.8% vs the best AdamW in our 3-LR sweep, 13&times; tighter
          seed variance), and <strong>nGPT (core components: <code>&radic;d_k</code> temperature, per-step weight normalization, <code>wd=0</code>)</strong> reaches <strong>52.44 PPL</strong> (single seed, within 1 std of tuned AdamW's <code>55.64 &plusmn; 3.21</code>).
          Meanwhile, non-degenerate 4-lane Sinkhorn and Cayley mixers consistently underperform simple 1-lane residuals.
        </p>
      </div>
      <div class="chart-box">
        <div class="chart-title">Suite 2 v2 &mdash; 12.59M Dense SwiGLU Validation Perplexity (Lower is Better, Full 282k Val Split)</div>
        <div class="chart-sub">Error bars show 3-seed standard deviation where n=3. Notice tuned AdamW (55.64), fixed nGPT (52.44), Muon+QK (43.52), and the true 4-lane regressions.</div>
        <div id="chart-suite2" style="height:410px;"></div>
      </div>
    </section>

    <section id="dc">
      <div class="prose">
        <h2>2. Single-Stage Rudin-Shapiro <code>D&middot;H</code> Fixes Plain-<code>H</code> CQ4 DC-Clipping</h2>
        <p>
          On our 3-seed 5.57M <code>WhistleHadamardMLP</code> + Muon models (where the small <code>16&times;16</code> and
          <code>24&times;24</code> Kronecker factors stay unquantized), identity-initialized Kronecker factors + SiLU write
          a strong DC mean into the residual stream. Tied <code>tok_emb</code> (3.15M params) and attention projections absorb
          this DC direction. Plain Sylvester <code>H_128</code> maps the all-ones vector <code>1</code> onto a single coefficient
          (magnitude <code>1.0</code>), which is clipped to <code>0.2415</code> by 16-level Gaussian Lloyd-Max &mdash; causing
          a <strong>+18.56 PPL</strong> collapse (<code>55.92 &rarr; 74.48</code>).
        </p>
        <p>
          Per-tensor quantization proves <strong>87.3%</strong> of the collapse comes from tied <code>tok_emb</code> alone
          (<code>72.12 PPL</code>). Pre-multiplying by a deterministic Rudin-Shapiro sign diagonal (<strong>randomized-Hadamard
          family</strong> of QuIP#/QuaRot, 1 WHT, zero extra multiplies) cuts the spike by <strong>90.0%</strong>
          (<code>74.48 &rarr; 57.79</code>) while provably bounding the DC Walsh coefficient at <code>0.125 &lt; 0.2415</code>
          (random &plusmn;1 signs exceed <code>0.2415</code> <strong>58%</strong> of the time):
        </p>
        <pre># Exact single-stage RS1 = diag(s_RS) @ H_128 evaluated in Suites 1 &amp; 2 (1 WHT, 0 extra multiplies)
rs_signs = torch.tensor([1.0 if ((k &amp; (k &gt;&gt; 1)).bit_count() % 2 == 0) else -1.0 for k in range(128)])
R1 = rs_signs[:, None] * H_128   # Guaranteed max DC Walsh coeff = 0.125 &lt; 0.2415 Lloyd-Max ceiling</pre>
      </div>
      <div class="chart-box">
        <div class="chart-title">Per-Tensor DC-Clipping Ablation on 3-Seed 5.57M HadamardMLP + Muon (FP32 = 55.92 &plusmn; 0.75)</div>
        <div class="chart-sub">Single-stage RS1 (D&middot;H) matches/edges random signs and 2-stage R2 with 1 WHT; E8-4bit finishes lowest at 57.43 PPL.</div>
        <div id="chart-dc" style="height:360px;"></div>
      </div>
    </section>

    <section id="suite1">
      <div class="prose">
        <h2>3. Suite 1: Strictly Fixed-Rate Lattice Quantization (Zero Overflow)</h2>
        <p>
          With exact <code>16 / 64 / 256</code> nearest-codeword lookup for <code>A2</code> (zero shell overflow) and
          complete-shell theta-series bounds for <code>D4</code> and <code>E8</code>, evaluated across all <strong>54.9M</strong>
          Whistle PT-BR weights and the full <strong>385-clip FLEURS-val</strong> split (<code>val.jsonl</code>, weight-only FP32
          activations), <strong>E8 achieves the highest weight SNR at every bit-width (2/3/4-bit) and the lowest NLL at 2- and 3-bit</strong>:
          at 2-bit (<code>2.125 bpw</code>), E8 reaches <code>10.17 dB / 0.968 NLL</code> vs 1D Lloyd-Max <code>9.33 dB / 1.166</code>
          and exact A2 <code>9.36 dB / 1.429</code>; at 3-bit (<code>3.125 bpw</code>), <code>15.71 dB / 0.441</code> vs 1D Lloyd-Max
          <code>14.63 dB / 0.461</code>. (At 4-bit zero-shot Whistle NLL, D4 <code>0.39455</code> and asymmetric Uniform-INT4 <code>0.39699</code> slightly edge E8 <code>0.39718</code>, while E8 leads 4-bit weight SNR at <code>21.18 dB</code> and beats 1D Lloyd-Max on 100% of Micro-LMs.)
        </p>
        <p>
          <em>Practical caveats:</em> On weights already trained with plain-<code>H</code> CQ4 QAT, matched plain-<code>H</code> CQ4
          (<code>0.373 NLL</code>) still beats zero-shot E8 (<code>0.397 NLL</code>). Also, while Conway-Sloane nearest-point
          decoding is <code>O(1)</code>, fixed-rate indexing into a 4.16B-point 4-bit E8 ball requires leader/Voronoi enumeration
          (not implemented here; 2-bit LUT schemes like QuIP# E8P are far simpler in hardware).
        </p>
      </div>
      <div class="chart-box">
        <div class="chart-title">Suite 1 &mdash; Whistle PT-BR 54.9M Weights SNR (dB) Across Strictly Fixed Bitrates</div>
        <div class="chart-sub">Single-stage RS1 (D&middot;H) rotation. E8 holds a +0.84 to +1.08 dB lead over fair 1D Lloyd-Max at 2-, 3-, and 4-bit.</div>
        <div id="chart-suite1" style="height:360px;"></div>
      </div>
    </section>

    <section id="suite3">
      <div class="prose">
        <h2>4. Suite 3: Whistle PT-BR Transfer &mdash; Hybrid Muon vs. Matched AdamW+EMA Control</h2>
        <p>
          Starting from our published 28.10 MiB <code>v5_soup</code> checkpoint (<code>val_loss = 0.3669</code>), we ran two
          2,800-step CQ W4A8 QAT continuations with matched data, schedule, EMA, and selection on <code>train_v4.jsonl</code> (same <code>seed=1337</code>,
          augmentations, cosine schedule, and <code>0.998/5</code> CPU EMA &mdash; both retaining <code>0.998^560 &approx; 32.6%</code>
          <code>v5_soup</code> weight; note AdamW control used single untuned <code>lr=3.5e-5</code> and <code>betas=(0.9, 0.98)</code> vs <code>(0.9, 0.95)</code> in HybridMuon's AdamW subgroup), then benchmarked all three <code>.cact</code> binaries back-to-back in a single native
          <code>cactus.transcribe()</code> CPU run (RTF <code>0.049</code>, p50 <code>576 ms</code>) with 10,000-resample
          <strong>cluster-level paired bootstrap 95% CIs</strong> (clustering FLEURS by its 346 unique reference sentences).
        </p>
      </div>
      <div class="chart-box">
        <div class="chart-title">Suite 3 &mdash; Unified Native Cactus CPU WER (%) Across 2,418 Full-Test Clips</div>
        <div class="chart-sub">Matched AdamW+EMA continuation shows zero gain (+0.01 pp, p=0.914). Hybrid Muon significantly improves FLEURS Clean (p=0.0018) and Speaker-Sim (p=0.0020).</div>
        <div id="chart-suite3" style="height:370px;"></div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Comparison (10k Cluster Bootstrap)</th>
            <th>Dataset</th>
            <th class="num">Baseline &rarr; Candidate</th>
            <th class="num">&Delta; WER</th>
            <th class="num">95% CI (pp)</th>
            <th class="num">p-value</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>v6_adamw_ctrl</code> vs <code>v5_soup</code></td>
            <td>FLEURS Clean (346 clusters)</td>
            <td class="num">19.01% &rarr; 19.03%</td>
            <td class="num">+0.01 pp</td>
            <td class="num">[&minus;0.20, +0.23]</td>
            <td class="num">0.9140 (ns)</td>
          </tr>
          <tr class="hi">
            <td><code>v6_muon_qat</code> vs <code>v6_adamw_ctrl</code></td>
            <td>FLEURS Clean (346 clusters)</td>
            <td class="num">19.03% &rarr; 18.54%</td>
            <td class="num">&minus;0.49 pp</td>
            <td class="num">[&minus;0.80, &minus;0.17]</td>
            <td class="num">0.0018 *</td>
          </tr>
          <tr class="hi">
            <td><code>v6_muon_qat</code> vs <code>v6_adamw_ctrl</code></td>
            <td>FLEURS Speaker-Sim (346 clusters)</td>
            <td class="num">24.00% &rarr; 23.39%</td>
            <td class="num">&minus;0.61 pp</td>
            <td class="num">[&minus;0.98, &minus;0.25]</td>
            <td class="num">0.0020 *</td>
          </tr>
          <tr class="hi">
            <td><code>v7_muon_full</code> vs <code>v6_muon_qat</code> (full 622h epoch)</td>
            <td>FLEURS Clean (346 clusters)</td>
            <td class="num">18.54% &rarr; 17.33%</td>
            <td class="num">&minus;1.21 pp</td>
            <td class="num">[&minus;1.54, &minus;0.88]</td>
            <td class="num">&lt;0.0001 *</td>
          </tr>
          <tr class="hi">
            <td><code>v7_muon_full</code> vs <code>v5_soup</code> (total Muon gain)</td>
            <td>FLEURS Clean / Speaker-Sim</td>
            <td class="num">19.01% &rarr; 17.33%</td>
            <td class="num">&minus;1.68 / &minus;1.89 pp</td>
            <td class="num">[&minus;2.12, &minus;1.25]</td>
            <td class="num">&lt;0.0001 *</td>
          </tr>
          <tr>
            <td><code>v7_muon_full</code> vs <code>v5_soup</code></td>
            <td>CV17 Clean (300 clips)</td>
            <td class="num">22.49% &rarr; 22.02%</td>
            <td class="num">&minus;0.47 pp</td>
            <td class="num">[&minus;1.92, +1.05]</td>
            <td class="num">0.5582 (ns)</td>
          </tr>
        </tbody>
      </table>
    </section>

    <section class="prose">
      <h2>5. Prior Art &amp; References</h2>
      <ul>
        <li><strong>Muon / Moonlight / Polar Express:</strong> Jordan et al. (2024); Liu et al. (2025); Amsel et al. (2025).</li>
        <li><strong>Randomized Hadamard &amp; E8 LLM Quantization:</strong> QuIP# (Tseng et al., ICML 2024); QuaRot (Ashkboos et al., 2024); SpinQuant (Liu et al., 2024).</li>
        <li><strong>Lattice Decoders &amp; Theta Series:</strong> Conway &amp; Sloane, <em>Sphere Packings, Lattices and Groups</em>; Rault &amp; Guillemot (2001).</li>
        <li><strong>nGPT, QK-Norm &amp; Multi-Lane Residuals:</strong> Loshchilov et al. (2024); Dehghani et al. (2023); Zhu et al. (Hyper-Connections, 2024); DeepSeek mHC (2025).</li>
      </ul>
    </section>

    <div class="footer">
      All raw JSON logs, training scripts, and evaluation runners are open-sourced at
      <a href="https://github.com/marcelolx/math-for-llms">github.com/marcelolx/math-for-llms</a>.
      Whistle PT-BR v6 weights: <a href="https://huggingface.co/marcelolx/whistle-ptbr">huggingface.co/marcelolx/whistle-ptbr</a>.
    </div>
  </main>

  <script>
    const DATA = {payload};
    let isLight = false;
    function layoutBase() {{
      return {{
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: {{ color: isLight ? '#0f172a' : '#e2e8f0', family: 'Inter, system-ui, sans-serif', size: 12.5 }},
        margin: {{ l: 55, r: 24, t: 18, b: 85 }},
        xaxis: {{ gridcolor: isLight ? '#e2e8f0' : '#1e293b' }},
        yaxis: {{ gridcolor: isLight ? '#e2e8f0' : '#1e293b' }},
      }};
    }}

    function renderAll() {{
      const f = DATA.suite2;
      const keys = [
        ['10_mhc_adamw_cayley', '4-Lane Cayley<br>(AdamW, n=3)', '#ef4444'],
        ['09_mhc_adamw_sinkhorn', '4-Lane Sinkhorn<br>(AdamW, n=3)', '#f97316'],
        ['01_adamw_lr1.5e3_std', 'AdamW Naive<br>(1.5e-3)', '#64748b'],
        ['04_adamw_lr3e3_half', 'AdamW 0.5x<br>(3e-3, n=3)', '#94a3b8'],
        ['06c_adamw_lr3e3_qk_scaled', 'Tuned AdamW<br>(QK+1/√2L, n=3)', '#38bdf8'],
        ['18_ngpt_fixed_adamw', 'Fixed nGPT<br>(AdamW, wd=0)', '#a855f7'],
        ['19_ngpt_fixed_muon', 'Fixed nGPT<br>(Muon, wd=0)', '#c084fc'],
        ['14_mhc_muon_cayley', '4-Lane Cayley<br>(Muon, n=3)', '#f59e0b'],
        ['13_mhc_muon_sinkhorn', '4-Lane Sinkhorn<br>(Muon, n=3)', '#fbbf24'],
        ['11_muon_qk_std', 'Muon + QK-Norm<br>(1-lane, n=3)', '#22c55e'],
      ];
      Plotly.newPlot('chart-suite2', [{{
        type: 'bar',
        x: keys.map(k => k[1]),
        y: keys.map(k => f[k[0]].fp_ppl_mean),
        error_y: {{ type: 'data', array: keys.map(k => f[k[0]].fp_ppl_std), visible: true, color: isLight ? '#0f172a' : '#f8fafc' }},
        marker: {{ color: keys.map(k => k[2]), line: {{ width: 0 }} }},
        text: keys.map(k => f[k[0]].fp_ppl_mean.toFixed(2)),
        textposition: 'outside',
      }}], {{ ...layoutBase(), yaxis: {{ ...layoutBase().yaxis, title: 'Val Perplexity (full 282k val)', range: [0, 170] }} }}, {{ responsive: true, displayModeBar: false }});

      // Chart 2: DC-clipping per-tensor breakdown on 3-seed HadamardMLP + Muon
      const had = f['21_compact_had_muon'];
      const scopes = ['All Quantized', 'tok_emb Only (Tied)', 'Attention Only'];
      const methods = [
        ['Plain H (CQ4)', [had.quant_ppl_mean.cq4, had.dc_breakdown_mean.tok_emb_only.cq4, had.dc_breakdown_mean.attn_only.cq4], '#ef4444'],
        ['Single-Stage RS1 (D·H)', [had.quant_ppl_mean.rs1_cq4, had.dc_breakdown_mean.tok_emb_only.rs1_cq4, had.dc_breakdown_mean.attn_only.rs1_cq4], '#22c55e'],
        ['Random Sign (D_r·H)', [had.quant_ppl_mean.rand1_cq4, had.dc_breakdown_mean.tok_emb_only.rand1_cq4, had.dc_breakdown_mean.attn_only.rand1_cq4], '#38bdf8'],
        ['2-Stage R2', [had.quant_ppl_mean.r2_cq4, had.dc_breakdown_mean.tok_emb_only.r2_cq4, had.dc_breakdown_mean.attn_only.r2_cq4], '#a855f7'],
      ];
      Plotly.newPlot('chart-dc', methods.map(m => ({{
        type: 'bar', name: m[0], x: scopes, y: m[1], marker: {{ color: m[2] }},
        text: m[1].map(v => v.toFixed(2)), textposition: 'outside',
      }})), {{
        ...layoutBase(), barmode: 'group',
        yaxis: {{ ...layoutBase().yaxis, title: 'Zero-Shot Val PPL (FP32 = 55.92)', range: [50, 80] }},
        legend: {{ orientation: 'h', y: 1.12 }},
        margin: {{ l: 55, r: 24, t: 36, b: 50 }},
      }}, {{ responsive: true, displayModeBar: false }});

      // Chart 3: Suite 1 Whistle SNR by bitrate
      const w = Object.fromEntries(DATA.suite1.whistle_fixed_rate.map(r => [r.method, r.snr_db]));
      const rates = ['2-bit (2.125 bpw)', '3-bit (3.125 bpw)', '4-bit (4.125 bpw)'];
      const s1Series = [
        ['Uniform (asym)', [w['Uniform-INT2 (asym, 2.250 bpw)'], w['Uniform-INT3 (asym, 3.250 bpw)'], w['Uniform-INT4 (asym, 4.250 bpw)']], '#64748b'],
        ['1D Lloyd-Max (RS1)', [w['1D Lloyd-Max 2b (RS1 D*H)'], w['1D Lloyd-Max 3b (RS1 D*H)'], w['1D Lloyd-Max 4b (RS1 D*H)']], '#38bdf8'],
        ['A2 Hexagonal (exact)', [w['A2 Hexagonal 2b (RS1 D*H)'], w['A2 Hexagonal 3b (RS1 D*H)'], w['A2 Hexagonal 4b (RS1 D*H)']], '#f59e0b'],
        ['D4 Lattice (RS1)', [w['D4 Lattice 2b (RS1 D*H)'], w['D4 Lattice 3b (RS1 D*H)'], w['D4 Lattice 4b (RS1 D*H)']], '#a855f7'],
        ['E8 Lattice (RS1)', [w['E8 Lattice 2b (RS1 D*H)'], w['E8 Lattice 3b (RS1 D*H)'], w['E8 Lattice 4b (RS1 D*H)']], '#22c55e'],
      ];
      Plotly.newPlot('chart-suite1', s1Series.map(s => ({{
        type: 'bar', name: s[0], x: rates, y: s[1], marker: {{ color: s[2] }},
        text: s[1].map(v => v.toFixed(2)), textposition: 'outside',
      }})), {{
        ...layoutBase(), barmode: 'group',
        yaxis: {{ ...layoutBase().yaxis, title: 'Whistle 54.9M Weight SNR (dB, higher=better)', range: [0, 24] }},
        legend: {{ orientation: 'h', y: 1.12 }},
        margin: {{ l: 55, r: 24, t: 36, b: 50 }},
      }}, {{ responsive: true, displayModeBar: false }});

      // Chart 4: Suite 3 Unified Cactus WER
      const m3 = DATA.suite3.models;
      const dsLabels = ['FLEURS Clean<br>(909 clips / 346 sents)', 'CV17 Clean<br>(300 clips)', 'FLEURS Speaker-Sim', 'CV17 Speaker-Sim'];
      const dsKeys = ['fleurs_clean', 'cv17_clean', 'fleurs_spk', 'cv17_spk'];
      const mSeries = [
        ['v5_soup (Baseline)', 'v5_soup', '#64748b'],
        ['v6_adamw_ctrl (2.8k AdamW+EMA)', 'v6_adamw_ctrl', '#f59e0b'],
        ['v6_muon_qat (2.8k Muon+EMA)', 'v6_muon_qat', '#38bdf8'],
        ['v7_muon_full (Full 622h Muon)', 'v7_muon_full', '#22c55e'],
      ];
      Plotly.newPlot('chart-suite3', mSeries.map(s => ({{
        type: 'bar', name: s[0], x: dsLabels,
        y: dsKeys.map(k => m3[s[1]][k].wer_pct),
        marker: {{ color: s[2] }},
        text: dsKeys.map(k => m3[s[1]][k].wer_pct.toFixed(2) + '%'),
        textposition: 'outside',
      }})), {{
        ...layoutBase(), barmode: 'group',
        yaxis: {{ ...layoutBase().yaxis, title: 'Word Error Rate (%, lower=better)', range: [14, 33] }},
        legend: {{ orientation: 'h', y: 1.12 }},
        margin: {{ l: 55, r: 24, t: 36, b: 60 }},
      }}, {{ responsive: true, displayModeBar: false }});
    }}

    document.getElementById('themeBtn').addEventListener('click', () => {{
      isLight = !isLight;
      document.body.classList.toggle('light', isLight);
      document.getElementById('themeBtn').textContent = isLight ? 'Dark Mode' : 'Light Mode';
      renderAll();
    }});
    renderAll();
  </script>
</body>
</html>
"""
    out = DOCS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"[Blog] Generated {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
