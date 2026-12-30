"""Generate the editorial GitHub Pages publication (docs/index.html)
directly from verified post-peer-review JSON logs in results/.

Visual design system inspired by warm-paper mathematical catalogues:
flat layout, thin 1px rules, Newsreader serif display/headings + Geist sans body,
warm paper (#f8f8f3) + deep forest ink (#24352f), green (#285d49) for verified wins,
muted violet (#665584) for nuanced findings, and neutral gray (#59615b) for negative results.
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
    g3a = json.loads((RESULTS_DIR / "phase3_gate3a" / "summary_gate3a.json").read_text(encoding="utf-8"))
    g3b = json.loads((RESULTS_DIR / "phase3_gate3b" / "summary_gate3b.json").read_text(encoding="utf-8"))
    g3bp = json.loads((RESULTS_DIR / "phase3_gate3b_plus" / "summary_gate3b_plus.json").read_text(encoding="utf-8"))
    g3c = json.loads((RESULTS_DIR / "phase3_gate3c" / "analysis_gate3c.json").read_text(encoding="utf-8"))
    g3d = json.loads((RESULTS_DIR / "phase3_gate3d" / "summary_gate3d.json").read_text(encoding="utf-8"))
    g3e = json.loads((RESULTS_DIR / "phase3_gate3e" / "analysis_gate3e.json").read_text(encoding="utf-8"))
    g3f = json.loads((RESULTS_DIR / "phase3_gate3f" / "summary_gate3f.json").read_text(encoding="utf-8"))
    g3g_a = json.loads((RESULTS_DIR / "phase3_gate3g" / "analysis_gate3g.json").read_text(encoding="utf-8"))
    g3g_b = json.loads((RESULTS_DIR / "phase3_gate3g" / "exp_3g1b_exploratory_mechanistic.json").read_text(encoding="utf-8"))
    g3g_v = json.loads((RESULTS_DIR / "phase3_gate3g" / "audit_verification_3g.json").read_text(encoding="utf-8"))
    g3h = json.loads((RESULTS_DIR / "phase3_gate3h" / "analysis_gate3h.json").read_text(encoding="utf-8"))
    g5p3 = json.loads((RESULTS_DIR / "phase5_gate5p" / "summary_5p3_100m_scaling.json").read_text(encoding="utf-8"))
    g5t2 = json.loads((RESULTS_DIR / "phase5_gate5t" / "track_5t2_onnx_58m_decode.json").read_text(encoding="utf-8"))
    g5v1_t1 = json.loads((RESULTS_DIR / "phase5_gate5v" / "summary_5v2_tier1_engram.json").read_text(encoding="utf-8"))
    g5x1 = json.loads((RESULTS_DIR / "phase5_gate5x" / "summary_5x1_kfac.json").read_text(encoding="utf-8"))
    payload = json.dumps({
        "suite1": s1,
        "suite2": s2["families"],
        "suite3": {"models": s3_models},
        "phase3": {
            "g3a": g3a,
            "g3b": g3b["arms"],
            "g3bp": g3bp["arms"],
            "g3c": g3c["lm_summary"],
            "g3d": g3d["arm_summaries"],
            "g3e": g3e["lm_summary"],
            "g3f": {
                "lm": g3f["lm_arms"],
                "mqar": g3f["mqar_arms"],
            },
            "g3g": {
                "prereg": g3g_a["micro_lm_arm_summary"],
                "explor": g3g_b["summary"],
                "audit_e8": g3g_v["h3_calibrated_e8_control"]["summary"],
            },
            "g3h": g3h["arm_summary"],
        },
        "phase5": {
            "scaling": g5p3["four_point_scaling_law"],
            "onnx58m": {
                "champ_t6": g5t2["models"]["5t_lrg_champ_g6"]["benchmark"]["by_threads"]["threads_6"],
                "dense_t6": g5t2["models"]["5t_lrg_dense"]["benchmark"]["by_threads"]["threads_6"],
                "kv_ratio": g5t2["comparison"]["kv_ratio_dense_over_champ"],
                "speedup_t6": g5t2["comparison"]["speedup_champ_over_dense"]["threads_6"],
            },
            "kfac": g5x1["arms_2seed_mean"],
            "tier1_engram": g5v1_t1["precision_2seed_mean"],
        },
    })

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Math for Small LLMs — Peer-Reviewed Empirical Catalogue</title>
  <meta name="description" content="A peer-reviewed empirical catalogue of optimization, quantization geometry, residual-stream mixers, and hyperspherical normalization for small LLMs and on-device ASR." />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap" rel="stylesheet" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --paper: #f8f8f3;
      --surface: #fffefa;
      --ink: #24352f;
      --proof-ink: #2c3630;
      --muted: #5e6862;
      --rule: #d6ddd4;
      --rule-strong: #b9c6bc;
      --control-line: #87988b;
      --green: #285d49;
      --green-wash: #e7efe7;
      --violet: #665584;
      --violet-wash: #eee9f4;
      --neutral-status: #59615b;
      --neutral-wash: #eeeee8;
      --focus: #60529a;
      --selection: #d8e7d8;
      --selection-ink: #173b2c;
      --link-hover: #123f2d;
      --link-rule: #a4baaa;
      --code-ink: #385345;
      --code-surface: #f0f2eb;
      --serif: "Newsreader", Georgia, "Times New Roman", serif;
      --sans: "Geist", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --gutter: clamp(20px, 5vw, 72px);
    }}

    * {{ box-sizing: border-box; }}
    ::selection {{ background: var(--selection); color: var(--selection-ink); }}
    :focus-visible {{ outline: 2px solid var(--focus); outline-offset: 2px; }}

    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 16px;
      line-height: 1.7;
      -webkit-font-smoothing: antialiased;
    }}

    a {{
      color: var(--green);
      text-decoration: underline;
      text-decoration-color: var(--link-rule);
      text-underline-offset: 3px;
      text-decoration-thickness: 1px;
      transition: color 0.12s ease, text-decoration-color 0.12s ease;
    }}
    a:hover {{
      color: var(--link-hover);
      text-decoration-color: var(--green);
    }}
    @media (prefers-reduced-motion: reduce) {{
      html {{ scroll-behavior: auto; }}
      a {{ transition: none; }}
    }}

    .container {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 0 var(--gutter);
    }}

    /* Top editorial masthead */
    header.masthead {{
      border-bottom: 1px solid var(--rule);
      padding: 20px 0 18px;
    }}
    .masthead-in {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 20px;
      flex-wrap: wrap;
    }}
    .brand {{
      font-family: var(--serif);
      font-size: 25px;
      font-weight: 400;
      letter-spacing: -0.02em;
      color: var(--ink);
      text-decoration: none;
    }}
    .brand:hover {{ color: var(--green); }}
    .top-nav {{
      display: flex;
      gap: 22px;
      flex-wrap: wrap;
      font-size: 14px;
      color: var(--muted);
    }}
    .top-nav a {{
      color: var(--muted);
      text-decoration-color: transparent;
    }}
    .top-nav a:hover {{
      color: var(--ink);
      text-decoration-color: var(--rule-strong);
    }}

    /* Hero */
    .hero {{
      padding: clamp(36px, 5vw, 64px) 0 36px;
      border-bottom: 1px solid var(--rule);
    }}
    .eyebrow {{
      font-size: 13px;
      color: var(--muted);
      letter-spacing: 0.01em;
      margin: 0 0 14px;
    }}
    h1 {{
      font-family: var(--serif);
      font-size: clamp(38px, 4.8vw, 64px);
      font-weight: 400;
      line-height: 1.04;
      letter-spacing: -0.032em;
      margin: 0 0 22px;
      max-width: 18ch;
      color: var(--ink);
    }}
    .intro {{
      font-size: 17px;
      line-height: 1.66;
      color: var(--proof-ink);
      max-width: 66ch;
      margin: 0 0 22px;
    }}
    .meta-line {{
      font-size: 13px;
      color: var(--muted);
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
    }}

    /* Catalogue controls & ruled findings index */
    .catalogue {{
      padding: 28px 0 42px;
      border-bottom: 1px solid var(--rule-strong);
    }}
    .controls {{
      display: flex;
      gap: 12px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }}
    .search-input {{
      flex: 1 1 260px;
      height: 44px;
      padding: 10px 13px;
      font-family: var(--sans);
      font-size: 15px;
      color: var(--ink);
      background: var(--surface);
      border: 1px solid var(--control-line);
      border-radius: 4px;
    }}
    .search-input::placeholder {{ color: #626d64; }}
    .filter-group {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .filter-btn {{
      height: 44px;
      padding: 0 13px;
      font-family: var(--sans);
      font-size: 14px;
      font-weight: 500;
      color: var(--muted);
      background: var(--surface);
      border: 1px solid var(--rule-strong);
      border-radius: 4px;
      cursor: pointer;
    }}
    .filter-btn[aria-pressed="true"] {{
      background: var(--green-wash);
      color: var(--green);
      border-color: var(--green);
    }}

    .index-list {{
      list-style: none;
      margin: 0;
      padding: 0;
      border-top: 1px solid var(--rule);
    }}
    .index-row {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 13.5rem;
      gap: 24px;
      align-items: start;
      padding: 24px 0;
      border-bottom: 1px solid var(--rule);
    }}
    .index-row[hidden] {{ display: none; }}
    .row-id {{
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .row-title {{
      font-family: var(--serif);
      font-size: clamp(22px, 2vw, 26px);
      font-weight: 400;
      line-height: 1.2;
      letter-spacing: -0.017em;
      margin: 0 0 8px;
    }}
    .row-title a {{
      color: var(--ink);
      text-decoration-color: transparent;
    }}
    .row-title a:hover {{
      color: var(--green);
      text-decoration-color: var(--link-rule);
    }}
    .row-summary {{
      margin: 0;
      font-size: 15px;
      line-height: 1.62;
      color: var(--muted);
      max-width: 66ch;
    }}
    .row-status {{
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 6px;
      padding-top: 4px;
    }}
    .status-badge {{
      display: inline-block;
      font-size: 13px;
      font-weight: 500;
      line-height: 1.2;
      padding: 5px 9px;
      border-radius: 3px;
      white-space: nowrap;
    }}
    .status-verified {{ background: var(--green-wash); color: var(--green); }}
    .status-nuanced {{ background: var(--violet-wash); color: var(--violet); }}
    .status-negative {{ background: var(--neutral-wash); color: var(--neutral-status); }}
    .status-note {{ font-size: 13px; color: var(--muted); line-height: 1.45; }}

    /* Reading body: sticky narrow TOC + 74ch article column */
    .reading-grid {{
      display: grid;
      grid-template-columns: 210px minmax(0, 1fr);
      gap: clamp(32px, 5vw, 72px);
      padding: 44px 0 80px;
      align-items: start;
    }}
    aside.toc {{
      position: sticky;
      top: 28px;
      font-size: 13.5px;
    }}
    .toc-label {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin: 0 0 12px;
      font-weight: 500;
    }}
    .toc ul {{
      list-style: none;
      margin: 0;
      padding: 0;
      border-left: 1px solid var(--rule);
    }}
    .toc li a {{
      display: block;
      padding: 6px 0 6px 14px;
      margin-left: -1px;
      border-left: 2px solid transparent;
      color: var(--muted);
      text-decoration: none;
      line-height: 1.4;
    }}
    .toc li a:hover {{ color: var(--ink); }}
    .toc li a.active {{
      color: var(--green);
      border-left-color: var(--green);
      font-weight: 500;
    }}

    article.prose {{
      min-width: 0;
      max-width: 76ch;
    }}
    article section {{
      padding-bottom: 44px;
      margin-bottom: 44px;
      border-bottom: 1px solid var(--rule);
    }}
    article section:last-of-type {{ border-bottom: none; margin-bottom: 0; }}

    h2 {{
      font-family: var(--serif);
      font-size: clamp(27px, 2.8vw, 35px);
      font-weight: 400;
      line-height: 1.15;
      letter-spacing: -0.022em;
      margin: 0 0 16px;
      color: var(--ink);
    }}
    h3 {{
      font-family: var(--serif);
      font-size: 21px;
      font-weight: 400;
      line-height: 1.25;
      margin: 28px 0 10px;
      color: var(--ink);
    }}
    p {{
      margin: 0 0 16px;
      color: var(--proof-ink);
    }}
    ul, ol {{
      margin: 0 0 18px;
      padding-left: 22px;
      color: var(--proof-ink);
    }}
    li {{ margin-bottom: 8px; }}
    .lead-serif {{
      font-family: var(--serif);
      font-size: 19px;
      line-height: 1.72;
      color: var(--proof-ink);
    }}

    code {{
      font-family: var(--mono);
      font-size: 0.86em;
      background: var(--code-surface);
      color: var(--code-ink);
      padding: 1.5px 5px;
      border-radius: 2px;
    }}
    pre {{
      background: var(--code-surface);
      color: var(--code-ink);
      border-top: 1px solid var(--rule);
      border-bottom: 1px solid var(--rule);
      padding: 15px 18px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 13.5px;
      line-height: 1.58;
      margin: 18px 0 24px;
    }}

    /* Flat editorial note */
    .note {{
      border-left: 2px solid var(--violet);
      background: var(--surface);
      padding: 14px 18px;
      margin: 20px 0 24px;
      font-size: 15px;
    }}
    .note strong {{ color: var(--violet); font-weight: 600; }}

    /* Flat figures */
    figure.chart-fig {{
      margin: 24px 0 30px;
      padding: 18px 18px 10px;
      background: var(--surface);
      border-top: 1px solid var(--rule-strong);
      border-bottom: 1px solid var(--rule-strong);
    }}
    figure.chart-fig figcaption {{
      font-size: 13.5px;
      color: var(--muted);
      margin-bottom: 10px;
      line-height: 1.5;
    }}
    figure.chart-fig figcaption strong {{
      color: var(--ink);
      font-weight: 600;
    }}

    /* Open horizontal-rule tables */
    .table-wrap {{
      overflow-x: auto;
      margin: 20px 0 26px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
      line-height: 1.45;
      font-variant-numeric: tabular-nums;
    }}
    th, td {{
      padding: 9px 10px;
      border-bottom: 1px solid var(--rule);
      text-align: left;
      vertical-align: top;
    }}
    thead th {{
      border-top: 1px solid var(--rule-strong);
      border-bottom: 1px solid var(--rule-strong);
      font-size: 12.5px;
      font-weight: 500;
      color: var(--muted);
      white-space: nowrap;
    }}
    th.num, td.num {{
      text-align: right;
      font-family: var(--mono);
      font-size: 13px;
      white-space: nowrap;
    }}
    tr.hi td {{
      background: var(--green-wash);
      color: var(--ink);
      font-weight: 500;
    }}

    footer.site-footer {{
      border-top: 1px solid var(--rule-strong);
      padding: 26px 0 48px;
      font-size: 13.5px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }}

    @media (max-width: 860px) {{
      .reading-grid {{
        grid-template-columns: 1fr;
        gap: 28px;
      }}
      aside.toc {{
        position: static;
        padding-bottom: 16px;
        border-bottom: 1px solid var(--rule);
      }}
      .toc ul {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px 16px;
        border-left: none;
      }}
      .toc li a {{
        padding: 3px 0;
        border-left: none;
      }}
    }}
    @media (max-width: 720px) {{
      .index-row {{
        grid-template-columns: 1fr;
        gap: 10px;
      }}
    }}
  </style>
</head>
<body>
  <header class="masthead">
    <div class="container masthead-in">
      <a class="brand" href="#">Math for Small LLMs</a>
      <nav class="top-nav" aria-label="Primary">
        <a href="#index">Findings index</a>
        <a href="#audit">Audit</a>
        <a href="#phase3">Phase 3</a>
        <a href="#phase5">Phase 5 &amp; Wave 3</a>
        <a href="https://github.com/marcelolx/math-for-llms/blob/main/REPORT.md">Full report</a>
        <a href="https://github.com/marcelolx/math-for-llms">GitHub</a>
        <a href="https://huggingface.co/marcelolx/bemtevi">Bem-te-vi ASR</a>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="hero">
      <p class="eyebrow">Peer-reviewed empirical catalogue &middot; Local GTX 1650 + M4 Pro ($0 cloud) &middot; Open source</p>
      <h1>What actually improves small LLMs &amp; on-device ASR</h1>
      <p class="intro">
        A fully audited, reproducible engineering catalogue testing optimization geometry, fixed-rate lattice
        quantization, hybrid long-context attention, off-chip lexical &amp; episodic memory, curvature pruning, and
        zero-PyTorch ONNX deployment across <strong>20 controlled gates (Suites 1&ndash;3, Phase 3 3A&ndash;3H,
        Phase 5 &amp; Wave 3 5A&ndash;5X)</strong>. Every gate is SHA-256 pre-registered, multi-seed tested, and
        verified by an independent read-only CPU audit &mdash; publishing every honest negative alongside every win.
      </p>
      <div class="meta-line">
        <span><strong>Suites 1&ndash;3:</strong> 43 Micro-LM runs &middot; 54.9M Whistle weights &middot; 2,418 ASR clips</span>
        <span><strong>Phase 3 (9 Gates 3A&ndash;3H):</strong> Sub-FLOP <code>3f_champion</code> (&minus;2.33 to &minus;5.29 PPL)</span>
        <span><strong>Phase 5 &amp; Wave 3 (11 Gates 5A&ndash;5X):</strong> <code>12.8M&rarr;94.2M</code> scaling &middot; <code>498.7 tok/s</code> @8K ONNX CPU &middot; <code>K-FAC</code> 99.3% factual decoupling &middot; <code>9.45%</code> PT-BR edge rescorer</span>
      </div>
    </section>

    <section id="index" class="catalogue" aria-label="Findings catalogue">
      <div class="controls">
        <input id="searchInput" class="search-input" type="search" placeholder="Filter findings (press / to focus, Esc to clear)..." aria-label="Filter findings" />
        <div class="filter-group" role="group" aria-label="Filter by outcome">
          <button class="filter-btn" data-filter="all" aria-pressed="true">All (20)</button>
          <button class="filter-btn" data-filter="verified" aria-pressed="false">Verified</button>
          <button class="filter-btn" data-filter="nuanced" aria-pressed="false">Nuanced</button>
          <button class="filter-btn" data-filter="negative" aria-pressed="false">Negative</button>
        </div>
      </div>

      <ol class="index-list" id="findingsList">
        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 01 &middot; SUITE 3 &middot; ON-DEVICE ASR</div>
            <h3 class="row-title"><a href="#suite3">Hybrid Muon CQ W4A8 QAT transfers to 28.10 MiB Whistle PT-BR</a></h3>
            <p class="row-summary">
              Outperforms a matched-protocol 2,800-step AdamW+EMA continuation control (<code>19.03% &rarr; 18.54%</code>,
              <code>p = 0.0018</code> on 346 FLEURS sentence clusters), and reaches <strong>17.33% FLEURS WER</strong>
              (<code>&minus;1.68 pp</code> vs <code>v5_soup</code>, <code>p &lt; 0.0001</code>) after one full 622-hour epoch
              with zero extra bytes or CPU latency.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Verified &middot; p &lt; 0.0001</span>
            <span class="status-note">19.01% &rarr; 17.33% FLEURS WER &middot; 22.63% 4-bench mean</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 02 &middot; SUITE 2 &middot; OPTIMIZATION</div>
            <h3 class="row-title"><a href="#suite2">Hybrid Muon + QK-Norm beats the best swept AdamW by &minus;21.8%</a></h3>
            <p class="row-summary">
              On 12.59M dense SwiGLU Micro-LMs (3 seeds, full 282k val split), GPT-2 <code>1/&radic;(2L)</code> scaling +
              QK-Norm drops AdamW from <code>74.98 &rarr; 55.64 &plusmn; 3.21 PPL</code>, yet Muon + QK-Norm still reaches
              <strong>43.52 &plusmn; 0.24 PPL</strong> with 13&times; lower seed variance.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Verified &middot; &minus;21.8% PPL</span>
            <span class="status-note">43.52 &plusmn; 0.24 vs 55.64 &plusmn; 3.21 (n=3 seeds)</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 03 &middot; SUITE 2C &middot; ROTATED QUANTIZATION</div>
            <h3 class="row-title"><a href="#dc">Single-stage Rudin-Shapiro D&middot;H eliminates 90% of plain-H DC clipping</a></h3>
            <p class="row-summary">
              On 3-seed 5.57M <code>HadamardMLP</code> models, plain Sylvester <code>H_128</code> spikes zero-shot CQ4
              by <code>+18.56 PPL</code> (<code>55.92 &rarr; 74.48</code>), with per-tensor ablation proving 87.3% comes from
              tied <code>tok_emb</code>. One-stage <code>D_RS &middot; H_128</code> (1 WHT, 0 extra multiplies) cuts it to
              <strong>57.79 PPL</strong> and deterministically bounds the DC Walsh entry at <code>0.125 &lt; 0.2415</code>.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Verified &middot; &minus;90% spike</span>
            <span class="status-note">74.48 &rarr; 57.79 PPL &middot; exact DC bound 0.125</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 04 &middot; SUITE 1 &middot; LATTICE GEOMETRY</div>
            <h3 class="row-title"><a href="#suite1">Strictly fixed-rate E8 leads weight SNR at 2/3/4-bit and Whistle NLL at 2/3-bit</a></h3>
            <p class="row-summary">
              With exact <code>16/64/256</code> nearest-codeword <code>A2</code> (zero overflow) and complete-shell theta
              bounds for <code>D4</code>/<code>E8</code> across 54.9M Whistle weights and 385 FLEURS-val clips, <code>E8</code>
              outperforms fair 1D Lloyd-Max by <code>+0.84 to +1.08 dB</code> at 2/3/4-bit and cuts 2/3-bit NLL penalty by ~25%.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Verified &middot; 2/3/4-bit SNR</span>
            <span class="status-note">10.17 / 15.71 / 21.18 dB &middot; 4-bit indexing caveat</span>
          </div>
        </li>

        <li class="index-row" data-status="nuanced">
          <div>
            <div class="row-id">FINDING 05 &middot; SUITE 2 &middot; HYPERSPHERICAL NORMALIZATION</div>
            <h3 class="row-title"><a href="#suite2">Core nGPT components improve AdamW to 52.44 PPL (single seed)</a></h3>
            <p class="row-summary">
              Fixing an earlier 8&times; attention temperature cancellation bug and adding per-step unit-sphere weight
              projection (<code>wd = 0</code>) flipped our v1 negative result: <code>nGPT + AdamW</code> reached
              <strong>52.44 PPL</strong> (single seed, within 1 std of tuned AdamW <code>55.64 &plusmn; 3.21</code>).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-nuanced">Nuanced &middot; single seed</span>
            <span class="status-note">52.44 PPL (AdamW) &middot; 45.84 PPL (Muon)</span>
          </div>
        </li>

        <li class="index-row" data-status="negative">
          <div>
            <div class="row-id">FINDING 06 &middot; SUITE 2B &middot; MULTI-LANE RESIDUALS</div>
            <h3 class="row-title"><a href="#suite2">Non-degenerate 4-lane Sinkhorn &amp; Cayley mHC hurt at 12.6M scale</a></h3>
            <p class="row-summary">
              Once lane symmetry is properly broken (<code>lane_div = 0.39&ndash;0.83</code>, <code>M^T M = I</code> to
              <code>2.4e-7</code>), both Sinkhorn and Cayley <code>SO(4)</code> underperform matched 1-lane controls under
              both AdamW (<code>84.89 / 114.56</code> vs <code>64.21</code>) and Muon (<code>44.54 / 45.03</code> vs <code>43.52</code>)
              at ~35% lower throughput.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-negative">Negative result</span>
            <span class="status-note">Retracted v1 degenerate 4-lane claim (n=3 seeds)</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 07 &middot; PHASE 3 GATE 3B+ &middot; ZERO-MAC DEPTH REBALANCING</div>
            <h3 class="row-title"><a href="#phase3">R=1 folded per-layer affine+gate improves dense LMs at 1.00&times; decode latency</a></h3>
            <p class="row-summary">
              Adding zero-init per-layer <code>(shift, scale, gate)</code> (<code>+13.8k</code> params, no MLP) cuts
              <code>&minus;0.210 PPL</code> across 3 seeds (<code>43.565 &rarr; 43.355</code>, <code>p = 0.0053</code>,
              Family-A Holm <code>0.0475</code>), while <code>adaln_r1</code> reaches <code>43.256</code> and persists at
              2,642 steps (<code>36.530</code> vs <code>36.852</code>, <code>&minus;0.87%</code>). Algebraic weight folding
              absorbs all ops into norm scales, output rows, and <code>+31.5 KB</code> FP16 biases for exact
              <strong>1.00&times; GPU/CPU latency</strong> (<code>8.01 ms</code> / <code>6.70 ms</code>).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted &middot; Target A</span>
            <span class="status-note">&minus;0.21 to &minus;0.31 PPL &middot; 0 extra MACs &middot; 1.00&times; lat</span>
          </div>
        </li>

        <li class="index-row" data-status="nuanced">
          <div>
            <div class="row-id">FINDING 08 &middot; PHASE 3 GATES 3B &amp; 3B+ &middot; LOOPED DEPTH &amp; HIGH-TPP</div>
            <h3 class="row-title"><a href="#phase3">Looped transformers (LOOM+AdaLN, SRP) lose iso-train-FLOP at ~1 TPP and nearly close the gap at 41&ndash;62 TPP</a></h3>
            <p class="row-summary">
              At ~1 TPP, <code>LOOM 6L&times;2+AdaLN</code> wins iso-token by <code>&minus;1.55 PPL</code>
              (<code>p_holm = 0.0236</code>) yet loses <code>+4.93 PPL</code> to iso-train-FLOP 6L dense
              (<code>36.852</code>). In our High-TPP stress test (<code>d=160, 4L</code>, 41&ndash;62 non-emb TPP),
              <code>LOOM 4L&times;2+AdaLN</code> (<code>44.136</code>) and batched-decode <code>OmegaLoop SRP</code>
              (<code>44.225</code>, flat <code>3,520 tok/s</code> at <code>B=32</code>) shrink the gap to
              <code>+0.20 / +0.29 PPL</code> vs iso-FLOP dense (<code>43.934</code>) while still losing 3/3 FP32.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-nuanced">Conditional &middot; High-TPP only</span>
            <span class="status-note">Gap shrinks +4.93 &rarr; +0.20 PPL at 41&ndash;62 ne-TPP</span>
          </div>
        </li>

        <li class="index-row" data-status="negative">
          <div>
            <div class="row-id">FINDING 09 &middot; PHASE 3 GATES 3A&ndash;3B+ &middot; FEEDBACK, ATTNRES, U-MOLT &amp; FLM</div>
            <h3 class="row-title"><a href="#phase3">Recirculation, Latent Feedback, Block AttnRes, InfiLoop, CLR, U-MoLT &amp; FLM fail matched-FLOP controls</a></h3>
            <p class="row-summary">
              Across 100+ independently audited runs, feedback/AttnRes arms fail iso-FLOP or lose pass-2 gains under
              1&times; sequential decode; <code>InfiLoop</code> degrades <code>+3.05 PPL</code> without deep supervision;
              <code>CLR</code> (<code>43.181</code>) and <code>U-MoLT</code> (<code>43.466</code>) lose <code>+4.74&ndash;5.02</code>
              to iso-FLOP 6L (<code>38.445</code>); and <code>Final-Loop Mixtures</code> only ties sequential <code>R=3</code>
              (<code>45.513</code> vs <code>45.430</code>) while paying <code>+17.7%</code> extra FLOPs (2&times; <code>lm_head</code>).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-negative">Negative &middot; Dropped</span>
            <span class="status-note">Audited across Gates 3A, 3B, 3B+ (n=3 seeds)</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 10 &middot; PHASE 3 GATE 3C &middot; LONG-CONTEXT TOKEN MIXER</div>
            <h3 class="row-title"><a href="#phase3-mixers">2:1 Local-SWA-RoPE + Global-NoPE Gated Attention cuts &minus;1.00 PPL at 2.9&times; smaller KV and 2.65&times; faster 4K decode</a></h3>
            <p class="row-summary">
              Replacing 4 of 6 full RoPE layers with <code>W=64</code> sliding-window RoPE and dropping RoPE on the 2 global
              gated layers reaches <strong>42.567 &plusmn; 0.137 PPL</strong> (<code>&minus;0.998</code> FP32, pooled Holm
              <code>p = 0.0169</code>; <strong>&minus;1.040 W4A8</strong>, <code>p_holm = 0.0009</code>) at <code>&minus;1.6%</code>
              fewer training MACs, <code>2.91&times;</code> smaller 4K KV, and <code>2.65&times;</code> GPU / <code>2.17&times;</code>
              CPU 4K throughput &mdash; composing cleanly with <code>R=1 direct_ag</code> to <strong>42.382 PPL</strong>.
              NLMS-stabilized <code>ParaTTT (N=2)</code> passes all 4 <code>TTT-On &minus; Off</code> guardrails
              (<code>&minus;219..&minus;245 PPL</code>) with flat <code>384 KiB</code> state, but loses short-context LM and widens W4A8 gap.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted &middot; Target A</span>
            <span class="status-note">&minus;1.00 FP32 / &minus;1.04 W4A8 &middot; 2.91&times; smaller KV</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 11 &middot; PHASE 3 GATE 3D &middot; EXTERNAL CONDITIONAL MEMORY</div>
            <h3 class="row-title"><a href="#phase3-mixers">DeepSeek Engram + HashTrace crushes iso-FLOP dense by &minus;1.49 to &minus;5.64 PPL at 0 extra active FLOPs</a></h3>
            <p class="row-summary">
              Injecting deterministic <code>2g+3g</code> tall-narrow <code>HashTrace</code> tables (<code>65k&times;32</code>)
              into L1&ndash;L2 passes <strong>11/11 LM Holm-Bonferroni tests (<code>p_holm &le; 0.015</code>)</strong>:
              <code>engram_narrow</code> hits <strong>41.739 PPL</strong> (<code>&minus;1.486</code> vs iso-FLOP, beating iso-byte
              <code>wide 16k&times;128</code> by <code>&minus;0.545</code>), <code>engram_large</code> hits <strong>40.939</strong>
              (89% of 6L&rarr;12L gap), composes additively with <code>direct_ag</code> (<strong>41.518</strong>), crushes
              High-TPP 4L iso-FLOP by <strong>&minus;5.64 FP32 / &minus;7.52 W4A8</strong>, and jumps 32k static facts from
              <code>9.36% &rarr; 99.97%</code> with ~0% unified-RAM latency delta.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted &middot; Target A</span>
            <span class="status-note">&minus;1.49 to &minus;5.64 PPL &middot; 11/11 Holm sig &middot; 99.97% 32k facts</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 12 &middot; PHASE 3 GATE 3H &middot; LIVE EXTERNAL FAST-WEIGHT MEMORY (FWEM)</div>
            <h3 class="row-title"><a href="#phase3-fwem">Forget-Sparse FWEM (0.38 MiB INT8) + 5 KiB Verbatim solves 2&times; OOD interference &amp; verbatim codes</a></h3>
            <p class="row-summary">
              MIT's zero-test-time-gradient external MLP store hits <code>99.25%</code> ID4 Gist (<code>0.00%</code> Mem-Off,
              <code>0.59%</code> key-deranged) but collapses to <code>72.10%</code> on 2&times; OOD8 chunks and
              <code>0.00%</code> on 6-token verbatim codes. Our <strong>top-24/768 Forget-Sparse upgrade</strong> lifts OOD8
              Gist to <strong>98.86% (+26.76 pp, <code>p_holm = 0.0499</code>)</strong> and OOD8 Overwrites to
              <strong>98.96% (+24.09 pp)</strong> with lossless per-chunk INT8 store compression (<code>1.50 &rarr; 0.378 MiB</code>),
              and a <code>5 KiB</code> eviction hash lifts 6-token Verbatim EM from <strong>0.00% &rarr; 100.00%</strong>.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted w/ caveats &middot; Target A</span>
            <span class="status-note">98.86% OOD8 Gist &middot; 100% VerbEM &middot; 0.38 MiB INT8</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 13 &middot; PHASE 3 GATE 3G &middot; COMPRESSION FRONTIER (ROW-SCALE KL + GSQ + MCKP)</div>
            <h3 class="row-title"><a href="#phase3-compression">Zero-byte multiplicative Row-Scale Forward-KL boosts both plain INT4 (&minus;0.59 PPL) and E8 (&minus;0.44 further), while Exact MCKP crushes uniform W3A8 on bemtevi ASR</a></h3>
            <p class="row-summary">
              Pre-registered <code>3G.1</code> caught raw additive-LR overshoot and recycled-65k e2e <code>GSQ</code> overfitting.
              Switching to scale-invariant <strong>multiplicative Row-Scale Forward-KL</strong> on streaming <code>409k</code> tokens
              (<code>0</code> extra bytes) drops plain W4A8 from <code>44.014 &rarr; 43.425</code> (<code>p = 0.0069</code>, top-1
              <code>90.05%</code>) and orthogonally pushes <strong><code>E8 + Rel-FKL</code> to 42.982 (4b) / 44.544 (3b) / 52.326 (2b)</strong>
              (strictly beating 2-stage scalar <code>GSQ</code> <code>45.112 / 55.801</code>, <code>p &le; 0.0014</code>). On read-only
              <code>bemtevi v1.0</code> (2,418 clips), post-QAT 4-bit scale tuning is null (<code>4/4 ns</code>), while
              <strong>Exact DP MCKP 32.0 MiB</strong> beats larger uniform W3A8 by <code>&minus;2.33 pp (p = 0.0000)</code> (use
              <code>&#123;2,4,8&#125;</code>-bit for native ORT 1.32).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted &middot; Target A &amp; B</span>
            <span class="status-note">42.98 E8-4b &middot; 43.43 INT4 &middot; &minus;2.33 pp ASR MCKP</span>
          </div>
        </li>

        <li class="index-row" data-status="negative">
          <div>
            <div class="row-id">FINDING 14 &middot; PHASE 3 GATE 3E &middot; LATENT REASONING (STEPJEPA, REJEPA &amp; STRAT)</div>
            <h3 class="row-title"><a href="#phase3-compression">Clean-room STRAT loses 3/3 LM seeds (+0.64 PPL), ReJEPA log-cosh is null vs MSE, and StepJEPA fails ID under Stage-2 confounds</a></h3>
            <p class="row-summary">
              Across 55 audited M4 Pro runs (0/20 pooled Holm sig; zero GPL code; <code>0.00e+00</code> Data&rarr;Type leak),
              iso-param alternating <code>STRAT</code> loses 3/3 WikiText seeds (<code>44.202</code> vs <code>43.558</code>,
              <code>+0.644, p = 0.0090</code>; W4A8 <code>+0.784</code>; MPS decode <code>1.15&times;</code> slower) and pure
              <code>STRAT</code> collapses ProntoQA (<code>49.8%</code>). <code>ReJEPA log-cosh</code> ties/trails MSE
              (<code>p = 0.18&ndash;0.83</code>), and <code>StepJEPA</code> fails ID (<code>50.0%</code> ProntoQA) due to Stage-2
              readout/halt confounds &mdash; though <code>SIGReg</code>/<code>+SADL</code> confirm genuine latent register retention
              (<code>erank 3.6 &rarr; 11.3 / 24.4</code>, up to <code>80%</code> OOD probe on uncollapsed seeds).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-negative">Negative &middot; 0 Promoted</span>
            <span class="status-note">STRAT/ReJEPA/StepJEPA dropped; SIGReg+SADL research</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 15 &middot; PHASE 3 FINALE (GATE 3F) &middot; GRAND COMPOSITION CHAMPION</div>
            <h3 class="row-title"><a href="#phase3-finale">Sub-FLOP Triple-Stack Champion (SWA+NoPE + Engram + Folded AG) wins 18/21 pooled-Holm, hits 40.90 val / 39.59 test, and cures Engram OOD</a></h3>
            <p class="row-summary">
              Composing our 3 promoted winners at <strong>0.9988&times; base active FLOPs</strong> (<code>15.34 MiB</code> W4+R4,
              <code>2.91&times;</code> smaller 4K KV) cuts <strong>&minus;2.328 val PPL</strong> (<code>40.899</code> vs conservative
              iso-FLOP <code>43.227, ph = 0.00048</code>), <strong>&minus;2.461 disjoint <code>test.bin</code></strong>
              (<code>39.586</code>), <strong>&minus;2.638 W4-all</strong> (<code>42.244</code>), reverses standalone Engram's
              unseen-2g OOD penalty into net gains (<code>&minus;0.013/&minus;0.020</code>), hits <strong>100.0% ID/2&times; &amp;
              99.80% 4&times; OOD</strong> zero-shortcut MQAR (<code>0.00%</code> key-deranged), crushes High-TPP 4L by
              <strong>&minus;5.29 FP32 / &minus;7.43 W4-all</strong>, and runs <code>1.60&times;</code> MPS / <code>1.49&times;</code>
              CPU faster @4K <code>B=32</code> (<code>3f_champion_large</code> matches <code>22M 12L</code> dense W4 at
              <code>0.57&times;</code> FLOPs &amp; <code>5.81&times;</code> smaller KV!).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Champion &middot; 18/21 Holm</span>
            <span class="status-note">40.90 val &middot; 39.59 test &middot; 99.8% 4&times; MQAR</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 16 &middot; PHASE 5 (5A, 5M, 5N, 5P, 5Q, 5S) &middot; CORE v2 SCALING &amp; GENERALIZATION</div>
            <h3 class="row-title"><a href="#phase5">Core v2 (<code>champ_g6</code>) scales 12.8M &rarr; 94.2M at 1.64&ndash;2.36&times; dense efficiency across WikiText, FineWeb-Edu, Python code &amp; 8K context</a></h3>
            <p class="row-summary">
              Adding all-layer post-SDPA gating (<code>g6</code>) super-additively upgrades <code>3f_champion</code>:
              <code>28.6M champ_g6</code> beats <code>58.3M</code> dense at <code>0.49&times;</code> active params;
              <code>94.2M</code> hits <code>34.50</code> vs <code>36.36</code> dense (projecting <code>300M/500M</code>
              &equiv; <code>464M/727M</code> dense); and sub-FLOP <code>champ_g6</code> decisively beats dense on
              modern <strong>FineWeb-Edu</strong> (<code>&minus;3.81%</code> FP32 / <code>&minus;4.64%</code> W4 /
              <code>&minus;10.40%</code> 4&times; <code>T=2048</code> / <code>&minus;0.071</code> unseen-2g OOD),
              permissive <strong>Python code</strong> (<code>&minus;4.56%</code> W4 / <code>&minus;11.8%</code> 4&times;),
              and <strong>8K extrapolation</strong> (<code>33.08</code> vs <code>60.24</code> dense).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Verified &middot; 12.8M&ndash;94.2M</span>
            <span class="status-note">0.49&times; params vs 58M dense &middot; 0 OOD regression</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 17 &middot; PHASE 5 (GATE 5T.2) &middot; ZERO-PYTORCH ONNX EDGE ENGINE</div>
            <h3 class="row-title"><a href="#phase5-onnx">58.8M zero-PyTorch ONNX W4A8 + NumPy INT4 Engram hits 498.7 tok/s @ 8K CPU (1.99&times; faster than dense, 2.95&times; smaller KV)</a></h3>
            <p class="row-summary">
              In a strict zero-PyTorch (<code>&quot;torch&quot; not in sys.modules</code>) ONNX <code>MatMulNBits</code> W4A8
              engine on M4 Pro CPU <code>B=1</code>, <code>58.8M champ_g6</code> (<code>50.76 MiB</code> disk,
              <code>8.4 &micro;s/tok</code> NumPy INT4 Engram) beats <code>58.3M</code> dense at every length from
              <code>T=512</code> (<code>934.3</code> vs <code>824.4 tok/s</code>) through <code>T=8192</code>
              (<strong>498.7 vs 250.5 tok/s, 1.991&times; speedup</strong>) with <strong>61.7 MiB lower live RSS</strong>
              (<code>208.8</code> vs <code>270.5 MiB</code>) and <code>0.0</code> causal leak.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Verified &middot; 1.99&times; @8K</span>
            <span class="status-note">498.7 tok/s CPU B=1 &middot; 2.95&times; smaller KV</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 18 &middot; PHASE 5.5 (GATES 5V &amp; 5X.1) &middot; 2.50-BPW ENGRAM &amp; K-FAC PROOF</div>
            <h3 class="row-title"><a href="#phase5-kfac">2.50-bpw STE Engram cuts RAM 1.80&times; at +0.003 PPL, and clean-room K-FAC proves 99.3% factual decoupling from core curvature</a></h3>
            <p class="row-summary">
              Clean-room <strong>2.50-bpw Log2Bit STE Engram</strong> shrinks the 33.6M lexical table to
              <strong>10.00 MiB</strong> (<code>6.40&times;</code> smaller than FP16, <code>1.80&times;</code> smaller than INT4)
              at <code>+0.003 PPL</code> vs INT4, paired with <code>DeltaStore + tombstone_mask</code> (<code>0.00%</code> stale leak,
              <code>3.91 &micro;s</code>). Label-free <strong>K-FAC</strong> <code>50%</code> low-curvature core pruning
              collapses Dense's 4,000 closed-book facts (<code>93.4% &rarr; 29.7%</code>), while <code>champ_g6 + Engram</code>
              retains <strong>96.31% Logic+OB AND 99.30% Closed-Book</strong> (<code>98.79%</code> under <code>2.50-bpw</code>!).
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted &middot; +67.5 pp</span>
            <span class="status-note">10.0 MiB 2.50-bpw &middot; 99.3% CB at 50% prune</span>
          </div>
        </li>

        <li class="index-row" data-status="verified">
          <div>
            <div class="row-id">FINDING 19 &middot; PHASE 5 (GATES 5N, 5P, 5Q, 5R, 5S) &middot; BEM-TE-VI EDGE ASR RESCORER</div>
            <h3 class="row-title"><a href="#phase5-asr">11.35 MiB zero-PyTorch ONNX PT-BR rescorer cuts blind 2,418-clip bemtevi v2 WER from 10.63% &rarr; 9.45% at 12.65 ms CPU</a></h3>
            <p class="row-summary">
              Dropping our own leak-free <code>100M</code>-token <code>champ_g6 + Engram</code> ONNX W4A8 rescorer
              (<code>6.85 MiB</code> ONNX + <code>4.50 MiB</code> NumPy INT4 Engram, zero PyTorch, zero 4-gram LM) onto
              <code>bemtevi v2</code> cuts blind 4-split mean WER by <strong>&minus;1.18 pp</strong> (<code>p &lt; 2e-4</code>;
              FLEURS Clean <code>8.25%</code> / <code>6.24%</code> Spoken KP, CV17 Clean <code>8.54%</code>). Discriminative
              MWER + Hybrid MBR hits <code>9.36%</code> (<code>p = 0.24</code> ns), establishing <code>~9.36&ndash;9.45%</code>
              as the text-only ceiling of <code>v2</code>'s beams.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-verified">Promoted &middot; 9.45% WER</span>
            <span class="status-note">11.35 MiB ONNX &middot; 12.65 ms CPU &middot; 0 PyTorch</span>
          </div>
        </li>

        <li class="index-row" data-status="negative">
          <div>
            <div class="row-id">FINDING 20 &middot; PHASE 5.5 (GATES 5U, 5V, 5X.2) &middot; WAVE 3 HONEST DROPS &amp; CONDITIONALS</div>
            <h3 class="row-title"><a href="#phase5-verdicts">Dense <code>champ_g6 + NTP</code> defeats LLD, LeT, Polyphase, CyFA, and HorizonKV; Dory 2.0, Apple FFN-Mem &amp; FlashREINFORCE are conditional</a></h3>
            <p class="row-summary">
              Across 3 audited Wave 3 gates: <code>LLD</code> (waterfilling <code>2.5&times;</code> real, WT-103 <code>406 PPL</code>),
              <code>LeT</code> (maze diversity <code>89.5%</code> real, WT-103 <code>91.6 PPL</code>), <code>Polyphase</code>
              (<code>0.025 PPL</code> at <code>3.13&times;</code> FLOPs, gate <code>0.0%</code>), <code>CyFA</code>
              (<code>+3.07 PPL</code>, <code>2.89&times;</code> slower), and <code>HorizonKV</code> (<code>4&times;</code> MQAR
              <code>99.9% &rarr; 49.6%</code>) are cleanly <strong>DROPPED</strong>. <code>Dory 2.0</code> (cures <code>k=1</code>
              collapse <code>60&times;</code>), Apple <code>Hierarchical FFN-Memories</code> (needs <code>&ge;10B</code> tok), and
              <code>FlashREINFORCE</code> (<code>&minus;245 MiB</code> zero-ref memory, <code>88&times;</code> less forgetting than
              off-dist SFT) are cleanly scoped as <strong>CONDITIONAL</strong>.
            </p>
          </div>
          <div class="row-status">
            <span class="status-badge status-negative">5 Dropped &middot; 3 Cond.</span>
            <span class="status-note">champ_g6 + NTP undefeated across all Wave 3 gates</span>
          </div>
        </li>
      </ol>
      <p id="noResults" style="display:none; color:var(--muted); margin-top:16px;">No findings match that filter. Press <code>Esc</code> or click <em>All</em> to reset.</p>
    </section>

    <div class="reading-grid">
      <aside class="toc" aria-label="On this page">
        <p class="toc-label">Contents</p>
        <ul>
          <li><a href="#audit" class="active">0. Peer-review audit</a></li>
          <li><a href="#suite2">1. Micro-LM controls</a></li>
          <li><a href="#dc">2. Rudin-Shapiro D&middot;H</a></li>
          <li><a href="#suite1">3. Fixed-rate lattices</a></li>
          <li><a href="#suite3">4. Whistle PT-BR ASR</a></li>
          <li><a href="#phase3">5. Phase 3: Depth &amp; Looping</a></li>
          <li><a href="#phase3-mixers">6. Phase 3: Mixers &amp; Engram</a></li>
          <li><a href="#phase3-fwem">7. Phase 3: Live Memory (3H)</a></li>
          <li><a href="#phase3-compression">8. Phase 3: Compression &amp; Reasoning (3G, 3E)</a></li>
          <li><a href="#phase3-finale">9. Phase 3 Finale: Champion (3F)</a></li>
          <li><a href="#phase5">10. Phase 5 &amp; Wave 3: 20W Brain (5A&ndash;5X)</a></li>
          <li><a href="#prior-art">11. Prior art &amp; code</a></li>
        </ul>
      </aside>

      <article class="prose">
        <section id="audit">
          <h2>0. Peer-review audit &amp; what changed</h2>
          <p class="lead-serif">
            Before publishing this v2 study, we ran an independent skeptical read-only CPU audit over every decoder,
            theta-series bound, training script, checkpoint, and claim. That audit confirmed our lattice decoders
            (<code>0.0</code> max excess distance vs. brute force), <code>D4</code>/<code>E8</code> shell counts, and
            zero Whistle train/test leakage, while catching three genuine bugs in v1 &mdash; all now fixed and rerun:
          </p>
          <div class="note">
            <strong>Three bugs fixed from v1:</strong>
            <ol style="margin:8px 0 0; padding-left:20px;">
              <li><strong>Retracted 4-lane Cayley gain:</strong> v1 initialized identical lanes with zero skew/gates, keeping skew gradients identically <code>0.0</code> (bit-for-bit equivalent to a 1-lane <code>0.5&times;</code> branch scale). Breaking symmetry properly reveals that 4-lane Sinkhorn and Cayley both hurt at 12.6M scale.</li>
              <li><strong>Fixed A2 bit-budget overflow:</strong> v1 split a boundary shell and emitted 19 codepoints (<code>2.124 bpw</code>) at 2-bit. Exact <code>16/64/256</code> nearest-codeword lookup eliminates overflow and restores the theoretical ordering (<code>E8</code> leads SNR at every rate and NLL at 2/3-bit).</li>
              <li><strong>Corrected plain-H mechanism &amp; tested single-stage <code>D&middot;H</code>:</strong> The plain-<code>H</code> spike on <code>HadamardMLP</code> came from DC clipping in tied <code>tok_emb</code> (87.3%) and attention, not quantized Kronecker weights. We now directly evaluate single-stage <code>RS1 = D&middot;H</code> (matching the code snippet below) alongside random-sign and 2-stage controls.</li>
            </ol>
          </div>
          <p>
            A second independent verification pass over commit <code>da98d0a</code> confirmed all six fixes on CPU,
            re-evaluated saved checkpoints to exact JSON parity, and caught remaining wording nuances (4-bit Whistle NLL
            ordering, AdamW control <code>betas</code>/LR caveats, and single-seed <code>nGPT</code>), all incorporated below.
          </p>
        </section>

        <section id="suite2">
          <h2>1. Suite 2 v2: Tuned AdamW, Hybrid Muon, nGPT &amp; 4-lane mixers</h2>
          <p>
            All 43 runs train on WikiText-103 (8k BPE, <code>12.29M</code> tokens / 1,500 steps, pure FP32 on GTX 1650)
            and evaluate on the <strong>full 282,624-token <code>val.bin</code> split</strong>. Tuning AdamW with standard
            GPT-2 <code>1/&radic;(2L)</code> branch scaling and QK-RMSNorm recovers nearly 20 PPL
            (<code>74.98 &rarr; 55.64 &plusmn; 3.21</code>). Even against that strongest swept AdamW baseline,
            <strong>Hybrid Muon + QK-Norm</strong> reaches <strong>43.52 &plusmn; 0.24 PPL</strong> (&minus;21.8%, 13&times;
            tighter seed std; note <code>lr = 1.5e-3</code> + QK-Norm + <code>1/&radic;(2L)</code> was not separately swept).
          </p>
          <p>
            Core <strong>nGPT</strong> components (<code>&radic;d_k</code> cosine attention scale, per-step unit-sphere
            weight projection, <code>wd = 0</code>) reach <strong>52.44 PPL</strong> under AdamW (single seed, within 1 std
            of tuned AdamW whose best seed hit <code>53.35</code>) and <code>45.84</code> under Muon. Conversely,
            non-degenerate 4-lane Sinkhorn and Cayley <code>SO(4)</code> mixers consistently underperform their matched
            1-lane controls at ~35% lower throughput.
          </p>

          <figure class="chart-fig">
            <figcaption><strong>Figure 1.</strong> 12.59M dense SwiGLU validation perplexity on the full 282k validation split (lower is better; error bars show 3-seed std where <em>n</em> = 3).</figcaption>
            <div id="chart-suite2" style="height:390px;"></div>
          </figure>
        </section>

        <section id="dc">
          <h2>2. Single-stage Rudin-Shapiro <code>D&middot;H</code> &amp; DC-clipping ablation</h2>
          <p>
            In our 5.57M <code>WhistleHadamardMLP</code> models, the small <code>16&times;16</code> and
            <code>24&times;24</code> Kronecker factors stay unquantized; only tied <code>tok_emb</code> (3.15M params) and
            <code>q/k/v/o_proj</code> (2.36M) are quantized. Because identity-initialized Kronecker layers + SiLU inject a
            positive-mean DC direction into the residual stream, tied <code>tok_emb</code> develops per-row DC components.
            Plain Sylvester <code>H_128</code> maps the all-ones vector <strong>1</strong> onto a single entry (<code>1.0</code>),
            which clips at 16-level Lloyd-Max's <code>0.2415</code> ceiling and spikes zero-shot CQ4 perplexity by
            <strong>+18.56 PPL</strong> (<code>55.92 &rarr; 74.48</code> across 3 seeds).
          </p>
          <p>
            Per-tensor ablation confirms <strong>87.3%</strong> of the collapse comes from <code>tok_emb</code> alone
            (<code>72.12 PPL</code>). Pre-multiplying by a deterministic Rudin-Shapiro sign diagonal (the randomized-Hadamard
            family of QuIP#/QuaRot, 1 WHT, 0 extra multiplies) eliminates <strong>90.0%</strong> of the spike
            (<code>74.48 &rarr; 57.79</code>) while provably bounding the DC Walsh coefficient at <code>0.125 &lt; 0.2415</code>
            (random &plusmn;1 sign draws exceed <code>0.2415</code> <strong>58%</strong> of the time):
          </p>
          <pre># H_128 normalized by 1/sqrt(128); row-vector convention (sign flip BEFORE WHT):
rs_signs = torch.tensor([1.0 if ((k &amp; (k &gt;&gt; 1)).bit_count() % 2 == 0) else -1.0 for k in range(128)])
R1 = rs_signs[:, None] * H_128        # w_rot = w_group @ R1 == WHT(w_group * rs_signs)
# Guaranteed max_j |(1^T D_RS H_128)_j| = 0.125 &lt; 0.2415 Lloyd-Max ceiling</pre>

          <figure class="chart-fig">
            <figcaption><strong>Figure 2.</strong> Per-tensor zero-shot CQ4 perplexity on 3-seed 5.57M <code>HadamardMLP</code> + Muon (FP32 = <code>55.92 &plusmn; 0.75</code>). Single-stage <code>RS1</code> matches random signs and 2-stage <code>R2</code> with one Hadamard transform; <code>E8-4b</code> finishes lowest at <code>57.43</code>.</figcaption>
            <div id="chart-dc" style="height:340px;"></div>
          </figure>
        </section>

        <section id="suite1">
          <h2>3. Suite 1: Strictly fixed-rate lattice quantization</h2>
          <p>
            With exact <code>16 / 64 / 256</code> nearest-codeword lookup for <code>A2</code> (zero shell overflow) and
            complete-shell theta-series bounds for <code>D4</code> and <code>E8</code>, evaluated across all <strong>54.9M</strong>
            Whistle PT-BR weights and the full <strong>385-clip FLEURS-val</strong> split (<code>val.jsonl</code>, weight-only
            FP32 activations), <strong><code>E8</code> achieves the highest weight SNR at every bit-width (2/3/4-bit) and the
            lowest Whistle NLL at 2- and 3-bit</strong>: at 2-bit (<code>2.125 bpw</code>), <code>E8</code> reaches
            <code>10.17 dB / 0.968 NLL</code> vs. 1D Lloyd-Max <code>9.33 dB / 1.166</code> and exact <code>A2</code>
            <code>9.36 dB / 1.429</code>; at 3-bit (<code>3.125 bpw</code>), <code>15.71 dB / 0.441</code> vs. 1D Lloyd-Max
            <code>14.63 dB / 0.461</code>.
          </p>
          <p>
            <em>Caveats:</em> At 4-bit zero-shot Whistle NLL, <code>D4</code> (<code>0.39455</code>) and asymmetric
            Uniform-INT4 (<code>0.39699</code>) slightly edge <code>E8</code> (<code>0.39718</code>), while <code>E8</code>
            leads 4-bit weight SNR (<code>21.18 dB</code>) and beats 1D Lloyd-Max on 100% of evaluated Micro-LMs. On weights
            already trained with plain-<code>H</code> CQ4 QAT, matched plain-<code>H</code> CQ4 (<code>0.37335</code>) still
            beats zero-shot <code>E8</code>. Finally, Conway-Sloane nearest-point decoding is <code>O(1)</code>, but fixed-rate
            integer indexing inside a <code>4.16 &times; 10^9</code>-point 4-bit <code>E8</code> ball is not implemented here;
            2-bit LUT schemes (QuIP# E8P) are far simpler in hardware.
          </p>

          <figure class="chart-fig">
            <figcaption><strong>Figure 3.</strong> Aggregate reconstruction SNR (dB) across all 54.9M quantized Whistle PT-BR weights under single-stage <code>RS1 = D&middot;H</code> rotation.</figcaption>
            <div id="chart-suite1" style="height:345px;"></div>
          </figure>
        </section>

        <section id="suite3">
          <h2>4. Suite 3: Whistle PT-BR on-device ASR transfer</h2>
          <p>
            Starting from our published 28.10 MiB <code>v5_soup</code> checkpoint (<code>val_loss = 0.3669</code>), we first
            ran two 2,800-step CQ W4A8 QAT continuations with matched data, schedule, selection, and <code>0.998/5</code>
            CPU EMA (both retaining <code>~32.6%</code> <code>v5_soup</code> weight; note the AdamW control used a single
            untuned <code>lr = 3.5e-5</code> and <code>betas = (0.9, 0.98)</code> vs. <code>(0.9, 0.95)</code> in HybridMuon's
            AdamW subgroup). Hybrid Muon cut validation loss 3.4&times; faster and significantly improved FLEURS WER while
            AdamW+EMA showed zero gain.
          </p>
          <p>
            We then continued <code>v6_muon_qat</code> for one full 622-hour epoch (<code>8,527</code> steps,
            <code>lr_muon = 9e-4</code>, <code>ema = 0.9988/5</code> &rarr; <code>~87.1%</code> new full-epoch trajectory;
            no 8.5k AdamW counterpart), dropping <code>val_loss</code> from <code>0.3534 &rarr; 0.3315</code> (after a slight
            <code>+0.0004</code> tick during LR re-warmup at step 850)
            and pushing native CPU <code>cactus.transcribe()</code> FLEURS Clean WER down to <strong>17.33%</strong>
            (<code>&minus;1.68 pp</code> vs. <code>v5_soup</code>, <code>p &lt; 0.0001</code>; FLEURS Speaker-Sim
            <strong>22.04%</strong>, <code>&minus;1.89 pp</code>, <code>p &lt; 0.0001</code>) at identical 28.10 MiB size and
            <code>0.049</code> RTF.
          </p>

          <figure class="chart-fig">
            <figcaption><strong>Figure 4.</strong> Unified native <code>cactus.transcribe()</code> CPU WER (%) across all 2,418 full-test clips (FLEURS Clean/Speaker-Sim + Common Voice 17 Clean/Speaker-Sim; lower is better).</figcaption>
            <div id="chart-suite3" style="height:360px;"></div>
          </figure>

          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Comparison (10k cluster bootstrap)</th>
                  <th>Dataset</th>
                  <th class="num">Baseline &rarr; Model</th>
                  <th class="num">&Delta; WER</th>
                  <th class="num">95% CI (pp)</th>
                  <th class="num">p-value</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><code>v6_adamw_ctrl</code> vs. <code>v5_soup</code></td>
                  <td>FLEURS Clean (346 clusters)</td>
                  <td class="num">19.01% &rarr; 19.03%</td>
                  <td class="num">+0.01 pp</td>
                  <td class="num">[&minus;0.20, +0.23]</td>
                  <td class="num">0.9140</td>
                </tr>
                <tr class="hi">
                  <td><code>v6_muon_qat</code> vs. <code>v6_adamw_ctrl</code></td>
                  <td>FLEURS Clean (346 clusters)</td>
                  <td class="num">19.03% &rarr; 18.54%</td>
                  <td class="num">&minus;0.49 pp</td>
                  <td class="num">[&minus;0.80, &minus;0.17]</td>
                  <td class="num">0.0018 *</td>
                </tr>
                <tr class="hi">
                  <td><code>v6_muon_qat</code> vs. <code>v6_adamw_ctrl</code></td>
                  <td>FLEURS Speaker-Sim (346)</td>
                  <td class="num">24.00% &rarr; 23.39%</td>
                  <td class="num">&minus;0.61 pp</td>
                  <td class="num">[&minus;0.98, &minus;0.25]</td>
                  <td class="num">0.0020 *</td>
                </tr>
                <tr class="hi">
                  <td><code>v7_muon_full</code> vs. <code>v6_muon_qat</code></td>
                  <td>FLEURS Clean (346 clusters)</td>
                  <td class="num">18.54% &rarr; 17.33%</td>
                  <td class="num">&minus;1.21 pp</td>
                  <td class="num">[&minus;1.54, &minus;0.88]</td>
                  <td class="num">&lt;0.0001 *</td>
                </tr>
                <tr class="hi">
                  <td><code>v7_muon_full</code> vs. <code>v5_soup</code></td>
                  <td>FLEURS Clean / Speaker-Sim</td>
                  <td class="num">19.01% &rarr; 17.33%</td>
                  <td class="num">&minus;1.68 / &minus;1.89 pp</td>
                  <td class="num">[&minus;2.12, &minus;1.25]</td>
                  <td class="num">&lt;0.0001 *</td>
                </tr>
                <tr>
                  <td><code>v7_muon_full</code> vs. <code>v5_soup</code></td>
                  <td>CV17 Clean (300 clips)</td>
                  <td class="num">22.49% &rarr; 22.02%</td>
                  <td class="num">&minus;0.47 pp</td>
                  <td class="num">[&minus;1.92, +1.05]</td>
                  <td class="num">0.5582</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section id="phase3">
          <h2>5. Phase 3 (Part I: Gates 3A, 3B &amp; 3B+): Feedback, depth residuals &amp; looped transformers</h2>
          <p class="lead-serif">
            Building on our locked <code>12.59M</code> Hybrid Muon + QK-Norm baseline (<code>43.565 &plusmn; 0.092 PPL</code>,
            <code>1.34636 BPB</code> on the exact <code>282,624</code>-token / <code>1,143,021</code>-byte <code>val.bin</code>),
            we ran three clean-refresh gates (<code>3A</code>, <code>3B</code>, <code>3B+</code>; <strong>100+ FP32 runs</strong> on
            GTX 1650, every gate subjected to an independent read-only CPU audit with all bug/control claims verified empirically on
            GPU) to separate genuine small-model breakthroughs from compute- or evaluation-confounded illusions.
          </p>
          <p>
            <strong>Key promotion &mdash; <code>R=1</code> Folded Per-Layer Affine+Gate:</strong> First spotted via a Gate 3B
            audit control and confirmed across 3 seeds in Gate 3B+, minimal zero-init per-layer <code>(shift, scale, gate)</code>
            (<code>3bp_dense_6L_direct_ag</code>, <code>+13.8k</code> params, no MLP) improves dense LMs to
            <strong>43.355 &plusmn; 0.069 PPL</strong> (<code>&minus;0.210</code>, <code>p = 0.0053</code>, Family-A Holm
            <code>0.0475</code>), while <code>3bp_dense_6L_adaln</code> reaches <strong>43.256 &plusmn; 0.186</strong> and retains
            its full <code>&minus;0.87%</code> gain at 2,642 steps (<code>36.530</code> vs <code>36.852</code> on <code>s42</code>).
            Algebraic weight folding absorbs scales into <code>RMSNorm</code>, gates into output projections, and shifts into
            <code>+16,128</code> unquantized FP biases (<code>31.5 KB</code> FP16), achieving exact <strong>1.00&times; decode
            latency</strong> (<code>8.01 ms</code> GPU / <code>6.70 ms</code> CPU) and <code>44.862</code> 3-seed W4A8 PPL.
          </p>
          <p>
            <strong>Where looped depth actually lives (Low-TPP vs. High-TPP):</strong> At ~1 TPP (<code>12.29M</code> tokens),
            <code>LOOM 6L&times;2+AdaLN</code> (<code>42.020</code>, <code>&minus;1.55</code> iso-token, <code>p_holm = 0.0236</code>),
            <code>OmegaLoop CLR</code> (<code>43.181</code>), unshifted-<code>k=1</code> <code>OmegaLoop SRP</code> (<code>43.830</code>),
            and <code>U-MoLT / MoLT-KV</code> (<code>43.466</code>) are all decisively beaten by simply training plain 6L dense for the
            exact same training FLOPs (<code>38.445</code> at 2,261 st / <code>36.852</code> at 2,642 st). Pushing to a
            <strong>High-TPP stress test</strong> (<code>d=160, 4L</code>, <code>41&ndash;62</code> non-emb TPP) narrows the FP32
            deficit from <code>+4.93</code> down to <code>+0.202</code> (<code>LOOM 4L&times;2+AdaLN</code> <code>44.136</code> vs
            iso-FLOP dense <code>43.934</code>) and <code>+0.291</code> (<code>SRP 1+2&times;3+1</code> <code>44.225</code>, flat
            batched GPU throughput <code>3,520 tok/s</code> even at <code>B=32</code>) &mdash; proving looping is strictly a
            data-saturated / disk-byte-capped regime rather than a training-compute win.
          </p>

          <figure class="chart-fig">
            <figcaption><strong>Figure 5.</strong> Phase 3 (Gates 3A&ndash;3B+) main-scale 12.6M Micro-LM Val PPL (3-seed mean &plusmn; std, FP32 &amp; zero-shot W4A8). Iso-train-FLOP 6L dense (2,261 st) crushes every looped/feedback arm at ~1 TPP, while zero-MAC <code>R=1</code> folded affine+gate consistently improves dense 6L.</figcaption>
            <div id="chart-phase3-main" style="height:385px;"></div>
          </figure>

          <figure class="chart-fig">
            <figcaption><strong>Figure 6.</strong> Gate 3B+ High-TPP stress test (<code>d=160, 4L</code>, 41&ndash;62 non-emb TPP / 19.4 total TPP, n=3 seeds). Data saturation shrinks the looped vs. iso-train-FLOP FP32 gap from <code>+4.93</code> to <code>+0.20 / +0.29 PPL</code> (W4A8 difference is not statistically significant, <code>p_holm = 0.273</code>).</figcaption>
            <div id="chart-phase3-htpp" style="height:345px;"></div>
          </figure>

          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Mechanism (Gate)</th>
                  <th>Target A (&le;500M LLM)</th>
                  <th>Target B (Edge ASR W4A8)</th>
                  <th class="num">3-Seed FP32 PPL</th>
                  <th class="num">W4A8 PPL</th>
                  <th>Key Empirical Boundary</th>
                </tr>
              </thead>
              <tbody>
                <tr class="hi">
                  <td><code>R=1</code> Folded Affine+Gate (<code>3B+</code>)</td>
                  <td><strong>PROMOTE (default)</strong></td>
                  <td>CONDITIONAL</td>
                  <td class="num">43.355 / 43.256</td>
                  <td class="num">45.096 / 44.862</td>
                  <td><code>p=0.0053</code> (<code>direct_ag</code>); <code>1.00&times;</code> weight-fold lat (<code>+31.5 KB</code> FP biases)</td>
                </tr>
                <tr>
                  <td><code>nanochat x0_resid</code> (<code>3A</code>)</td>
                  <td>CONDITIONAL (weak)</td>
                  <td>CONDITIONAL (weak)</td>
                  <td class="num">43.438 &plusmn; 0.054</td>
                  <td class="num">45.078</td>
                  <td><code>emb_gain</code> null (<code>p=0.947</code>); Holm-null vs <code>emb_gain</code> (<code>0.378</code>)</td>
                </tr>
                <tr>
                  <td><code>LOOM + AdaLN-Zero</code> (<code>3B/3B+</code>)</td>
                  <td>CONDITIONAL (weak)</td>
                  <td>CONDITIONAL (weak)</td>
                  <td class="num">42.020 (6L&times;2)</td>
                  <td class="num">43.590</td>
                  <td>Wins iso-tok, loses iso-FLOP (<code>+4.93</code> @ 1 TPP; <code>+0.20</code> @ High-TPP, W4 NS)</td>
                </tr>
                <tr>
                  <td><code>OmegaLoop SRP k1u</code> (<code>3B+</code>)</td>
                  <td>CONDITIONAL (weak)</td>
                  <td>DROP</td>
                  <td class="num">43.830 (1+4&times;2+1)</td>
                  <td class="num">45.622</td>
                  <td>Flat <code>B=1/B=32</code> GPU decode (<code>3,520 tok/s</code>), but loses 3/3 FP32 iso-FLOP &amp; 2&times; KV</td>
                </tr>
                <tr>
                  <td><code>Recirc</code> / <code>Latent FB</code> / <code>AttnRes</code> (<code>3A</code>)</td>
                  <td>DROP</td>
                  <td>DROP</td>
                  <td class="num">43.563 / 43.479</td>
                  <td class="num">45.20 / 45.00</td>
                  <td>Null or loses iso-FLOP; pass-2 gain vanishes under 1&times; sequential decode</td>
                </tr>
                <tr>
                  <td><code>InfiLoop</code> / <code>CLR</code> / <code>U-MoLT</code> / <code>FLM</code> (<code>3B/3B+</code>)</td>
                  <td>DROP</td>
                  <td>DROP</td>
                  <td class="num">50.42 / 43.18 / 43.47 / 45.51</td>
                  <td class="num">52.59 / 44.95 / 45.07 / 47.47</td>
                  <td><code>InfiLoop</code> diverges w/o deep sup; <code>CLR/U-MoLT</code> lose iso-FLOP; <code>FLM</code> ties at <code>+17.7%</code> FLOPs</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p style="font-size:14px; color:var(--muted);">
            Full audited Part I reports:
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3A_REPORT.md">GATE3A_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3B_REPORT.md">GATE3B_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3B_PLUS_REPORT.md">GATE3B_PLUS_REPORT.md</a>.
          </p>
        </section>

        <section id="phase3-mixers">
          <h2>6. Phase 3 (Part II: Gates 3C &amp; 3D): Long-context mixers &amp; DeepSeek Engram</h2>
          <p class="lead-serif">
            Gates 3C (Windows GTX 1650) and 3D (Apple M4 Pro MPS, replicating Windows <code>3a_baseline</code> within
            <code>0.016 PPL</code>!) unlocked two decisive, orthogonal <strong>Target A <code>PROMOTE</code></strong>
            breakthroughs that compose directly with Gate 3B+'s zero-MAC <code>R=1</code> folded affine+gate:
          </p>
          <p>
            <strong>Gate 3C &mdash; <code>2:1 Local-SWA-RoPE (W=64) + Global-NoPE Gated Attention</code>:</strong> Using 4 local
            sliding-window RoPE layers (<code>[0,1,3,4]</code>) and 2 global position-free gated layers (<code>[2,5]</code>)
            cuts <strong>&minus;0.998 FP32 PPL</strong> (<code>43.565 &rarr; 42.567 &plusmn; 0.137</code>, pooled Holm
            <code>p = 0.0169</code>) and <strong>&minus;1.040 W4A8 PPL</strong> (<code>45.203 &rarr; 44.163</code>,
            <code>p_holm = 0.0009</code>) while using <code>&minus;1.6%</code> fewer training MACs, <code>2.91&times;</code>
            smaller 4K KV cache, and <code>2.65&times;</code> faster GPU / <code>2.17&times;</code> faster CPU <code>B=32</code>
            decode at 4K (verified with <code>enable_gqa=True</code>). Composing with <code>R=1 direct_ag</code> pushes further
            to <strong>42.382 PPL</strong> (<code>44.014</code> W4A8). Meanwhile, NLMS-stabilized <code>ParaTTT (N=2)</code> passes
            all 4 mandatory <code>TTT-On &minus; TTT-Off</code> guardrails (<code>&minus;219..&minus;245 PPL</code>, pooled Holm
            <code>&le; 0.0125</code>) and maintains flat <code>384 KiB</code> state, but trails short-context LM and widens the
            W4A8 PTQ gap by <code>+0.87&ndash;0.88 PPL</code> (<code>CONDITIONAL &ge;12K</code>).
          </p>
          <p>
            <strong>Gate 3D &mdash; <code>DeepSeek Engram</code> + <code>HashTrace</code> Tall-Narrow External Memory:</strong>
            Injecting deterministic causal <code>2g+3g</code> hash tables into Layers 1&ndash;2 passed <strong>11/11 pre-registered
            LM Holm tests (<code>p_holm_lm &le; 0.015</code>)</strong>. Tall-narrow <code>65,536&times;32</code>
            (<code>3d_engram_narrow</code>, <code>15.29 MiB</code> W4+RAM4) reaches <strong>41.739 &plusmn; 0.065 PPL</strong>
            (<code>&minus;1.486</code> vs iso-FLOP dense <code>43.225</code>; <code>W4+RAM8 = 43.061</code>; <code>W4-all = 43.074</code>;
            <code>Engram-On &minus; Off = &minus;13.43</code>), beating exact iso-table-byte <code>wide</code> (<code>16,384&times;128</code>,
            <code>42.284</code>) by <code>&minus;0.545 PPL</code> (<code>p_holm = 0.0146</code>) with 4&times; fewer active projection
            params. Scaling host-RAM rows 4&times; (<code>262k&times;32</code>, <code>0</code> extra active FLOPs) reaches
            <strong>40.939 PPL</strong> (<code>42.141</code> W4+RAM8, 89% of the 6L&rarr;12L gap); composing with <code>direct_ag</code>
            hits <strong>41.518 PPL</strong>; and at <strong>High-TPP (<code>d=160, 4L</code>, 48M tok)</strong>, <code>Engram</code>
            crushes iso-FLOP dense by <strong>&minus;5.639 FP32 / &minus;7.523 W4+RAM8</strong> (<code>39.736</code> vs
            <code>45.375</code>, <code>p_holm = 0.00051</code>) while jumping 32k static fact memorization from
            <strong>9.36% &rarr; 99.97%</strong> with ~0% unified-memory CPU host-RAM latency overhead (caveat: unseen-2g OOD
            regresses <code>+0.022..+0.101</code> nats and eager gather needs a fused kernel).
          </p>

          <figure class="chart-fig">
            <figcaption><strong>Figure 7.</strong> Gate 3C long-context token-mixer bake-off (12.6M Micro-LM, n=3 seeds, FP32 &amp; W4A8). <code>2:1 Local-SWA-RoPE + Global-NoPE</code> wins on accuracy, W4A8 PTQ, KV size, and 4K speed simultaneously, composing cleanly with <code>R=1 direct_ag</code>.</figcaption>
            <div id="chart-phase3-3c" style="height:365px;"></div>
          </figure>

          <figure class="chart-fig">
            <figcaption><strong>Figure 8.</strong> Gate 3D <code>DeepSeek Engram</code> + <code>HashTrace</code> scaling at 6L (left) and High-TPP 4L (right, n=3 seeds on M4 Pro MPS). Unlike looped depth, external conditional memory beats exact iso-train-FLOP dense decisively at both scales with zero extra active FLOPs.</figcaption>
            <div id="chart-phase3-3d" style="height:375px;"></div>
          </figure>

          <p style="font-size:14px; color:var(--muted);">
            Full audited Part II reports:
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3C_REPORT.md">GATE3C_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3D_REPORT.md">GATE3D_REPORT.md</a>.
          </p>
        </section>

        <section id="phase3-fwem">
          <h2>7. Phase 3 (Gate 3H): Live external fast-weight memory (FWEM-Mini &amp; MaxRL)</h2>
          <p class="lead-serif">
            To de-risk continual online memory for our &le;500M &ldquo;20W Brain&rdquo; track without mutating slow weights
            (<code>arXiv:2612.20740</code>), Gate 3H piloted MIT&rsquo;s <code>FWEM</code> (<code>arXiv:2612.27029</code>,
            <code>1.500 MiB</code> FP32 blank 2-layer MLP store, zero test-time gradients) and tested three upgrades across 21
            pre-registered 3-seed runs on GTX 1650 (<strong>10/15 family-Holm, 8/15 pooled-Holm significant</strong>;
            independent audit <code>REVIEW_3H.md</code>: <code>PASS WITH CAVEATS</code>):
          </p>
          <p>
            <strong>Forget-Sparse Store + 5 KiB Verbatim Slot + Lossless INT8 Store:</strong> While vanilla additive
            <code>FWEM</code> hits <code>99.25%</code> on 4-chunk ID evicted gist (<code>0.00%</code> <code>Mem-Off</code>,
            <code>0.59%</code> key-deranged), it degrades sharply to <strong>72.10%</strong> on 2&times; OOD 8-chunk streams
            and scores <strong>0.00%</strong> on 6-token verbatim codes. Our <strong>top-24/768 Forget-Sparse upgrade</strong>
            (<code>3h_fwem_forget_sparse</code>) holds <strong>98.86% OOD8 Gist (+26.76 pp, pooled Holm <code>0.0499</code>)</strong>,
            <strong>98.96% OOD8 Overwrites (+24.09 pp, family Holm <code>0.0407</code>)</strong>, and <strong>0.00% ID4 stale
            rate</strong>. Per-chunk symmetric INT8 store quantization shrinks the store 4&times; (<strong><code>1.500 &rarr; 0.378 MiB</code></strong>)
            with <code>&le; 0.03 pp</code> loss (<code>W4A8 + INT8 = 99.12%&ndash;99.80%</code>), and adding a <code>5 KiB</code>
            eviction hash lifts 6-token Verbatim EM from <strong>0.00% &rarr; 100.00%</strong> while boosting Gist to
            <strong>99.84% ID4 / 99.64% OOD8</strong>. Pre-registered <code>MaxRL</code> read-gate RL was null (<code>0/4</code>)
            due to frozen <code>&lt;no_mem&gt;</code> shift, with exploratory runs showing anti-collapse vs GRPO (weak <code>CONDITIONAL</code>).
          </p>

          <figure class="chart-fig">
            <figcaption><strong>Figure 9.</strong> Gate 3H <code>FWEM-Mini</code> multi-chunk evicted memory benchmark (n=3 seeds, exact autoregressive decode). Forget-Sparse eliminates 2&times; OOD8 additive interference (<code>+26.8 pp</code>) and a <code>5 KiB</code> verbatim hash solves 6-token exact recall (<code>0% &rarr; 100%</code>) at <code>0.378 MiB</code> lossless INT8 store size.</figcaption>
            <div id="chart-phase3-3h" style="height:365px;"></div>
          </figure>

          <p style="font-size:14px; color:var(--muted);">
            Full audited Gate 3H report &amp; ledger:
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3H_REPORT.md">GATE3H_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/REVIEW_3H.md">REVIEW_3H.md</a>.
          </p>
        </section>

        <section id="phase3-compression">
          <h2>8. Phase 3 (Gates 3G &amp; 3E): Compression frontier &amp; latent reasoning</h2>
          <p class="lead-serif">
            Running in parallel across Windows GTX 1650 (Gate 3G) and MacBook Pro M4 Pro (Gate 3E), our final two
            mechanism gates completed with independent CPU-only audits (<code>REVIEW_3G.md</code> and
            <code>REVIEW_3E.md</code>, both <code>PASS WITH CAVEATS</code>), establishing the 4/3/2-bit compression
            Pareto frontier for both Small LLMs and <code>bemtevi</code> ASR while cleanly pruning <code>STRAT</code>,
            <code>ReJEPA</code>, and <code>StepJEPA</code> ahead of the Grand Composition Bake-Off (Gate 3F).
          </p>
          <p>
            <strong>Gate 3G &mdash; Zero-Byte Multiplicative Row-Scale Forward-KL, 2-Stage Blockwise <code>GSQ</code> &amp;
            Exact DP <code>MCKP</code>:</strong> Pre-registered <code>3G.1</code> (<code>2/12</code> pooled Holm sig) uncovered
            two critical failure modes: raw additive scale LR (<code>2e-3</code>) overshoots small 4-bit scales
            (<code>44.107</code> vs RTN <code>44.014</code>), and end-to-end <code>GSQ</code> overfits recycled
            <code>65k</code>-token calibration slices (<code>49.414</code> 3b vs <code>46.422</code> scale-only). Our 3-seed
            mechanistic follow-up (<code>3G.1b</code>) and post-audit apples-to-apples calibrated <code>E8</code> GPU control
            (<code>409k</code> streaming tokens, <code>0</code> extra bytes) prove that <strong>multiplicative Row-Scale
            Forward-KL is orthogonal to quantizer geometry</strong>:
          </p>
          <ul>
            <li><strong>4-bit (<code>6.227 MiB</code>, 0 extra bytes):</strong> Plain scalar INT4 drops from
              <code>44.014 &rarr; 43.425</code> (<code>&minus;0.590 PPL, p = 0.0069</code>, teacher top-1
              <code>86.81% &rarr; 90.05%</code>; Dynamic-KL ties at <code>43.424, p = 0.225</code> due to second-order
              equivalence near optimum). Applying the exact same zero-byte calibration to 8D <code>E8</code> hits
              <strong>42.982 &plusmn; 0.167 PPL</strong> (only <code>+0.577</code> above FP32 <code>42.405</code>,
              beating scalar by <code>&minus;0.443, p = 0.00034</code>!).</li>
            <li><strong>3-bit (<code>4.727 MiB</code>) &amp; 2-bit (<code>3.226 MiB</code>):</strong> 2-stage Blockwise
              Output-MSE <code>GSQ</code> + Rel Row-Scale Forward-KL hits <strong>45.112 (3b)</strong> and
              <strong>55.801 (2b)</strong> in 100% plain hardware-native scalar INT (closing <code>68%&ndash;73%</code> of
              the scalar-to-calibrated-<code>E8</code> gap), while calibrated <strong><code>E8 + Rel-FKL</code></strong>
              still wins apples-to-apples at <strong>44.544 (3b, <code>p = 0.0014</code>)</strong> and
              <strong>52.326 (2b, <code>p = 0.00058</code>)</strong>. Exact DP <code>MCKP</code> mixed precision reaches
              <code>45.273</code> at <code>4.50 MiB</code> and <code>52.197</code> at <code>3.50 MiB</code>.</li>
            <li><strong>Direct <code>bemtevi v1.0</code> ASR (read-only, 2,418-clip 10k cluster bootstrap):</strong> Post-QAT
              4-bit Row-Scale KL is a clean <strong>NULL</strong> (<code>16.38%</code> vs <code>16.28%</code> 4-bench mean,
              <code>4/4 ns</code> &mdash; Stage 2 W4A8 QAT already converges 4-bit scales). At <code>32.00 MiB</code>,
              <strong>Exact DP MCKP</strong> (<code>8b</code> JointNet, <code>4b</code> late encoder <code>L8&ndash;12</code> + LSTM)
              + Blockwise <code>GSQ</code> + Rel-DKL crushes larger uniform <code>W3A8</code> (<code>32.94 MiB</code>) by
              <strong>&minus;2.26 / &minus;2.40 pp (<code>p = 0.0000</code>)</strong> and holds <code>16.83%</code> 4-bench
              WER (<code>+0.55 pp</code> vs <code>46.11 MiB</code> W4A8), with the crucial deployment caveat that ORT
              <code>1.32.0</code> <code>MatMulNBits</code> supports only <code>&#123;2,4,8&#125;</code>-bit &mdash; so
              <code>bemtevi v2</code> should constrain MCKP to <code>&#123;2,4,8&#125;</code>-bit + sub-4-bit QAT.
              <code>CoreQ</code> (silence Gram <code>cond = 2.3e13</code>) and default <code>RCO</code> (for
              <code>N &le; 500</code>) are <strong>DROPPED</strong>.</li>
          </ul>

          <figure class="chart-fig">
            <figcaption><strong>Figure 10.</strong> Gate 3G 4-bit, 3-bit, and 2-bit <code>W*A8</code> compression frontier on 3-seed <code>3c_hybrid_swa_nope_ag</code> (FP32 = <code>42.405</code>, exact 282k val). Zero-byte multiplicative Row-Scale Forward-KL boosts plain scalar INT and 8D <code>E8</code> orthogonally; 2-stage Blockwise <code>GSQ</code> closes 68%&ndash;73% of the scalar-to-calibrated-<code>E8</code> gap at 2&ndash;3 bit.</figcaption>
            <div id="chart-phase3-3g" style="height:385px;"></div>
          </figure>

          <p>
            <strong>Gate 3E &mdash; Clean Honest Negatives for <code>STRAT</code>, <code>ReJEPA</code> &amp; <code>StepJEPA</code>:</strong>
            Across 55 audited M4 Pro runs (<code>0/20</code> pooled Holm sig; zero GPL code; <code>0.00e+00</code> FP64 KV
            &amp; trained Data&rarr;Type leak), iso-param alternating <code>STRAT</code> (<code>&minus;25%</code> KV) lost 3/3
            WikiText-103 seeds (<code>44.202</code> vs <code>43.558</code>, <code>+0.644, p = 0.0090</code>; W4A8
            <code>+0.784</code>; MPS decode <code>1.15&times;</code> slower) and pure <code>STRAT</code> collapsed ProntoQA
            (<code>49.8%</code> OOD). <code>ReJEPA log-cosh</code> tied or trailed MSE (<code>p = 0.18&ndash;0.83</code>),
            and all 4 <code>StepJEPA</code> arms failed even ID (<code>50.0%</code> ProntoQA) due to Stage-2 readout/halt
            confounds &mdash; though <code>MSE+SIGReg</code> (<code>erank 3.6 &rarr; 11.3</code>) and <code>+SADL</code>
            (<code>erank 24.4</code>, up to <code>80%</code> OOD probe on uncollapsed seeds) confirmed real latent register
            retention as a research tool. Zero Gate 3E mechanisms advance to Gate 3F.
          </p>

          <p style="font-size:14px; color:var(--muted);">
            Full audited Gate 3G &amp; 3E reports:
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3G_REPORT.md">GATE3G_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/REVIEW_3G.md">REVIEW_3G.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3E_REPORT.md">GATE3E_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/REVIEW_3E.md">REVIEW_3E.md</a>.
          </p>
        </section>

        <section id="phase3-finale">
          <h2>9. Phase 3 Finale (Gate 3F): Grand Composition Bake-Off &amp; Verified Blueprint</h2>
          <p class="lead-serif">
            To close Phase 3, Gate 3F composed our <strong>three independently promoted orthogonal winners</strong> &mdash;
            <code>2:1 Local-SWA64-RoPE + Global-NoPE Gated Attention</code> (Gate 3C), <code>DeepSeek Engram (L1&ndash;L2,
            2g+3g) + HashTrace Tall-Narrow</code> with <code>SparseAdam</code> (Gate 3D), and <code>R=1</code> algebraically
            weight-folded <code>direct_ag</code> (Gate 3B+) &mdash; across <strong>39 confirmatory 3-seed runs</strong> on M4 Pro
            MPS (independent audit <code>REVIEW_3F.md</code>: <code>PASS WITH CAVEATS</code>; <strong>18/21 hypotheses clear
            global pooled Holm at <code>p_holm_pooled &le; 0.0192</code></strong>; <code>0.00</code> causal leak;
            <code>&le; 2.77e-5</code> streaming KV/SWA/INT8/weight-fold parity).
          </p>
          <ul>
            <li><strong>Sub-FLOP Flagship Champion (<code>3f_champion</code>, <code>0.9988&times;</code> base MACs,
              <code>15.34 MiB</code> W4+R4, <code>2.91&times;</code> smaller 4K KV):</strong> Reaches
              <strong>40.899 &plusmn; 0.081 val PPL</strong> (<code>&minus;2.328</code> vs conservative <code>1,523</code>-step
              iso-FLOP dense <code>43.227</code>, <code>p_holm_pooled = 0.00048</code>; <code>&minus;2.677</code> vs
              <code>3f_base</code>), generalizes zero-shot to disjoint <code>323,584</code>-tok <strong><code>test.bin</code>
              at 39.586</strong> (<code>&minus;2.461, ph = 0.0086</code>), and reaches <strong>42.244 W4-all</strong>
              (<code>&minus;2.638, wfW4 = 42.228, E8 = 41.697</code>). Scaling host-RAM rows 4&times;
              (<code>3f_champion_large</code>, <code>0</code> extra active FLOPs) hits <strong>40.722 val / 39.364 test /
              41.990 W4+RAM8</strong> &mdash; matching our locked <code>22.03M 12L</code> dense model (<code>41.987</code> W4A8)
              at <strong>0.57&times; active FLOPs and 5.81&times; smaller 4K KV</strong>!</li>
            <li><strong>Composition Cures Standalone Engram&rsquo;s OOD Regression:</strong> Whereas standalone
              <code>3f_engram</code> still degrades real <code>t &gt; 0</code> unseen-2g (<code>+0.020</code> val /
              <code>+0.023</code> test), the full triple stack <strong>reverses unseen-2g (<code>&minus;0.013</code> val /
              <code>&minus;0.020</code> test) and rare-2g (<code>&minus;0.016</code> / <code>&minus;0.018</code>) into net
              gains</strong>. At High-TPP <code>4L</code> (48M tok), <code>3f_htpp_champion</code> crushes conservative iso-FLOP
              dense by <strong>&minus;5.292 FP32 / &minus;7.426 W4-all</strong> (<code>40.175</code> vs <code>45.467</code>,
              <code>ph &le; 0.0063</code>; keep Engram table-to-active ratio <code>&le; 3&times;</code> to prevent small-backbone
              OOD collisions).</li>
            <li><strong>Zero-Shortcut <code>Q=4/16</code> MQAR, Health, Multimodal &amp; 4K Speed:</strong>
              <code>3f_mqar_champion</code> hits <strong>100.00% ID (<code>T=256</code>), 100.00% 2&times;, and 99.80% 4&times;
              OOD (<code>T=1024</code>)</strong> with <code>0.00%</code> <code>key_deranged_old</code> and <code>99.78%</code>
              <code>deranged_new</code> (<code>Engram-Off = 99.80%</code>; caveat <code>H1</code>: Full-RoPE stayed at
              <code>6.41%</code> ID under <code>AdamW</code>). <code>weight-xray</code> confirms <code>0.00%</code> dead SwiGLU
              units; continuous <code>[4,64,384]</code> multimodal patches pass prefill with <code>0.0</code> leak &amp;
              <code>0.0</code> Engram bypass; and folded <code>3f_champion</code> runs <strong>1.60&times; MPS (<code>11,007</code>
              tok/s) and 1.49&times; CPU (<code>4,824</code> tok/s) faster @4K <code>B=32</code></strong> (eager <code>B=1</code>
              pays a <code>1.16&times;&ndash;1.65&times;</code> dispatch tax until fused). Bonus: all-6-layer gated
              <code>3f_swa_nope_g6</code> cut W4A8 by <code>&minus;0.527</code> (<code>43.702</code>; verify combined w/ Engram).</li>
          </ul>

          <figure class="chart-fig">
            <figcaption><strong>Figure 11.</strong> Gate 3F Grand Composition Factorial (6L left, High-TPP 4L right; n=3 seeds, exact 282k val &amp; 323k test). Every promoted component stacks cleanly: sub-FLOP <code>3f_champion</code> beats conservative iso-FLOP dense by <code>&minus;2.33</code> FP32 / <code>&minus;2.64</code> W4-all (and <code>&minus;5.29 / &minus;7.43</code> at High-TPP 4L).</figcaption>
            <div id="chart-phase3-3f" style="height:390px;"></div>
          </figure>

          <figure class="chart-fig">
            <figcaption><strong>Figure 12.</strong> Gate 3F fixed zero-shortcut <code>MQAR (Q=4/16)</code> associative recall across <code>T=256</code> (ID), <code>T=512</code> (2&times;), and <code>T=1024</code> (4&times; OOD) with mandatory cyclic <code>key_deranged_old</code> control (n=3 seeds). Both <code>SWA+NoPE</code> and <code>3f_champion</code> lock <code>99.5%&ndash;100.0%</code> genuine key-bound recall with exact <code>0.00%</code> key-blind leakage.</figcaption>
            <div id="chart-phase3-3f-mqar" style="height:355px;"></div>
          </figure>

          <p style="font-size:14px; color:var(--muted);">
            Full audited Phase 3 Finale reports &amp; complete 136-row ledger:
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/GATE3F_REPORT.md">GATE3F_REPORT.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/REVIEW_3F.md">REVIEW_3F.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/PHASE3_NOTES.md">PHASE3_NOTES.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase3/results.tsv">results.tsv</a>.
          </p>
        </section>

        <section id="phase5">
          <h2>10. Phase 5 &amp; Wave 3: The &ldquo;20W Brain&rdquo; Core v2 (Gates 5A&ndash;5X, $0 Cloud)</h2>
          <p class="lead-serif">
            Across <strong>11 locally executed, independently CPU-audited gates (<code>5A, 5M, 5N, 5P, 5Q, 5R, 5S, 5T,
            5U, 5V, 5X</code>)</strong> on a 4 GB GTX 1650 and an Apple M4 Pro (<code>$0.00</code> cloud spend), we scaled
            our Phase 3 champion into a complete, zero-PyTorch deployable edge LLM blueprint &mdash; <strong>Core v2
            (<code>champ_g6</code>)</strong> &mdash; proved it across modern web text, Python code, 8K context, and
            live Brazilian Portuguese ASR rescoring, and stress-tested 10 Wave 3 frontier papers head-to-head against it.
          </p>

          <div class="note">
            <strong>Locked Phase 6 &ldquo;20W Brain&rdquo; Blueprint (Everything That Survived Audit):</strong>
            <ul style="margin:8px 0 0; padding-left:20px;">
              <li><strong>Core Backbone:</strong> Dense discrete <code>NTP</code> + <strong><code>champ_g6</code></strong> (<code>2:1 Local-SWA64-RoPE + Global-NoPE</code> + all-layer post-SDPA gating <code>g6</code> + algebraically folded <code>R=1 direct_ag</code>).</li>
              <li><strong>Tier 1 Static Lexical Memory:</strong> Clean-room <strong><code>2.50-bpw</code> STE Log2Bit <code>Engram</code></strong> (<code>1.80&times;</code> smaller than INT4, <code>6.40&times;</code> smaller than FP16 at <code>+0.003 PPL</code> vs INT4) + <code>engram-lse</code> immutable base / mutable <strong><code>DeltaStore</code> + <code>tombstone_mask</code></strong> (<code>0.00%</code> stale leak, <code>3.91 &micro;s</code> CPU).</li>
              <li><strong>Tier 3 Online Episodic Memory:</strong> Zero-shortcut <strong><code>K=4</code> Span-Write <code>Forget-Sparse FWEM</code></strong> (<code>0.378 MiB</code> INT8 + <code>5 KiB</code> Verbatim, <code>0.00e+00</code> LM interference, <code>&lt; 1.2e-6</code> WY parity, up to <strong><code>67.58%</code> ID4 / <code>56.25%</code> OOD8</strong> open-domain Gist EM with QR anti-collapse init).</li>
              <li><strong>Compression &amp; Diagnostics:</strong> Gate <code>3G</code> zero-byte <code>rel_fkl</code> + <code>E8</code>/ORT <code>&#123;2,4,8&#125;</code>-bit MCKP + clean-room label-free <strong>Goodfire <code>K-FAC</code> curvature audit</strong>.</li>
            </ul>
          </div>

          <h3>10.1 Scaling Curve (12.8M &rarr; 94.2M) &amp; Modern Domain Generalization</h3>
          <p>
            Extending post-SDPA gating to all layers (<code>g6</code>) super-additively lifted <code>3f_champion</code> to
            <code>40.451</code> FP32 / <code>39.161</code> test (Gate <code>5A</code>). Scaling across four orders of width/depth
            (<code>12.8M &rarr; 28.6M &rarr; 58.8M &rarr; 94.2M</code> active params, Gates <code>5M &amp; 5P</code>),
            <strong><code>28.6M champ_g6</code> (<code>37.17</code> val) beats <code>58.3M</code> dense (<code>37.54</code>) at
            <code>0.49&times;</code> active parameters</strong>, and the 4-point power-law projects
            <strong><code>300M / 500M champ_g6</code> &equiv; <code>464M / 727M</code> Dense</strong>. Crucially, the advantage
            is not a WikiText artifact: on diverse modern web text (<strong><code>FineWeb-Edu</code></strong>, 41M tok, Gate <code>5S</code>),
            sub-FLOP <code>champ_g6</code> (<code>0.977&times;</code> MACs) beats dense by <strong><code>&minus;3.81%</code> FP32</strong>
            (<code>30.00</code> vs <code>31.19</code>), <strong><code>&minus;4.64%</code> W4-all</strong>,
            <strong><code>&minus;10.40%</code> at 4&times; <code>T=2048</code></strong> (tail <code>&minus;18.3%</code>), and
            <code>&minus;0.071 nats</code> on unseen 2-grams; on permissive <strong>Python code</strong> (Gate <code>5Q</code>) it wins
            <code>&minus;4.22%</code> FP32 / <code>&minus;4.56%</code> W4 / <code>&minus;11.8%</code> at 4&times;; and at <code>T=1024 &rarr; 8K</code>
            (Gate <code>5N</code>) it stays flat at <strong><code>33.08</code> vs <code>60.24</code> dense</strong>.
          </p>
          <figure class="chart-fig">
            <figcaption><strong>Figure 13.</strong> Four-point scaling curve (<code>12.8M &rarr; 94.2M</code> active params, WikiText-103 282k val, Gates <code>5A/5M/5P</code>). <code>champ_g6</code> delivers <code>1.64&times;&ndash;2.36&times;</code> dense-equivalent active parameter efficiency in both FP32 and zero-shot <code>W4-all</code> PTQ, with <code>2.95&times;</code> smaller 8K KV cache.</figcaption>
            <div id="chart-phase5-scaling" style="height:360px;"></div>
          </figure>

          <h3 id="phase5-onnx">10.2 Real Zero-PyTorch ONNX W4A8 CPU Edge Engine (58.8M @ 498.7 tok/s)</h3>
          <p>
            In Gate <code>5T.2</code>, we exported both <code>58.81M champ_g6</code> (<code>32.76 MiB</code> ONNX
            <code>MatMulNBits</code> W4A8 + <code>18.00 MiB</code> pure-NumPy bit-packed INT4 Engram = <code>50.76 MiB</code> disk)
            and <code>58.34M</code> dense (<code>32.41 MiB</code>) and benchmarked real autoregressive <code>B=1</code> CPU
            decoding inside a strict zero-PyTorch subprocess (<code>assert &quot;torch&quot; not in sys.modules</code>).
            <code>champ_g6</code> beats dense at every length from <code>512</code> to <code>8,192</code> tokens, reaching
            <strong><code>498.7 tok/s</code> (<code>2.00 ms/tok</code>) vs <code>250.5 tok/s</code> at 8K
            (<code>1.991&times;</code> speedup)</strong> while using <strong><code>61.7 MiB</code> lower live process RSS</strong>
            (<code>208.8</code> vs <code>270.5 MiB</code>) even with its 18 MiB Engram table resident in RAM.
          </p>
          <figure class="chart-fig">
            <figcaption><strong>Figure 14.</strong> Strict zero-PyTorch ONNX <code>MatMulNBits</code> W4A8 + NumPy INT4 Engram <code>B=1</code> CPU decode throughput (M4 Pro, <code>t=6</code>, Gate <code>5T.2</code>). <code>58.8M champ_g6</code> scales from <code>1.13&times;</code> faster at <code>T=512</code> to <strong><code>1.99&times;</code> faster at <code>T=8192</code></strong> with <code>2.95&times;</code> smaller KV state and <code>0.0</code> causal leak.</figcaption>
            <div id="chart-phase5-onnx58m" style="height:350px;"></div>
          </figure>

          <h3 id="phase5-kfac">10.3 Clean-Room Goodfire K-FAC Proof &amp; 2.50-bpw Tier-1 Engram</h3>
          <p>
            Why does <code>champ_g6 + Engram</code> punch so far above its active parameter weight? Gate <code>5X.1</code>
            implemented label-free Kronecker-Factored Approximate Curvature (<strong>K-FAC</strong>, Frobenius error
            <code>&le; 3.36e-16</code>) and pruned the bottom <code>25% / 50% / 75%</code> low-curvature eigenspace of core
            transformer weights on a controlled 4-axis curriculum (<code>Mod53</code> logic + <code>Open-Book QA</code> +
            <code>4,000</code> random <code>Closed-Book</code> facts + <code>WikiText-103</code>). On <code>Dense</code>,
            <code>50%</code> low-curvature pruning retains <code>92.8%</code> Logic+OB while collapsing Closed-Book facts
            <strong><code>93.4% &rarr; 29.7%</code> (<code>+61.0 pp</code> spectral gap)</strong>. On
            <strong><code>champ_g6 + Engram</code></strong>, the exact same <code>50%</code> core pruning retains
            <strong><code>96.3%</code> Logic+OB AND <code>99.3%</code> Closed-Book facts</strong> (<code>98.8%</code> even after
            compressing Engram to Gate <code>5V</code>'s <strong><code>2.50-bpw</code> STE Log2Bit</strong> format &mdash;
            <code>1.80&times;</code> smaller than INT4 at <code>+0.003 PPL</code>!).
          </p>
          <figure class="chart-fig">
            <figcaption><strong>Figure 15.</strong> Label-free K-FAC low-curvature core pruning sweep (<code>0% &rarr; 75%</code> pruned, 2-seed mean, Gate <code>5X.1</code>). Solid green/clay lines show 4,000-fact Closed-Book retention; dashed lines show Logic+Open-Book retention. <code>Engram</code> cleanly decouples factual storage from core transformer curvature (<code>99.3%</code> vs <code>31.8%</code> at 50% pruning).</figcaption>
            <div id="chart-phase5-kfac" style="height:365px;"></div>
          </figure>

          <h3 id="phase5-asr">10.4 Cross-Pollination to On-Device PT-BR ASR (<code>bemtevi v2</code>) &amp; Tier-1 Compression</h3>
          <p>
            Our small-LM stack immediately transferred to production Brazilian Portuguese speech recognition
            (<code>marcelolx/bemtevi v2.0.1</code>, 43.35 MiB <code>mckp75</code> acoustic encoder). Training a leak-free
            <code>100M</code>-token PT-BR <code>champ_g6 + Engram</code> rescorer and exporting it to an
            <strong><code>11.35 MiB</code> zero-PyTorch ONNX W4A8 + NumPy INT4 Engram bundle</strong> (Gates
            <code>5N/5P/5Q</code>) dropped blind 2,418-clip 4-split mean WER from <code>11.55%</code> (greedy) and
            <code>10.63%</code> (5.1 MiB 4-gram LM) down to <strong><code>9.45%</code> pure-neural</strong> at
            <strong><code>12.65 ms</code> CPU per 8-hyp batch</strong> (<code>p &lt; 2e-4</code>; FLEURS Clean
            <code>8.25%</code> / <code>6.24%</code> Spoken KP, CV17 Clean <code>8.54%</code>). Discriminative MWER + Hybrid MBR
            on 6,073 real speech clips reached <code>9.36%</code> (<code>p = 0.24</code> ns, Gate <code>5S</code>), cleanly
            diagnosing <code>~9.36&ndash;9.45%</code> as the text-only rescoring floor of <code>v2</code>'s acoustic beams.
          </p>
          <figure class="chart-fig">
            <figcaption><strong>Figure 16.</strong> Left: Tier-1 <code>131k&times;32</code> Engram compression frontier on <code>28.65M FineWeb-Edu</code> (Gate <code>5V</code>) &mdash; <code>2.50-bpw</code> STE hits <code>10.0 MiB</code> at <code>+0.003 PPL</code> vs 18 MiB INT4. Right: Blind 2,418-clip <code>bemtevi v2</code> 4-split mean WER ladder across our zero-PyTorch edge rescorers (Gates <code>5N/5P/5Q/5S</code>).</figcaption>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(290px, 1fr)); gap:14px;">
              <div id="chart-phase5-engram" style="height:310px;"></div>
              <div id="chart-phase5-asr" style="height:310px;"></div>
            </div>
          </figure>

          <h3 id="phase5-verdicts">10.5 Phase 5 &amp; Wave 3 Master Verdict Table (What Won vs. What We Honestly Dropped)</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Mechanism / Paper</th>
                  <th>Gate</th>
                  <th>Verdict</th>
                  <th>Audited Result &amp; Why</th>
                </tr>
              </thead>
              <tbody>
                <tr class="hi">
                  <td><strong>Core v2 <code>champ_g6</code> + <code>NTP</code></strong></td>
                  <td>5A&ndash;5X</td>
                  <td><strong>PROMOTE</strong></td>
                  <td>Undefeated across 11 gates (<code>12.8M&rarr;94.2M</code>, FineWeb-Edu, Python, 8K, <code>498.7 tok/s</code> ONNX CPU, <code>99.9%</code> 4&times; MQAR).</td>
                </tr>
                <tr class="hi">
                  <td><strong><code>2.50-bpw</code> STE Engram + <code>DeltaStore</code></strong></td>
                  <td>5V</td>
                  <td><strong>PROMOTE</strong></td>
                  <td><code>10.0 MiB</code> (<code>1.80&times;</code> smaller than INT4, <code>+0.003 PPL</code>); <code>0.00%</code> stale edit leak at <code>3.91 &micro;s</code> CPU.</td>
                </tr>
                <tr class="hi">
                  <td><strong>Clean-Room Goodfire <code>K-FAC</code> Audit</strong></td>
                  <td>5X.1</td>
                  <td><strong>PROMOTE</strong></td>
                  <td>Proves <code>champ_g6 + Engram</code> keeps <code>99.3%</code> Closed-Book &amp; <code>96.3%</code> Logic at 50% core pruning (vs Dense <code>31.8%</code>).</td>
                </tr>
                <tr class="hi">
                  <td><strong><code>K=4</code> Span-Write <code>Forget-Sparse FWEM</code></strong></td>
                  <td>5P/5R/5T/5V</td>
                  <td><strong>PROMOTE</strong></td>
                  <td>Zero shortcuts, <code>0.0</code> LM diff, <code>0.378 MiB</code> INT8, <code>WY &le; 1.2e-6</code>; <code>67.6%</code> ID4 / <code>56.3%</code> OOD8 Gist EM (+ QR anti-collapse fix).</td>
                </tr>
                <tr class="hi">
                  <td><strong><code>11.35 MiB</code> Zero-PyTorch PT-BR Rescorer</strong></td>
                  <td>5N/5P/5Q</td>
                  <td><strong>PROMOTE</strong></td>
                  <td>Cuts blind 2,418-clip <code>bemtevi v2</code> 4-mean WER <code>10.63% &rarr; 9.45%</code> pure-neural at <code>12.65 ms</code> CPU (<code>p &lt; 2e-4</code>).</td>
                </tr>
                <tr class="hi">
                  <td><strong><code>WiSE-FT (&lambda;=0.50)</code></strong></td>
                  <td>5A.3</td>
                  <td><strong>PROMOTE</strong></td>
                  <td>Dominates base-LM continual-adaptation Pareto frontier (<code>5.6&times;</code> less forgetting than Direct FT, 0 extra bytes).</td>
                </tr>
                <tr>
                  <td><code>NVIDIA FlashREINFORCE</code></td>
                  <td>5X.2</td>
                  <td><strong>CONDITIONAL</strong></td>
                  <td><code>&minus;245 MiB</code> zero-ref memory, <code>0.0 pp</code> W4 PTQ drop, <code>88&times;</code> less forgetting than off-dist SFT; scale LR <code>~3&times;</code> at 300M+.</td>
                </tr>
                <tr>
                  <td>Apple <code>Hierarchical FFN-Memories</code></td>
                  <td>5V.2</td>
                  <td><strong>CONDITIONAL</strong></td>
                  <td><code>0.0</code> causal prefix leak &amp; real routing (<code>+0.87</code> wrong-cluster penalty), but 327M leaf params overfit <code>&lt; 1B</code>-tok corpora.</td>
                </tr>
                <tr>
                  <td><code>NVIDIA Dory 2.0 / ELR</code> &amp; <code>Catalyzed FT</code></td>
                  <td>5U.2 / 5A.3</td>
                  <td><strong>CONDITIONAL</strong></td>
                  <td><code>Dory 2.0</code> cures <code>k=1</code> collapse <code>60&times;</code> yet trails dense <code>champ_g6</code>; <code>Catalyzed FT</code> is post-RL specific (null on base LM).</td>
                </tr>
                <tr>
                  <td><code>LLD</code>, <code>LeT</code> (text), <code>Polyphase</code>, <code>CyFA</code>, <code>HorizonKV</code></td>
                  <td>5U / 5V</td>
                  <td><strong>DROP</strong></td>
                  <td>Each tested clean-room &amp; audited: all lost to dense <code>champ_g6 + NTP</code> on PPL, MQAR, or compute/latency.</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p style="font-size:14px; color:var(--muted);">
            Complete Phase 5 &amp; Wave 3 audited reports:
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/PHASE5_NOTES.md">PHASE5_NOTES.md</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/GATE5P_REPORT.md">5P</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/GATE5Q_REPORT.md">5Q</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/GATE5T_REPORT.md">5T</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/GATE5U_REPORT.md">5U</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/GATE5V_REPORT.md">5V</a> &middot;
            <a href="https://github.com/marcelolx/math-for-llms/blob/main/phase5/GATE5X_REPORT.md">5X</a>.
          </p>
        </section>

        <section id="prior-art">
          <h2>11. Prior art &amp; reproducibility</h2>
          <ul>
            <li><strong>Muon / Moonlight / Polar Express:</strong> Jordan et al. (2024); Liu et al. (2025); Amsel et al. (2025).</li>
            <li><strong>Randomized Hadamard &amp; E8 LLM Quantization:</strong> QuIP# (Tseng et al., ICML 2024); QuaRot (Ashkboos et al., 2024); SpinQuant (Liu et al., 2024).</li>
            <li><strong>Lattice Decoders &amp; Theta Series:</strong> Conway &amp; Sloane, <em>Sphere Packings, Lattices and Groups</em>; Rault &amp; Guillemot (2001).</li>
            <li><strong>nGPT, QK-Norm &amp; Multi-Lane Residuals:</strong> Loshchilov et al. (2024); Dehghani et al. (2023); Zhu et al. (Hyper-Connections, 2024); DeepSeek mHC (2025).</li>
          </ul>
          <pre>git clone https://github.com/marcelolx/math-for-llms.git &amp;&amp; cd math-for-llms
pip install -e .
python -m math_for_llms.eval_lattice_gaussian   # 2-second Suite 1 Gaussian + DC reproduction
python -m math_for_llms.run_suite2_v2 --steps 1500</pre>
        </section>
      </article>
    </div>
  </main>

  <footer class="container site-footer">
    <span>Open-source research &middot; <a href="https://github.com/marcelolx/math-for-llms">github.com/marcelolx/math-for-llms</a></span>
    <span>Whistle PT-BR v7 weights &middot; <a href="https://huggingface.co/marcelolx/whistle-ptbr">huggingface.co/marcelolx/whistle-ptbr</a></span>
  </footer>

  <script>
    const DATA = {payload};

    // Catalogue search & filter (matches solved-conjectures keyboard UX: / focuses, Esc clears)
    const searchInput = document.getElementById('searchInput');
    const filterBtns = Array.from(document.querySelectorAll('.filter-btn'));
    const rows = Array.from(document.querySelectorAll('.index-row'));
    const noResults = document.getElementById('noResults');
    let activeFilter = 'all';

    function applyFilter() {{
      const q = searchInput.value.trim().toLowerCase();
      let shown = 0;
      for (const r of rows) {{
        const statusOk = activeFilter === 'all' || r.dataset.status === activeFilter;
        const textOk = !q || r.textContent.toLowerCase().includes(q);
        const vis = statusOk && textOk;
        r.hidden = !vis;
        if (vis) shown++;
      }}
      noResults.style.display = shown === 0 ? 'block' : 'none';
    }}

    filterBtns.forEach(btn => btn.addEventListener('click', () => {{
      activeFilter = btn.dataset.filter;
      filterBtns.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
      applyFilter();
    }}));
    searchInput.addEventListener('input', applyFilter);
    document.addEventListener('keydown', (e) => {{
      const tag = document.activeElement?.tagName;
      if (e.key === '/' && tag !== 'INPUT' && tag !== 'TEXTAREA') {{
        e.preventDefault();
        searchInput.focus();
      }} else if (e.key === 'Escape' && document.activeElement === searchInput) {{
        searchInput.value = '';
        activeFilter = 'all';
        filterBtns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === 'all')));
        applyFilter();
        searchInput.blur();
      }}
    }});

    // Sticky TOC scrollspy
    const tocLinks = Array.from(document.querySelectorAll('.toc a'));
    const sections = tocLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
    const obs = new IntersectionObserver((entries) => {{
      for (const en of entries) {{
        if (en.isIntersecting) {{
          tocLinks.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + en.target.id));
        }}
      }}
    }}, {{ rootMargin: '-20% 0px -65% 0px' }});
    sections.forEach(s => obs.observe(s));

    // Editorial warm-paper Plotly palette (zero neon!)
    const GREEN = '#285d49';
    const GREEN_LIGHT = '#528770';
    const VIOLET = '#665584';
    const SAGE = '#87988b';
    const SAGE_LIGHT = '#b4c2b7';
    const CLAY = '#a85a48';
    const OCHRE = '#a88246';

    const baseLayout = {{
      paper_bgcolor: '#fffefa',
      plot_bgcolor: '#fffefa',
      font: {{ color: '#24352f', family: 'Geist, -apple-system, sans-serif', size: 12 }},
      margin: {{ l: 52, r: 16, t: 18, b: 84 }},
      xaxis: {{ gridcolor: '#e8ece6', linecolor: '#b9c6bc', tickfont: {{ size: 11 }} }},
      yaxis: {{ gridcolor: '#e8ece6', linecolor: '#b9c6bc', zerolinecolor: '#b9c6bc' }},
    }};

    // Fig 1: Suite 2 v2
    const f = DATA.suite2;
    const keys = [
      ['10_mhc_adamw_cayley', '4-Lane Cayley<br>(AdamW, n=3)', CLAY],
      ['09_mhc_adamw_sinkhorn', '4-Lane Sinkhorn<br>(AdamW, n=3)', CLAY],
      ['01_adamw_lr1.5e3_std', 'AdamW Naive<br>(1.5e-3)', SAGE_LIGHT],
      ['04_adamw_lr3e3_half', 'AdamW 0.5x<br>(3e-3, n=3)', SAGE],
      ['06c_adamw_lr3e3_qk_scaled', 'Best AdamW<br>(QK+1/√2L, n=3)', SAGE],
      ['18_ngpt_fixed_adamw', 'Core nGPT<br>(AdamW, wd=0)', VIOLET],
      ['19_ngpt_fixed_muon', 'Core nGPT<br>(Muon, wd=0)', VIOLET],
      ['14_mhc_muon_cayley', '4-Lane Cayley<br>(Muon, n=3)', OCHRE],
      ['13_mhc_muon_sinkhorn', '4-Lane Sinkhorn<br>(Muon, n=3)', OCHRE],
      ['11_muon_qk_std', 'Muon + QK-Norm<br>(1-lane, n=3)', GREEN],
    ];
    Plotly.newPlot('chart-suite2', [{{
      type: 'bar',
      x: keys.map(k => k[1]),
      y: keys.map(k => f[k[0]].fp_ppl_mean),
      error_y: {{ type: 'data', array: keys.map(k => f[k[0]].fp_ppl_std), visible: true, color: '#24352f', thickness: 1.4 }},
      marker: {{ color: keys.map(k => k[2]) }},
      text: keys.map(k => f[k[0]].fp_ppl_mean.toFixed(1)),
      textposition: 'outside',
    }}], {{ ...baseLayout, yaxis: {{ ...baseLayout.yaxis, title: 'Val Perplexity (full 282k val)', range: [0, 172] }} }}, {{ responsive: true, displayModeBar: false }});

    // Fig 2: DC-clipping per-tensor breakdown
    const had = f['21_compact_had_muon'];
    const scopes = ['All Quantized', 'tok_emb Only (Tied)', 'Attention Only'];
    const dcSeries = [
      ['Plain H (CQ4)', [had.quant_ppl_mean.cq4, had.dc_breakdown_mean.tok_emb_only.cq4, had.dc_breakdown_mean.attn_only.cq4], CLAY],
      ['Single-Stage RS1 (D·H)', [had.quant_ppl_mean.rs1_cq4, had.dc_breakdown_mean.tok_emb_only.rs1_cq4, had.dc_breakdown_mean.attn_only.rs1_cq4], GREEN],
      ['Random Sign (D_r·H)', [had.quant_ppl_mean.rand1_cq4, had.dc_breakdown_mean.tok_emb_only.rand1_cq4, had.dc_breakdown_mean.attn_only.rand1_cq4], SAGE],
      ['2-Stage R2', [had.quant_ppl_mean.r2_cq4, had.dc_breakdown_mean.tok_emb_only.r2_cq4, had.dc_breakdown_mean.attn_only.r2_cq4], VIOLET],
    ];
    Plotly.newPlot('chart-dc', dcSeries.map(m => ({{
      type: 'bar', name: m[0], x: scopes, y: m[1], marker: {{ color: m[2] }},
      text: m[1].map(v => v.toFixed(2)), textposition: 'outside',
    }})), {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Zero-Shot Val PPL (FP32 = 55.92)', range: [50, 80] }},
      legend: {{ orientation: 'h', y: 1.14 }},
      margin: {{ l: 52, r: 16, t: 36, b: 48 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 3: Suite 1 Whistle SNR
    const w = Object.fromEntries(DATA.suite1.whistle_fixed_rate.map(r => [r.method, r.snr_db]));
    const rates = ['2-bit (2.125 bpw)', '3-bit (3.125 bpw)', '4-bit (4.125 bpw)'];
    const s1Series = [
      ['Uniform (asym)', [w['Uniform-INT2 (asym, 2.250 bpw)'], w['Uniform-INT3 (asym, 3.250 bpw)'], w['Uniform-INT4 (asym, 4.250 bpw)']], SAGE_LIGHT],
      ['1D Lloyd-Max (RS1)', [w['1D Lloyd-Max 2b (RS1 D*H)'], w['1D Lloyd-Max 3b (RS1 D*H)'], w['1D Lloyd-Max 4b (RS1 D*H)']], SAGE],
      ['A2 Hexagonal (exact)', [w['A2 Hexagonal 2b (RS1 D*H)'], w['A2 Hexagonal 3b (RS1 D*H)'], w['A2 Hexagonal 4b (RS1 D*H)']], OCHRE],
      ['D4 Lattice (RS1)', [w['D4 Lattice 2b (RS1 D*H)'], w['D4 Lattice 3b (RS1 D*H)'], w['D4 Lattice 4b (RS1 D*H)']], VIOLET],
      ['E8 Lattice (RS1)', [w['E8 Lattice 2b (RS1 D*H)'], w['E8 Lattice 3b (RS1 D*H)'], w['E8 Lattice 4b (RS1 D*H)']], GREEN],
    ];
    Plotly.newPlot('chart-suite1', s1Series.map(s => ({{
      type: 'bar', name: s[0], x: rates, y: s[1], marker: {{ color: s[2] }},
      text: s[1].map(v => v.toFixed(2)), textposition: 'outside',
    }})), {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Whistle 54.9M Weight SNR (dB)', range: [0, 24.5] }},
      legend: {{ orientation: 'h', y: 1.14 }},
      margin: {{ l: 52, r: 16, t: 36, b: 48 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 4: Suite 3 Unified Cactus WER
    const m3 = DATA.suite3.models;
    const dsLabels = ['FLEURS Clean<br>(909 / 346 sents)', 'CV17 Clean<br>(300 clips)', 'FLEURS Speaker-Sim', 'CV17 Speaker-Sim'];
    const dsKeys = ['fleurs_clean', 'cv17_clean', 'fleurs_spk', 'cv17_spk'];
    const mSeries = [
      ['v5_soup (Baseline)', 'v5_soup', SAGE_LIGHT],
      ['v6_adamw_ctrl (2.8k AdamW+EMA)', 'v6_adamw_ctrl', OCHRE],
      ['v6_muon_qat (2.8k Muon+EMA)', 'v6_muon_qat', GREEN_LIGHT],
      ['v7_muon_full (Full 622h Muon)', 'v7_muon_full', GREEN],
    ];
    Plotly.newPlot('chart-suite3', mSeries.map(s => ({{
      type: 'bar', name: s[0], x: dsLabels,
      y: dsKeys.map(k => m3[s[1]][k].wer_pct),
      marker: {{ color: s[2] }},
      text: dsKeys.map(k => m3[s[1]][k].wer_pct.toFixed(2) + '%'),
      textposition: 'outside',
    }})), {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Word Error Rate (%, lower=better)', range: [14, 33] }},
      legend: {{ orientation: 'h', y: 1.16 }},
      margin: {{ l: 52, r: 16, t: 44, b: 58 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 5: Phase 3 Main-Scale (Gates 3A, 3B, 3B+)
    const p3a = DATA.phase3.g3a;
    const p3b = DATA.phase3.g3b;
    const p3bp = DATA.phase3.g3bp;
    const p3MainItems = [
      ['6L Dense Base<br>(1,500 st)', p3a['3a_baseline'].val_ppl_mean, p3a['3a_baseline'].val_ppl_std, p3a['3a_baseline'].w4a8_ppl_mean, SAGE],
      ['x0_resid<br>(+12p)', p3a['3a_x0_resid'].val_ppl_mean, p3a['3a_x0_resid'].val_ppl_std, p3a['3a_x0_resid'].w4a8_ppl_mean, SAGE_LIGHT],
      ['R=1 Direct AG<br>(0 MACs)', p3bp['3bp_dense_6L_direct_ag'].val_ppl_mean, p3bp['3bp_dense_6L_direct_ag'].val_ppl_std, p3bp['3bp_dense_6L_direct_ag'].w4a8_ppl_mean, GREEN],
      ['R=1 AdaLN<br>(0 MACs)', p3bp['3bp_dense_6L_adaln'].val_ppl_mean, p3bp['3bp_dense_6L_adaln'].val_ppl_std, p3bp['3bp_dense_6L_adaln'].w4a8_ppl_mean, GREEN],
      ['Block AttnRes<br>(6L)', p3a['3a_block_attnres'].val_ppl_mean, p3a['3a_block_attnres'].val_ppl_std, p3a['3a_block_attnres'].w4a8_ppl_mean, CLAY],
      ['OmegaLoop SRP<br>(1+4x2+1 k1u)', p3bp['3bp_srp_k1u_1_4x2_1'].val_ppl_mean, p3bp['3bp_srp_k1u_1_4x2_1'].val_ppl_std, p3bp['3bp_srp_k1u_1_4x2_1'].w4a8_ppl_mean, OCHRE],
      ['U-MoLT<br>(3x2+3)', p3bp['3bp_umolt_3x2_3'].val_ppl_mean, p3bp['3bp_umolt_3x2_3'].val_ppl_std, p3bp['3bp_umolt_3x2_3'].w4a8_ppl_mean, CLAY],
      ['OmegaLoop CLR<br>(1+4x2+1)', p3bp['3bp_clr_1_4x2_1'].val_ppl_mean, p3bp['3bp_clr_1_4x2_1'].val_ppl_std, p3bp['3bp_clr_1_4x2_1'].w4a8_ppl_mean, CLAY],
      ['LOOM 6Lx2<br>+AdaLN', p3b['3b_loom_6Lx2_adaln'].val_ppl_mean, p3b['3b_loom_6Lx2_adaln'].val_ppl_std, p3b['3b_loom_6Lx2_adaln'].w4a8_ppl_mean, VIOLET],
      ['12L Dense<br>(22.0M)', p3b['3b_dense_12L'].val_ppl_mean, p3b['3b_dense_12L'].val_ppl_std, p3b['3b_dense_12L'].w4a8_ppl_mean, SAGE],
      ['6L Iso-FLOP<br>(2,261 st)', p3bp['3bp_dense_6L_iso_10L'].val_ppl_mean, p3bp['3bp_dense_6L_iso_10L'].val_ppl_std, p3bp['3bp_dense_6L_iso_10L'].w4a8_ppl_mean, GREEN_LIGHT],
    ];
    Plotly.newPlot('chart-phase3-main', [
      {{
        type: 'bar', name: 'FP32 Val PPL (n=3)',
        x: p3MainItems.map(i => i[0]),
        y: p3MainItems.map(i => i[1]),
        error_y: {{ type: 'data', array: p3MainItems.map(i => i[2]), visible: true, color: '#24352f', thickness: 1.3 }},
        marker: {{ color: p3MainItems.map(i => i[4]) }},
        text: p3MainItems.map(i => i[1].toFixed(2)),
        textposition: 'outside',
      }},
      {{
        type: 'scatter', mode: 'markers', name: 'Zero-Shot W4A8 PPL',
        x: p3MainItems.map(i => i[0]),
        y: p3MainItems.map(i => i[3]),
        marker: {{ color: '#24352f', size: 7, symbol: 'diamond-open', line: {{ width: 1.8 }} }},
      }},
    ], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'Val Perplexity (282k val, lower=better)', range: [36, 47.5] }},
      legend: {{ orientation: 'h', y: 1.13 }},
      margin: {{ l: 52, r: 16, t: 36, b: 92 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 6: Phase 3 High-TPP Stress Test (d=160, 4L)
    const htppItems = [
      ['4L Iso-Token<br>(5,859 st / 41 TPP)', '3bp_htpp_dense_4L_isotok'],
      ['SRP 1+2x3+1 k1u<br>(5,859 st / flat B=32)', '3bp_htpp_srp_1_2x3_1'],
      ['LOOM 4Lx2+AdaLN<br>(5,859 st / 2x KV)', '3bp_htpp_loom_4Lx2_adaln'],
      ['4L Iso-Train-FLOP<br>(8,811 st / 62 TPP)', '3bp_htpp_dense_4L_isoflop'],
    ];
    Plotly.newPlot('chart-phase3-htpp', [
      {{
        type: 'bar', name: 'FP32 Val PPL (n=3)',
        x: htppItems.map(i => i[0]),
        y: htppItems.map(i => p3bp[i[1]].val_ppl_mean),
        error_y: {{ type: 'data', array: htppItems.map(i => p3bp[i[1]].val_ppl_std), visible: true, color: '#24352f', thickness: 1.3 }},
        marker: {{ color: GREEN }},
        text: htppItems.map(i => p3bp[i[1]].val_ppl_mean.toFixed(2)),
        textposition: 'outside',
      }},
      {{
        type: 'bar', name: 'Zero-Shot W4A8 PPL (n=3)',
        x: htppItems.map(i => i[0]),
        y: htppItems.map(i => p3bp[i[1]].w4a8_ppl_mean),
        marker: {{ color: VIOLET }},
        text: htppItems.map(i => p3bp[i[1]].w4a8_ppl_mean.toFixed(2)),
        textposition: 'outside',
      }},
    ], {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Val Perplexity (d=160, 4L, lower=better)', range: [42, 53] }},
      legend: {{ orientation: 'h', y: 1.15 }},
      margin: {{ l: 52, r: 16, t: 36, b: 64 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 7: Gate 3C Long-Context Mixers (12.6M, n=3)
    const p3c = DATA.phase3.g3c;
    const cItems = [
      ['Pure ParaTTT<br>(6L, O(1) state)', '3c_parattt_pure', CLAY],
      ['2:1 ParaTTT<br>+ Global-NoPE', '3c_hybrid_parattt_nope', OCHRE],
      ['6L RoPE Base<br>(1,500 st)', '3a_baseline', SAGE],
      ['R=1 Direct AG<br>(6L RoPE)', '3bp_dense_6L_direct_ag', SAGE_LIGHT],
      ['2:1 SWA-RoPE<br>+ Global-NoPE', '3c_hybrid_swa_nope', GREEN],
      ['2:1 SWA+NoPE<br>+ R=1 Direct AG', '3c_hybrid_swa_nope_ag', GREEN],
      ['6L Iso-FLOP<br>(1,733 st)', '3c_iso_train_flop_base', GREEN_LIGHT],
    ];
    Plotly.newPlot('chart-phase3-3c', [
      {{
        type: 'bar', name: 'FP32 Val PPL (n=3)',
        x: cItems.map(i => i[0]),
        y: cItems.map(i => p3c[i[1]].val_ppl_mean),
        error_y: {{ type: 'data', array: cItems.map(i => p3c[i[1]].val_ppl_std), visible: true, color: '#24352f', thickness: 1.3 }},
        marker: {{ color: cItems.map(i => i[2]) }},
        text: cItems.map(i => p3c[i[1]].val_ppl_mean.toFixed(2)),
        textposition: 'outside',
      }},
      {{
        type: 'scatter', mode: 'markers', name: 'Zero-Shot W4A8 PPL',
        x: cItems.map(i => i[0]),
        y: cItems.map(i => p3c[i[1]].w4a8_ppl_mean),
        marker: {{ color: '#24352f', size: 7, symbol: 'diamond-open', line: {{ width: 1.8 }} }},
      }},
    ], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'Val Perplexity (282k val, lower=better)', range: [40, 52] }},
      legend: {{ orientation: 'h', y: 1.13 }},
      margin: {{ l: 52, r: 16, t: 36, b: 84 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 8: Gate 3D DeepSeek Engram + HashTrace (M4 Pro MPS, n=3)
    const p3d = DATA.phase3.g3d;
    const dItems = [
      ['6L MPS Base<br>(1,500 st)', '3d_mps_baseline', SAGE],
      ['6L Iso-FLOP<br>(1,523 st)', '3d_dense_iso_active', SAGE_LIGHT],
      ['Engram Wide<br>(16k×128)', '3d_engram_wide', OCHRE],
      ['Engram Narrow<br>(65k×32)', '3d_engram_narrow', GREEN],
      ['Engram Narrow<br>+ Direct AG', '3d_engram_narrow_plus_ag', GREEN],
      ['Engram Large<br>(262k×32)', '3d_engram_large', GREEN],
      ['HTPP 4L<br>Iso-FLOP', '3d_htpp_dense_4L_isoflop', CLAY],
      ['HTPP 4L<br>Engram Narrow', '3d_htpp_engram_narrow', VIOLET],
    ];
    Plotly.newPlot('chart-phase3-3d', [
      {{
        type: 'bar', name: 'FP32 Val PPL (n=3)',
        x: dItems.map(i => i[0]),
        y: dItems.map(i => p3d[i[1]].val_ppl_mean),
        error_y: {{ type: 'data', array: dItems.map(i => p3d[i[1]].val_ppl_std), visible: true, color: '#24352f', thickness: 1.3 }},
        marker: {{ color: dItems.map(i => i[2]) }},
        text: dItems.map(i => p3d[i[1]].val_ppl_mean.toFixed(2)),
        textposition: 'outside',
      }},
      {{
        type: 'scatter', mode: 'markers', name: 'W4A8 + INT8 RAM PPL',
        x: dItems.map(i => i[0]),
        y: dItems.map(i => p3d[i[1]].w4a8_ram8_ppl_mean),
        marker: {{ color: '#24352f', size: 7, symbol: 'diamond-open', line: {{ width: 1.8 }} }},
      }},
    ], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'Val Perplexity (lower=better)', range: [38, 52.5] }},
      legend: {{ orientation: 'h', y: 1.13 }},
      margin: {{ l: 52, r: 16, t: 36, b: 84 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 9: Gate 3H FWEM-Mini Live External Memory (n=3)
    const p3h = DATA.phase3.g3h;
    const hArms = [
      ['Window-Only<br>(No Store)', '3h_window_only'],
      ['Vanilla FWEM<br>(Additive W+dW)', '3h_fwem_vanilla'],
      ['Forget-Sparse FWEM<br>(Top-24 + Forget)', '3h_fwem_forget_sparse'],
      ['Forget-Sparse FWEM<br>+ 5 KiB Verbatim', '3h_fwem_plus_verbatim'],
    ];
    const hSeries = [
      ['ID4 Gist (%)', a => p3h[a].id4_on.gist_all_acc.mean, SAGE],
      ['2× OOD8 Gist (%)', a => p3h[a].ood8_on.gist_all_acc.mean, GREEN],
      ['OOD8 Overwrite (%)', a => p3h[a].ood8_on.gist_overwrite_acc.mean, VIOLET],
      ['OOD8 6-Tok Verbatim EM (%)', a => p3h[a].ood8_on.verbatim_em_acc.mean, OCHRE],
    ];
    Plotly.newPlot('chart-phase3-3h', hSeries.map(s => ({{
      type: 'bar', name: s[0],
      x: hArms.map(i => i[0]),
      y: hArms.map(i => s[1](i[1])),
      marker: {{ color: s[2] }},
      text: hArms.map(i => s[1](i[1]).toFixed(1) + '%'),
      textposition: 'outside',
    }})), {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Exact Autoregressive Recall (%)', range: [0, 114] }},
      legend: {{ orientation: 'h', y: 1.15 }},
      margin: {{ l: 52, r: 16, t: 36, b: 64 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 10: Gate 3G Compression Frontier (4-bit / 3-bit / 2-bit W*A8 PPL on 3-seed 3c_hybrid_swa_nope_ag)
    const g3p = DATA.phase3.g3g.prereg;
    const g3e = DATA.phase3.g3g.explor;
    const g3a8 = DATA.phase3.g3g.audit_e8;
    const gRates = ['4-bit (6.23 MiB)<br>FP32 = 42.41', '3-bit (4.73 MiB)<br>Plain vs E8', '2-bit (3.23 MiB)<br>Plain vs E8'];
    const gSeries = [
      ['Zero-Shot RTN', [g3p.rtn_w4.w_a8_ppl_mean, g3p.rtn_w3.w_a8_ppl_mean, g3p.rtn_w2.w_a8_ppl_mean], CLAY],
      ['Zero-Shot E8', [g3p.e8_4bit.w_a8_ppl_mean, g3p.e8_3bit.w_a8_ppl_mean, g3p.e8_2bit.w_a8_ppl_mean], SAGE],
      ['Mult Row-Scale FKL (0 B)', [g3e.rel_fkl_w4.w_a8_ppl_mean, g3e.rel_fkl_w3.w_a8_ppl_mean, g3e.rel_fkl_w2.w_a8_ppl_mean], OCHRE],
      ['2-Stage GSQ + Rel-FKL (Scalar)', [g3e.rel_fkl_w4.w_a8_ppl_mean, g3e.lw_gsq_plus_rs_w3.w_a8_ppl_mean, g3e.lw_gsq_plus_rs_w2.w_a8_ppl_mean], VIOLET],
      ['Calibrated E8 + Rel-FKL (0 B)', [g3a8['4bit'].e8_rel_fkl_mean, g3a8['3bit'].e8_rel_fkl_mean, g3a8['2bit'].e8_rel_fkl_mean], GREEN],
    ];
    Plotly.newPlot('chart-phase3-3g', gSeries.map(s => ({{
      type: 'bar', name: s[0], x: gRates, y: s[1], marker: {{ color: s[2] }},
      text: s[1].map(v => v.toFixed(2)), textposition: 'outside',
    }})), {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'W*A8 Val Perplexity (lower=better)', range: [38, 114] }},
      legend: {{ orientation: 'h', y: 1.18 }},
      margin: {{ l: 52, r: 16, t: 48, b: 64 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 11: Gate 3F Grand Composition Bake-Off (6L Factorial + High-TPP 4L, n=3)
    const f3lm = DATA.phase3.g3f.lm;
    const f3Items = [
      ['6L Base<br>(1,500 st)', '3f_base', SAGE],
      ['6L Iso-FLOP<br>(1,523 st)', '3f_dense_isoflop', SAGE_LIGHT],
      ['2:1 SWA+NoPE<br>(g2)', '3f_swa_nope', OCHRE],
      ['2:1 SWA+NoPE<br>(All-6L g6)', '3f_swa_nope_g6', OCHRE],
      ['Engram 65k<br>(SparseAdam)', '3f_engram', VIOLET],
      ['SWA+NoPE<br>+ Engram', '3f_swa_engram', GREEN_LIGHT],
      ['3F Champion<br>(Sub-FLOP)', '3f_champion', GREEN],
      ['3F Champion<br>Large (262k)', '3f_champion_large', GREEN],
      ['HTPP 4L<br>Iso-FLOP', '3f_htpp_dense_isoflop', CLAY],
      ['HTPP 4L<br>Champion', '3f_htpp_champion', VIOLET],
    ];
    Plotly.newPlot('chart-phase3-3f', [
      {{
        type: 'bar', name: 'FP32 Val PPL (n=3)',
        x: f3Items.map(i => i[0]),
        y: f3Items.map(i => f3lm[i[1]].val_ppl_mean),
        error_y: {{ type: 'data', array: f3Items.map(i => f3lm[i[1]].val_ppl_std), visible: true, color: '#24352f', thickness: 1.3 }},
        marker: {{ color: f3Items.map(i => i[2]) }},
        text: f3Items.map(i => f3lm[i[1]].val_ppl_mean.toFixed(2)),
        textposition: 'outside',
      }},
      {{
        type: 'scatter', mode: 'markers', name: 'Zero-Shot W4-All / W4A8 PPL',
        x: f3Items.map(i => i[0]),
        y: f3Items.map(i => f3lm[i[1]].w4a8_all_mean ?? f3lm[i[1]].w4a8_ram8_mean),
        marker: {{ color: '#24352f', size: 7, symbol: 'diamond-open', line: {{ width: 1.8 }} }},
      }},
      {{
        type: 'scatter', mode: 'markers', name: 'Disjoint test.bin FP32 PPL',
        x: f3Items.map(i => i[0]),
        y: f3Items.map(i => f3lm[i[1]].test_ppl_mean),
        marker: {{ color: '#285d49', size: 7, symbol: 'circle', line: {{ width: 1, color: '#fffefa' }} }},
      }},
    ], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'Perplexity (lower=better)', range: [38, 53] }},
      legend: {{ orientation: 'h', y: 1.15 }},
      margin: {{ l: 52, r: 16, t: 40, b: 86 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 12: Gate 3F Zero-Shortcut MQAR (Q=4/16) + Key-Deranged Control (n=3)
    const f3m = DATA.phase3.g3f.mqar;
    const mArms = [
      ['6L Full-RoPE Base', '3f_mqar_base'],
      ['2:1 SWA-RoPE + Global-NoPE', '3f_mqar_swa_nope'],
      ['3F Triple-Stack Champion', '3f_mqar_champion'],
    ];
    const mBars = [
      ['ID T=256 (%)', a => f3m[a].T256.acc_mean, SAGE],
      ['2× OOD T=512 (%)', a => f3m[a].T512.acc_mean, GREEN_LIGHT],
      ['4× OOD T=1024 (%)', a => f3m[a].T1024.acc_mean, GREEN],
      ['Key-Deranged Old @1024 (%)', a => f3m[a].T1024.deranged_old_mean, CLAY],
    ];
    Plotly.newPlot('chart-phase3-3f-mqar', mBars.map(s => ({{
      type: 'bar', name: s[0],
      x: mArms.map(i => i[0]),
      y: mArms.map(i => s[1](i[1])),
      marker: {{ color: s[2] }},
      text: mArms.map(i => s[1](i[1]).toFixed(1) + '%'),
      textposition: 'outside',
    }})), {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Zero-Shortcut Q=4/16 Recall (%)', range: [0, 114] }},
      legend: {{ orientation: 'h', y: 1.15 }},
      margin: {{ l: 52, r: 16, t: 36, b: 56 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 13: Phase 5 4-Point Scaling Curve (12.8M -> 94.2M, Gates 5A/5M/5P)
    const p5sc = DATA.phase5.scaling;
    Plotly.newPlot('chart-phase5-scaling', [
      {{
        type: 'scatter', mode: 'lines+markers+text', name: 'Dense FP32 Val',
        x: p5sc.dense_points.map(p => p.active_m),
        y: p5sc.dense_points.map(p => p.val_ppl),
        text: p5sc.dense_points.map(p => p.val_ppl.toFixed(2)),
        textposition: 'top center',
        line: {{ color: SAGE, width: 2.2 }}, marker: {{ size: 8, color: SAGE }},
      }},
      {{
        type: 'scatter', mode: 'lines+markers', name: 'Dense W4-all Val',
        x: p5sc.dense_points.map(p => p.active_m),
        y: p5sc.dense_points.map(p => p.w4_ppl),
        line: {{ color: SAGE_LIGHT, width: 1.8, dash: 'dot' }}, marker: {{ size: 7, symbol: 'diamond-open', color: SAGE }},
      }},
      {{
        type: 'scatter', mode: 'lines+markers+text', name: 'champ_g6 FP32 Val (Core v2)',
        x: p5sc.champ_g6_points.map(p => p.active_m),
        y: p5sc.champ_g6_points.map(p => p.val_ppl),
        text: p5sc.champ_g6_points.map(p => p.val_ppl.toFixed(2)),
        textposition: 'bottom center',
        line: {{ color: GREEN, width: 2.8 }}, marker: {{ size: 9, color: GREEN }},
      }},
      {{
        type: 'scatter', mode: 'lines+markers', name: 'champ_g6 W4-all Val',
        x: p5sc.champ_g6_points.map(p => p.active_m),
        y: p5sc.champ_g6_points.map(p => p.w4_ppl),
        line: {{ color: GREEN_LIGHT, width: 1.8, dash: 'dot' }}, marker: {{ size: 7, symbol: 'diamond', color: GREEN }},
      }},
    ], {{
      ...baseLayout,
      xaxis: {{ ...baseLayout.xaxis, title: 'Active Parameters (Millions, log scale)', type: 'log', tickvals: [12.8, 28.6, 58.8, 94.2], ticktext: ['12.8M', '28.6M', '58.8M', '94.2M'] }},
      yaxis: {{ ...baseLayout.yaxis, title: 'WikiText-103 Val PPL (lower=better)', range: [33.2, 46.2] }},
      legend: {{ orientation: 'h', y: 1.15 }},
      margin: {{ l: 54, r: 22, t: 42, b: 56 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 14: Gate 5T.2 Zero-PyTorch ONNX W4A8 58.8M CPU B=1 Throughput (T=512..8192, t=6)
    const o58 = DATA.phase5.onnx58m;
    const oLens = ['T512', 'T2048', 'T4096', 'T8192'];
    const oLabels = ['T = 512', 'T = 2,048', 'T = 4,096', 'T = 8,192'];
    Plotly.newPlot('chart-phase5-onnx58m', [
      {{
        type: 'bar', name: '58.3M Dense ONNX W4A8 (tok/s)',
        x: oLabels,
        y: oLens.map(k => o58.dense_t6[k].median_tok_per_s),
        marker: {{ color: SAGE }},
        text: oLens.map(k => o58.dense_t6[k].median_tok_per_s.toFixed(0)),
        textposition: 'outside',
      }},
      {{
        type: 'bar', name: '58.8M champ_g6 ONNX W4A8 + INT4 Engram (tok/s)',
        x: oLabels,
        y: oLens.map(k => o58.champ_t6[k].median_tok_per_s),
        marker: {{ color: GREEN }},
        text: oLens.map(k => o58.champ_t6[k].median_tok_per_s.toFixed(0) + ' (' + o58.speedup_t6[k].toFixed(2) + '×)'),
        textposition: 'outside',
      }},
    ], {{
      ...baseLayout, barmode: 'group',
      yaxis: {{ ...baseLayout.yaxis, title: 'Zero-PyTorch CPU B=1 Decode (tok/s, higher=better)', range: [0, 1080] }},
      legend: {{ orientation: 'h', y: 1.15 }},
      margin: {{ l: 58, r: 16, t: 40, b: 48 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 15: Gate 5X.1 Clean-Room K-FAC Low-Curvature Pruning Sweep
    const kf = DATA.phase5.kfac;
    const kfFracs = ['prune_00', 'prune_25', 'prune_50', 'prune_75'];
    const kfX = ['0% (Full)', '25% Pruned', '50% Pruned', '75% Pruned'];
    Plotly.newPlot('chart-phase5-kfac', [
      {{
        type: 'scatter', mode: 'lines+markers+text', name: 'champ_g6 + Engram: Closed-Book (4k Facts)',
        x: kfX, y: kfFracs.map(k => kf['5x_kfac_champ_g6'].pruning_sweep_2seed_mean[k].retention.closedbook_ret_pct),
        text: kfFracs.map(k => kf['5x_kfac_champ_g6'].pruning_sweep_2seed_mean[k].retention.closedbook_ret_pct.toFixed(1) + '%'),
        textposition: 'top center', line: {{ color: GREEN, width: 3 }}, marker: {{ size: 9, color: GREEN }},
      }},
      {{
        type: 'scatter', mode: 'lines+markers', name: 'champ_g6 + Engram: Logic + Open-Book',
        x: kfX, y: kfFracs.map(k => kf['5x_kfac_champ_g6'].pruning_sweep_2seed_mean[k].retention.logic_openbook_ret_pct),
        line: {{ color: GREEN_LIGHT, width: 2, dash: 'dash' }}, marker: {{ size: 7, symbol: 'diamond', color: GREEN }},
      }},
      {{
        type: 'scatter', mode: 'lines+markers+text', name: 'Dense (No Engram): Closed-Book (4k Facts)',
        x: kfX, y: kfFracs.map(k => kf['5x_kfac_dense'].pruning_sweep_2seed_mean[k].retention.closedbook_ret_pct),
        text: kfFracs.map(k => kf['5x_kfac_dense'].pruning_sweep_2seed_mean[k].retention.closedbook_ret_pct.toFixed(1) + '%'),
        textposition: 'bottom center', line: {{ color: CLAY, width: 3 }}, marker: {{ size: 9, color: CLAY }},
      }},
      {{
        type: 'scatter', mode: 'lines+markers', name: 'Dense (No Engram): Logic + Open-Book',
        x: kfX, y: kfFracs.map(k => kf['5x_kfac_dense'].pruning_sweep_2seed_mean[k].retention.logic_openbook_ret_pct),
        line: {{ color: SAGE, width: 2, dash: 'dash' }}, marker: {{ size: 7, symbol: 'diamond-open', color: SAGE }},
      }},
    ], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'Capability Retention (% of Unpruned)', range: [-6, 114] }},
      legend: {{ orientation: 'h', y: 1.22 }},
      margin: {{ l: 54, r: 16, t: 54, b: 48 }},
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 16a: Gate 5V Tier-1 Engram Compression (Disk MiB vs FineWeb-Edu Test PPL)
    const t1e = DATA.phase5.tier1_engram;
    const eRows = [
      ['FP16<br>(64 MiB)', 'fp16_16bpw', SAGE],
      ['INT4<br>(18 MiB)', 'int4_4p5bpw', GREEN_LIGHT],
      ['2.50-bpw<br>STE (10 MiB)', 'log2bit_2p5bpw_ste200', GREEN],
      ['2.25-bpw<br>STE (9 MiB)', 'ternary_2p25bpw_ste200', VIOLET],
      ['2.50-bpw<br>PTQ (10 MiB)', 'log2bit_2p5bpw_ptq', OCHRE],
    ];
    Plotly.newPlot('chart-phase5-engram', [{{
      type: 'bar', name: 'FP32 Backbone Test PPL',
      x: eRows.map(r => r[0]),
      y: eRows.map(r => t1e[r[1]].test_ppl_fp32_backbone),
      marker: {{ color: eRows.map(r => r[2]) }},
      text: eRows.map(r => t1e[r[1]].test_ppl_fp32_backbone.toFixed(3)),
      textposition: 'outside',
    }}], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'FineWeb-Edu Test PPL', range: [37.40, 37.76] }},
      margin: {{ l: 54, r: 10, t: 24, b: 62 }},
      showlegend: false,
    }}, {{ responsive: true, displayModeBar: false }});

    // Fig 16b: bemtevi v2 Blind 2,418-Clip Edge Rescoring Ladder (Gates 5N/5P/5Q/5S)
    const asrLabels = ['Greedy<br>(43.4 MiB)', '4-Gram LM<br>(48.5 MiB)', '5N Neural<br>(11.2 MiB)', '5Q ONNX<br>(11.35 MiB)', '5S MWER+MBR<br>(11.35 MiB)'];
    const asrWer = [11.55, 10.63, 9.88, 9.45, 9.36];
    const asrCols = [CLAY, SAGE, OCHRE, GREEN, GREEN_LIGHT];
    Plotly.newPlot('chart-phase5-asr', [{{
      type: 'bar', name: '4-Split Blind Mean WER (%)',
      x: asrLabels, y: asrWer, marker: {{ color: asrCols }},
      text: asrWer.map(v => v.toFixed(2) + '%'), textposition: 'outside',
    }}], {{
      ...baseLayout,
      yaxis: {{ ...baseLayout.yaxis, title: 'Blind 2,418-Clip 4-Mean WER (%)', range: [8.5, 12.2] }},
      margin: {{ l: 54, r: 10, t: 24, b: 62 }},
      showlegend: false,
    }}, {{ responsive: true, displayModeBar: false }});
  </script>
</body>
</html>
"""
    out = DOCS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"[Blog] Generated editorial {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
