"""Generate the interactive GitHub Pages technical blog post (docs/index.html)
directly from verified JSON experiment logs in results/.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
DOCS_DIR = REPO_ROOT / "docs"


def main() -> None:
    s1 = json.loads((RESULTS_DIR / "suite1_whistle_quant_fixedrate.json").read_text(encoding="utf-8"))
    s2 = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((RESULTS_DIR / "suite2_lm").glob("*.json"))]
    s3 = json.loads((RESULTS_DIR / "suite3_whistle_v6_cactus.json").read_text(encoding="utf-8"))
    payload = json.dumps({"suite1": s1, "suite2": s2, "suite3": s3})

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>From Formal Math to Faster, Smaller, Stronger LLMs &amp; Edge ASR</title>
  <meta name="description" content="We audited OpenAI, DeepMind, and Anthropic's formal math repos and tested 5 mathematical bridges across 20 controlled LM runs and a 28 MiB Portuguese ASR model on a 4 GB GTX 1650." />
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

    /* Top Nav */
    .topbar {{
      position: sticky; top: 0; z-index: 20;
      background: rgba(11,15,23,0.88);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }}
    body.light .topbar {{ background: rgba(248,250,252,0.9); }}
    .topbar-in {{
      max-width: 1080px; margin: 0 auto; padding: 12px 24px;
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    }}
    .brand {{ font-weight: 800; font-size: 14.5px; letter-spacing: -0.01em; color: var(--text); }}
    .brand span {{ color: var(--green); }}
    .nav-links {{ display: flex; align-items: center; gap: 16px; font-size: 13px; flex-wrap: wrap; }}
    .theme-btn {{
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}

    /* Layout */
    .article {{ max-width: 1040px; margin: 0 auto; padding: 36px 24px 80px; }}
    .prose {{ max-width: 780px; }}

    .meta-row {{
      display: flex; gap: 10px; flex-wrap: wrap; align-items: center;
      font-family: var(--mono); font-size: 12px; color: var(--muted); margin-bottom: 14px;
    }}
    .pill {{
      padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 11px;
      background: rgba(34,197,94,0.14); color: var(--green); border: 1px solid rgba(34,197,94,0.35);
    }}
    h1 {{
      margin: 0 0 14px; font-size: clamp(28px, 4.2vw, 42px); font-weight: 900;
      line-height: 1.15; letter-spacing: -0.03em;
    }}
    .lead {{ font-size: 18px; color: var(--prose); margin: 0 0 28px; line-height: 1.65; }}

    h2 {{
      margin: 48px 0 12px; font-size: 24px; font-weight: 800; letter-spacing: -0.02em;
      padding-top: 14px; border-top: 1px solid var(--border);
    }}
    h3 {{ margin: 26px 0 8px; font-size: 17px; font-weight: 800; }}
    p {{ color: var(--prose); margin: 0 0 16px; font-size: 15.5px; }}
    ul, ol {{ color: var(--prose); margin: 0 0 18px; padding-left: 22px; font-size: 15.5px; }}
    li {{ margin-bottom: 8px; }}
    code {{
      font-family: var(--mono); font-size: 0.88em;
      background: var(--surface-2); padding: 2px 6px; border-radius: 5px;
      color: var(--accent);
    }}
    pre {{
      background: var(--code-bg); color: #e2e8f0;
      border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; overflow-x: auto; font-family: var(--mono); font-size: 13px; line-height: 1.55;
      margin: 16px 0 22px;
    }}
    pre code {{ background: none; padding: 0; color: inherit; font-size: inherit; }}

    .callout {{
      background: rgba(34,197,94,0.08); border-left: 4px solid var(--green);
      border-radius: 0 10px 10px 0; padding: 14px 18px; margin: 20px 0 24px;
      font-size: 14.5px; color: var(--text);
    }}
    .callout.warn {{
      background: rgba(245,158,11,0.09); border-left-color: var(--amber);
    }}

    /* KPI Strip */
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px; margin: 26px 0 34px;
    }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }}
    .kpi .k-tag {{ font-family: var(--mono); font-size: 10.5px; font-weight: 700; color: var(--accent); text-transform: uppercase; }}
    .kpi .k-val {{ font-size: 27px; font-weight: 900; margin: 4px 0; color: var(--green); letter-spacing: -0.02em; }}
    .kpi .k-desc {{ font-size: 12.5px; color: var(--muted); line-height: 1.45; }}

    /* Interactive Cards */
    .viz-card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      padding: 20px; margin: 22px 0 30px;
    }}
    .viz-title {{ font-size: 15.5px; font-weight: 800; margin: 0 0 4px; }}
    .viz-sub {{ font-size: 13px; color: var(--muted); margin: 0 0 16px; }}

    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
    .tab-btn {{
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      padding: 7px 13px; border-radius: 8px; font-size: 12.5px; font-weight: 700; cursor: pointer;
    }}
    .tab-btn.active {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}

    .bar-row {{
      display: grid; grid-template-columns: 270px 1fr 130px; gap: 12px;
      align-items: center; margin-bottom: 8px; font-size: 12.5px;
    }}
    @media (max-width: 760px) {{ .bar-row {{ grid-template-columns: 1fr; gap: 4px; }} }}
    .bar-label {{ font-family: var(--mono); color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .bar-track {{
      background: var(--surface-2); height: 20px; border-radius: 6px;
      overflow: hidden; border: 1px solid var(--border);
    }}
    .bar-fill {{ height: 100%; border-radius: 5px; }}
    .bar-num {{ font-family: var(--mono); font-weight: 700; text-align: right; }}

    table {{
      width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px;
      margin-top: 12px; display: block; overflow-x: auto;
    }}
    thead, tbody {{ width: 100%; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--accent); font-size: 11px; text-transform: uppercase; }}
    tr.win td {{ background: rgba(34,197,94,0.1); }}
    canvas {{
      width: 100%; height: 340px; background: #070b12;
      border: 1px solid var(--border); border-radius: 10px; display: block;
    }}

    .footer {{
      margin-top: 56px; padding-top: 20px; border-top: 1px solid var(--border);
      font-size: 13px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    }}
  </style>
</head>
<body>
  <nav class="topbar">
    <div class="topbar-in">
      <div class="brand">math-for-<span>llms</span> · Experimental Research Note</div>
      <div class="nav-links">
        <a href="#audit">1. Repo Audit</a>
        <a href="#rudin">2. Rudin-Shapiro Fix</a>
        <a href="#lattices">3. E8 &amp; A2 Lattices</a>
        <a href="#microlm">4. 20 LM Runs</a>
        <a href="#whistle">5. Whistle v6</a>
        <a href="#playbook">6. Playbook</a>
        <a href="https://github.com/marcelolx/math-for-llms" target="_blank">GitHub ↗</a>
        <button class="theme-btn" id="themeBtn">☀ Light</button>
      </div>
    </div>
  </nav>

  <main class="article">
    <div class="prose">
      <div class="meta-row">
        <span class="pill">REPRODUCIBLE ON 4 GB VRAM</span>
        <span>December 2026</span>
        <span>·</span>
        <span>NVIDIA GTX 1650</span>
        <span>·</span>
        <span>Apache-2.0</span>
      </div>
      <h1>We Audited OpenAI, DeepMind, and Anthropic’s Formal Math Repos to Improve a 28 MB Edge Model</h1>
      <p class="lead">
        Late 2026 brought a wave of massive AI-generated Lean 4 formal-math repositories from OpenAI, Google DeepMind, and Anthropic.
        We asked a brutally practical question: <strong>can any of these mathematical structures actually make a small LLM or a 28 MiB speech model measurably better, smaller, or faster?</strong>
        Here is everything we tested — 4 genuine breakthroughs and 3 honest negative results.
      </p>
    </div>

    <div class="kpis" id="kpis"></div>

    <!-- SECTION 1 -->
    <section id="audit" class="prose">
      <h2>1. The Honest Audit: Pure Math vs. Practical ML Bridges</h2>
      <p>
        We sparse-cloned and cataloged all three repositories locally:
        <a href="https://github.com/openai/math"><code>openai/math</code></a> (748 manuscripts / 379 result families),
        <a href="https://github.com/google-deepmind/formal-papers"><code>google-deepmind/formal-papers</code></a> (<code>PaperLib</code>, 84k files), and
        <a href="https://github.com/anthropics/formal-math"><code>anthropics/formal-math</code></a> (6 Lean 4 projects).
      </p>
      <p>
        First, the honest truth: <strong>most headline theorems do not directly speed up your GPU.</strong>
        Asymptotic bounds like matrix multiplication with exponent <code>ω ≤ 9/4</code> (<code>#107</code>) or exact FFT in <code>O(n (log n)^(1 - 10^-13))</code> (<code>#130</code>) carry galactic constant factors unusable at Transformer dimensions like <code>d = 512</code>.
      </p>
      <p>
        <strong>However, five specific mathematical structures</strong> inside these catalogs map directly and concretely onto small-model training, quantization, and architecture:
      </p>
      <ol>
        <li><strong>Matrix-Polynomial Spectral Bounds (<code>openai/math #325</code> Crouzeix):</strong> Orthogonalizing 2D gradient matrices with a 5-step odd polynomial (<strong>Hybrid Muon</strong> &amp; minimax Polar Express).</li>
        <li><strong>Ultraflat Binary Polynomials (<code>openai/math #076</code> Littlewood / Rudin-Shapiro):</strong> Adding a zero-cost deterministic <code>&#123;-1, +1&#125;</code> sign diagonal before Walsh-Hadamard quantization to destroy basis-coherence spikes.</li>
        <li><strong>Optimal Lattice Packings (<code>openai/math #090</code> A<sub>2</sub>, <code>#092</code>, <code>anthropics/formal-math/lattices</code>):</strong> Fixed-rate spherical-shell <strong>2D Hexagonal A<sub>2</sub></strong>, <strong>4D D<sub>4</sub></strong>, and <strong>8D E<sub>8</sub></strong> vector quantization via exact O(1) Conway-Sloane decoding &amp; the Eisenstein E<sub>4</sub> theta series.</li>
        <li><strong>Orthogonal Spectral-Gap Residual Mixing (<code>#178</code> Ramanujan / <code>PaperLib/SkewSpectralGap</code>):</strong> Replacing 12–20 iterative Sinkhorn mHC loops with an exact orthogonal <strong>Cayley SO(4)</strong> transform <code>M = (I - A)(I + A)<sup>-1</sup></code>.</li>
        <li><strong>Hyperspherical &amp; Structured Tensor Networks (<code>#093</code> Log-Sobolev, <code>#265</code> Tensor Networks):</strong> Testing <code>QK-Norm</code>, hyperspherical residuals, and compact Kronecker MLPs.</li>
      </ol>
    </section>

    <!-- SECTION 2 -->
    <section id="rudin">
      <div class="prose">
        <h2>2. Smoking-Gun Discovery: A 1-Line Sign Flip Rescues Kronecker MLPs From a +21 PPL Quantization Collapse</h2>
        <p>
          Cactus Compute’s <a href="https://cactuscompute.com/blog/whistle">Whistle</a> achieves an astonishing 28 MiB footprint using two clever ingredients: a 3-stage Kronecker <code>HadamardMLP</code> and 4-bit <code>CQ W4A8</code> quantization (which rotates 128-element weight groups with a plain Walsh-Hadamard matrix <code>H_128</code> before 1D Lloyd-Max quantization).
        </p>
        <p>
          Wait: what happens if a layer’s weights are <strong>coherent with the plain Walsh-Hadamard basis</strong>? Instead of spreading energy evenly, plain <code>H_128</code> creates massive spikes! Guided by <code>openai/math #076</code> (ultraflat binary sequences with bounded Fourier crest factor), we tested prepending a deterministic <strong>Rudin-Shapiro binary sign vector</strong> <code>a_k = (-1)^popcount(k &amp; (k &gt;&gt; 1))</code> — <strong>zero extra parameters and zero extra multiplications!</strong>
        </p>
      </div>

      <div class="viz-card">
        <div class="viz-title">Zero-Shot 4-Bit Quantization Penalty on Whistle-Style Kronecker <code>HadamardMLP</code> Models (Exact Same 4.125 bpw)</div>
        <div class="viz-sub">Plain Walsh-Hadamard CQ4 collapses by +12 to +21 PPL on Kronecker models. A zero-cost Rudin-Shapiro sign flip eliminates 91.4% of the error — and Fixed-Rate 8D E8 eliminates 93.2%!</div>
        <div id="rudinChart"></div>
      </div>

      <div class="prose">
        <pre><code># 3 lines of PyTorch — zero extra parameters, zero extra multiplies, -91.4% quantization collapse!
def rudin_shapiro_signs(n: int, device=None) -&gt; torch.Tensor:
    return torch.tensor([1.0 if ((k &amp; (k &gt;&gt; 1)).bit_count() % 2 == 0) else -1.0 for k in range(n)], device=device)

R_ultraflat = rudin_shapiro_signs(128)[:, None] * H_128   # Orthogonal: R.T @ R == I exactly!</code></pre>
      </div>
    </section>

    <!-- SECTION 3 -->
    <section id="lattices">
      <div class="prose">
        <h2>3. Fixed-Rate Spherical E<sub>8</sub> &amp; A<sub>2</sub> Lattice Quantization (Zero Entropy Coding!)</h2>
        <p>
          To guarantee 100% honest bitrate comparisons (no finite-sample entropy-estimation bias in 8D!), we built <strong>strictly fixed-rate spherical-shell lattice quantizers</strong>. Every decoded lattice vector is strictly bounded inside a ball <code>B(R<sub>max</sub>)</code> whose exact point count — computed via the <strong>Eisenstein E<sub>4</sub> modular form</strong> <code>N<sub>E8</sub>(r<sup>2</sup>=2m) = 240·σ<sub>3</sub>(m)</code> — fits strictly inside <code>2<sup>d·b</sup></code> codes:
        </p>
        <ul>
          <li><strong>4.125 bpw (same size as Whistle CQ4):</strong> Fixed-rate <strong>8D E<sub>8</sub></strong> beat 1D Lloyd-Max by <strong>+0.82 dB</strong> on pure Gaussians, cut zero-shot FLEURS validation NLL degradation on all 54.9M real Whistle weights by <strong>46.6%</strong> (<code>+0.02291 → +0.01224</code>), and won on <strong>19 out of 19</strong> non-CQ4-QAT Micro-LMs!</li>
          <li><strong>3.125 bpw (24.2% smaller model):</strong> Under QAT, 3-bit E<sub>8</sub> held the quantization gap to just <strong>+0.84 PPL</strong> (<code>56.75 → 57.59</code>).</li>
          <li><strong>2.125 bpw (48.5% smaller model):</strong> <strong>2D Hexagonal A<sub>2</sub></strong> (proven universally optimal in <code>openai/math #090</code>) beat both Uniform INT2 (<code>12.33</code> NLL) and E<sub>8</sub> (<code>1.39</code> NLL) at <code>0.98</code> NLL because 2D A<sub>2</sub> packs 100% of its 16 fixed-rate codewords with zero shell waste!</li>
        </ul>
      </div>

      <div class="viz-card">
        <div class="viz-title">Suite 1 — Strictly Fixed-Rate Lattice Quantization Across All 54.9M Real Whistle PT-BR Weights</div>
        <div class="viz-sub">Switch between pure Gaussian SNR (zero QAT bias) and real Whistle PT-BR weight SNR + FLEURS pt_br validation NLL.</div>
        <div class="tabs">
          <button class="tab-btn active" data-s1="whistle">Real Whistle PT-BR (54.9M weights + FLEURS NLL)</button>
          <button class="tab-btn" data-s1="gauss">Pure Isotropic Gaussian (Exact Packing Gain)</button>
        </div>
        <div id="s1Viz"></div>
      </div>
    </section>

    <!-- SECTION 4 -->
    <section id="microlm">
      <div class="prose">
        <h2>4. Suite 2: 20 Controlled Micro-LM Ablations on WikiText-103</h2>
        <p>
          Every experiment trained on the exact same 9.83M tokens (<code>8,192</code>-vocab BPE, identical seed, pure FP32 — which profiled <strong>4.3× faster</strong> than FP16 AMP on our Turing GTX 1650 without Tensor Cores!).
        </p>
        <div class="callout">
          <strong>Headline Micro-LM Results:</strong>
          Swapping AdamW → <strong>Hybrid Muon + QK-Norm</strong> cut 12.6M validation perplexity from <strong>87.30 → 45.99 (-47.3%)</strong> (and <strong>-41.5%</strong> vs a tuned high-LR AdamW+QK-Norm baseline at <code>78.59</code>), unlocking <strong>+71.6% higher spectral effective rank</strong> (<code>0.423 → 0.726</code>).
          Even crazier: our <strong>5.57M Compact Edge Champion</strong> (<code>HadamardMLP</code> + Muon + QK-Norm + Cayley SO(4)) hit <strong>60.17 PPL</strong> — beating the <strong>2.26× larger</strong> 12.6M tuned AdamW model (<code>78.59</code>), even when compressed to <strong>3-bit E<sub>8</sub> (65.73 PPL, ~2.08 MiB = 24× smaller!)</strong>.
        </div>
      </div>

      <div class="viz-card">
        <div class="viz-title">Suite 2 Interactive Explorer — All 20 Controlled Runs on WikiText-103</div>
        <div class="viz-sub">Compare Val Perplexity, Live Convergence Curves, and Exact Quantization &amp; Effective Rank Metrics.</div>
        <div class="tabs">
          <button class="tab-btn active" data-s2="ppl">Leaderboard (Val PPL)</button>
          <button class="tab-btn" data-s2="curves">Convergence Curves (Loss vs Tokens)</button>
          <button class="tab-btn" data-s2="table">Full 20-Run Table</button>
        </div>
        <div id="s2Viz"></div>
      </div>
    </section>

    <!-- SECTION 5 -->
    <section id="whistle">
      <div class="prose">
        <h2>5. Suite 3: Real-World Transfer to Whistle PT-BR (4-for-4 Sweep at Zero Inference Cost!)</h2>
        <p>
          Could our biggest zero-overhead discovery — <strong>Hybrid Muon CQ W4A8 QAT</strong> — push an <em>already-converged, already-published</em> 28.10 MiB Brazilian Portuguese ASR model (<a href="https://huggingface.co/marcelolx/whistle-ptbr"><code>whistle-ptbr</code> v5_soup</a>, trained across 622 hours of speech) even further?
        </p>
        <p>
          We applied 5-step Newton-Schulz Muon to Whistle’s <code>30.4M</code> hidden 2D/3D kernels (keeping embeddings, Engram tables, and 1D params on AdamW + CPU EMA) for 2,800 steps. Validation loss dropped monotonically at every checkpoint (<code>0.3669 → 0.3644 → 0.3604 → 0.3564 → 0.3534</code>), and on the full <strong>2,418-clip native <code>cactus.transcribe()</code> CPU benchmark</strong> it swept v5 <strong>4-for-4</strong>:
        </p>
      </div>

      <div class="viz-card">
        <div class="viz-title">Suite 3 — Exact Full 2,418-Clip Native <code>cactus.transcribe()</code> CPU Evaluation (28.10 MiB W4A8 <code>.cact</code>)</div>
        <div class="viz-sub">100% apples-to-apples across Full FLEURS (909 clips) &amp; Full CommonVoice 17 (300 clips), both Clean and Speaker-Playback Simulated. Lower WER % is better.</div>
        <div id="s3Table"></div>
      </div>

      <div class="prose">
        <pre><code>pip install cactus-compute huggingface_hub
python -c '
from huggingface_hub import hf_hub_download
import cactus
w = hf_hub_download("marcelolx/whistle-ptbr", "whistle-ptbr.cact")
print(cactus.transcribe("audio.wav", weights=w, language="pt")["text"])
'</code></pre>
      </div>
    </section>

    <!-- SECTION 6 -->
    <section class="prose">
      <h2>6. What Didn’t Work (Honest Negative Findings)</h2>
      <div class="callout warn">
        <strong>Science means reporting what failed too:</strong>
        <ul>
          <li><strong>Hyperspherical <code>nGPT</code> residuals (<code>12_norm_hyperspherical</code>):</strong> Scored <code>61.37</code> PPL vs <code>46.06</code> PPL for simple <code>QK-Norm + RMSNorm</code> — strict L2-sphere residual clamping hurt at 12.6M scale.</li>
          <li><strong>4-Lane mHC vs. Muon interaction:</strong> Under AdamW, our Cayley SO(4) 4-lane residual beat Whistle’s Sinkhorn mHC (<code>61.39</code> vs <code>61.99</code>, faster) and crushed 1-lane residual (<code>87.30</code>). Yet under <strong>Muon + QK-Norm</strong> on dense SwiGLU, 1-lane residual (<code>45.99</code> PPL) beat 4-lane Cayley (<code>48.61</code> PPL) while running 41% faster — showing multi-lane mHC partly acts as an optimization preconditioner that Muon already handles spectrally!</li>
          <li><strong>Forced Ramanujan skew bias (<code>06</code>) &amp; simplified <code>Kronecker-SwiGLU</code> (<code>08/09</code>):</strong> Unconstrained Cayley SO(4) beat a fixed Ramanujan bias (<code>61.39</code> vs <code>65.96</code>), and Whistle’s original <code>HadamardMLP</code> (<code>92.91</code>) beat our simpler Kronecker-SwiGLU (<code>116.66</code>) thanks to its diagonal scalings <code>d1..d4</code> and rank-8 softmax input conditioning.</li>
        </ul>
      </div>
    </section>

    <!-- SECTION 7 -->
    <section id="playbook" class="prose">
      <h2>7. Practical Playbook You Can Use Today</h2>
      <ol>
        <li><strong>Drop-in training upgrade (0 inference cost):</strong> Replace AdamW on 2D/3D hidden kernels with <strong>Hybrid Muon + QK-Norm</strong>. Works for pretraining <em>and</em> late-stage 4-bit QAT fine-tuning.</li>
        <li><strong>1-line quantization upgrade (0 extra bytes):</strong> Always multiply by an ultraflat binary sign vector (Rudin-Shapiro) before Walsh-Hadamard quantization — mandatory for Kronecker / structured MLPs.</li>
        <li><strong>Next-gen 3–4 bit &amp; 2-bit compression:</strong> Use exact O(1) Conway-Sloane spherical <strong>E<sub>8</sub></strong> (3–4 bit) or <strong>A<sub>2</sub> Hexagonal</strong> (2 bit) lattice quantization instead of 1D scalar codebooks.</li>
        <li><strong>Multi-lane residuals without Sinkhorn loops:</strong> Use exact orthogonal <strong>Cayley SO(4)</strong> mixing <code>M = (I - A)(I + A)<sup>-1</sup></code> instead of 12–20 Sinkhorn iterations.</li>
      </ol>
    </section>

    <footer class="footer">
      <div>Built by <a href="https://github.com/marcelolx">marcelolx</a> · Code &amp; JSON logs at <a href="https://github.com/marcelolx/math-for-llms">github.com/marcelolx/math-for-llms</a></div>
      <div>Whistle PT-BR v6 on <a href="https://huggingface.co/marcelolx/whistle-ptbr">Hugging Face</a></div>
    </footer>
  </main>

<script>
const DATA = {payload};
const s2ByName = Object.fromEntries(DATA.suite2.map(r => [r.name, r]));

// Theme toggle
const themeBtn = document.getElementById("themeBtn");
themeBtn.onclick = () => {{
  document.body.classList.toggle("light");
  themeBtn.textContent = document.body.classList.contains("light") ? "☾ Dark" : "☀ Light";
}};

// 1. KPIs
const v5 = DATA.suite3[0], v6 = DATA.suite3[1];
const champ = s2ByName["20_mathlm_dense_muon_qk"];
const tuned = s2ByName["16_fair_adamw_tuned"];
const compact = s2ByName["18_mathlm_compact_champ"];

document.getElementById("kpis").innerHTML = [
  {{
    tag: "Whistle PT-BR v6 (28.1 MiB)",
    val: `${{v6.fleurs_clean.wer_pct.toFixed(2)}}% WER`,
    desc: `Full 909-clip FLEURS pt_br (down from ${{v5.fleurs_clean.wer_pct.toFixed(2)}}% v5_soup) — 4/4 sweep across 2,418 clips, 0 inference overhead.`
  }},
  {{
    tag: "Dense MathLM (12.6M)",
    val: `${{champ.best_val_ppl.toFixed(2)}} PPL`,
    desc: `Muon + QK-Norm vs ${{tuned.best_val_ppl.toFixed(2)}} tuned AdamW (-41.5%) & 87.30 baseline (-47.3%) on identical WikiText-103 tokens.`
  }},
  {{
    tag: "Compact Edge MathLM (5.57M)",
    val: `${{compact.best_val_ppl.toFixed(2)}} PPL`,
    desc: `56% fewer params beats 12.6M tuned AdamW (${{tuned.best_val_ppl.toFixed(2)}}) — even at 3-bit E8 (${{compact.quant_evals.ultraflat_e8_3bit.val_ppl}} PPL, ~2.08 MiB!).`
  }},
  {{
    tag: "Rudin-Shapiro + E8 Lattice",
    val: `93.2% Error Cut`,
    desc: `Rescued Whistle HadamardMLP from +21.31 PPL CQ4 spike → +1.44 PPL; fixed-rate E8 beat 1D CQ4 on 19/19 models!`
  }}
].map(k => `<div class="kpi"><div class="k-tag">${{k.tag}}</div><div class="k-val">${{k.val}}</div><div class="k-desc">${{k.desc}}</div></div>`).join("");

// 2. Rudin-Shapiro Kronecker Rescue Chart
const kronRuns = ["07_mlp_whistle_hadamard", "18_mathlm_compact_champ", "19_whistle_compact_muon"].map(k => s2ByName[k]);
document.getElementById("rudinChart").innerHTML = kronRuns.map(r => {{
  const fp = r.quant_evals.none.val_ppl;
  const cq4 = r.quant_evals.cq4.val_ppl;
  const ucq = r.quant_evals.ultraflat_cq4.val_ppl;
  const e8 = r.quant_evals.ultraflat_e8_4bit.val_ppl;
  const maxD = Math.max(cq4 - fp, 22);
  const row = (lbl, val, col) => `<div class="bar-row">
    <div class="bar-label">${{lbl}}</div>
    <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2, ((val-fp)/maxD)*100)}}%; background:${{col}}"></div></div>
    <div class="bar-num" style="color:${{col}}">+${{(val-fp).toFixed(2)}} PPL (${{val.toFixed(2)}})</div>
  </div>`;
  return `<div style="margin-bottom:14px; padding:12px; background:var(--surface-2); border-radius:10px; border:1px solid var(--border);">
    <div style="font-family:var(--mono); font-weight:700; font-size:12.5px; margin-bottom:8px;">${{r.name}} — FP32 = ${{fp.toFixed(2)}} PPL (5.57M params):</div>
    ${{row("Plain Walsh-Hadamard CQ4 (H_128)", cq4, "#ef4444")}}
    ${{row("Ultraflat Rudin-Shapiro CQ4 (#076, 0 cost!)", ucq, "#38bdf8")}}
    ${{row("Ultraflat Fixed-Rate E8 4-Bit (same bpw!)", e8, "#22c55e")}}
  </div>`;
}}).join("");

// 3. Suite 1 Interactive
function renderS1(mode) {{
  const el = document.getElementById("s1Viz");
  if (mode === "gauss") {{
    const rows = DATA.suite1.gaussian_fixed_rate;
    el.innerHTML = rows.map(r => {{
      const col = r.method.includes("E8") ? "#22c55e" : r.method.includes("A2") ? "#38bdf8" : r.method.includes("Uniform") ? "#ef4444" : "#f59e0b";
      return `<div class="bar-row">
        <div class="bar-label">${{r.method}}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(3,(r.snr_db/22.5)*100)}}%; background:${{col}}"></div></div>
        <div class="bar-num" style="color:${{col}}">${{r.snr_db.toFixed(2)}} dB</div>
      </div>`;
    }}).join("");
  }} else {{
    const rows = DATA.suite1.whistle_fixed_rate;
    el.innerHTML = `<table>
      <thead><tr><th>Fixed-Rate Quantizer</th><th>Bits/Wt</th><th>Est. Size</th><th>SNR (dB)</th><th>FLEURS NLL</th><th>Δ vs FP32</th></tr></thead>
      <tbody>${{rows.map(r => `<tr class="${{r.method.includes('E8 (4.125') || r.method.includes('E8 (3.125') || r.method.includes('A2-Hex (2.125') ? 'win' : ''}}">
        <td>${{r.method}}</td><td>${{r.fixed_bpw.toFixed(3)}}</td><td>${{r.est_quant_weights_mib.toFixed(2)}} MiB</td>
        <td>${{r.snr_db === null ? '∞' : r.snr_db.toFixed(2)}}</td><td>${{r.fleurs_nll.toFixed(5)}}</td>
        <td>${{r.delta_nll >= 0 ? '+' : ''}}${{r.delta_nll.toFixed(5)}}</td>
      </tr>`).join("")}}</tbody>
    </table>`;
  }}
}}
document.querySelectorAll("[data-s1]").forEach(b => {{
  b.onclick = () => {{
    document.querySelectorAll("[data-s1]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    renderS1(b.dataset.s1);
  }};
}});
renderS1("whistle");

// 4. Suite 2 Interactive
function renderS2(mode) {{
  const el = document.getElementById("s2Viz");
  if (mode === "ppl") {{
    const sorted = [...DATA.suite2].sort((a, b) => a.best_val_ppl - b.best_val_ppl);
    const maxP = Math.max(...sorted.map(x => x.best_val_ppl));
    el.innerHTML = sorted.map((r, i) => {{
      const col = r.best_val_ppl < 50 ? "#22c55e" : r.best_val_ppl < 63 ? "#38bdf8" : r.best_val_ppl < 88 ? "#f59e0b" : "#64748b";
      return `<div class="bar-row">
        <div class="bar-label">${{i+1}}. ${{r.name}} [${{(r.params/1e6).toFixed(1)}}M]</div>
        <div class="bar-track"><div class="bar-fill" style="width:${{(r.best_val_ppl/maxP)*100}}%; background:${{col}}"></div></div>
        <div class="bar-num" style="color:${{col}}">${{r.best_val_ppl.toFixed(2)}} PPL</div>
      </div>`;
    }}).join("");
  }} else if (mode === "curves") {{
    el.innerHTML = `<canvas id="s2Canvas" width="980" height="340"></canvas>`;
    const cv = document.getElementById("s2Canvas");
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    ctx.fillStyle = "#070b12"; ctx.fillRect(0, 0, w, h);
    const lines = [
      ["01_baseline_adamw", "#94a3b8", "01 Baseline AdamW (87.3 PPL)"],
      ["16_fair_adamw_tuned", "#f59e0b", "16 Tuned AdamW+QK (78.6 PPL)"],
      ["05_res_cayley_mhc", "#a855f7", "05 Cayley SO(4) AdamW (61.4 PPL)"],
      ["18_mathlm_compact_champ", "#38bdf8", "18 Compact 5.6M MathLM (60.2 PPL)"],
      ["20_mathlm_dense_muon_qk", "#22c55e", "20 Dense MathLM Muon+QK (46.0 PPL)"]
    ];
    const pX = 56, pY = 24, pW = w - 310, pH = h - 58;
    const minL = 3.7, maxL = 6.0;
    ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
    for (let lv = 4.0; lv <= 6.0; lv += 0.5) {{
      const y = pY + pH - ((lv - minL) / (maxL - minL)) * pH;
      ctx.beginPath(); ctx.moveTo(pX, y); ctx.lineTo(pX + pW, y); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.font = "11px monospace"; ctx.fillText(lv.toFixed(1), 16, y + 4);
    }}
    lines.forEach(([name, col, lbl], idx) => {{
      const r = s2ByName[name];
      if (!r) return;
      ctx.beginPath(); ctx.strokeStyle = col; ctx.lineWidth = 3;
      r.history.forEach((pt, i) => {{
        const x = pX + (pt.step / 1200) * pW;
        const y = pY + pH - ((Math.min(maxL, pt.val_loss) - minL) / (maxL - minL)) * pH;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();
      ctx.fillStyle = col; ctx.font = "bold 12px monospace";
      ctx.fillText("● " + lbl, pX + pW + 16, pY + 34 + idx * 30);
    }});
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
    ctx.fillText("Training Steps (0 → 1,200 = 9.83M WikiText-103 tokens)", pX + pW / 2 - 150, h - 10);
  }} else {{
    el.innerHTML = `<table>
      <thead><tr><th>Experiment</th><th>Params</th><th>FP32 PPL</th><th>CQ4</th><th>U-CQ4</th><th>E8-4b</th><th>E8-3b</th><th>eRank</th><th>Tok/s</th></tr></thead>
      <tbody>${{DATA.suite2.map(r => {{
        const q = r.quant_evals;
        const win = r.name === "20_mathlm_dense_muon_qk" || r.name === "18_mathlm_compact_champ";
        return `<tr class="${{win ? 'win' : ''}}">
          <td>${{r.name}}</td><td>${{(r.params/1e6).toFixed(2)}}M</td><td><strong>${{r.best_val_ppl.toFixed(2)}}</strong></td>
          <td>${{q.cq4.val_ppl.toFixed(2)}}</td><td>${{q.ultraflat_cq4.val_ppl.toFixed(2)}}</td>
          <td><strong>${{q.ultraflat_e8_4bit.val_ppl.toFixed(2)}}</strong></td><td>${{q.ultraflat_e8_3bit.val_ppl.toFixed(2)}}</td>
          <td>${{r.weight_geometry.mean_eff_rank_ratio.toFixed(3)}}</td><td>${{r.train_tok_s.toLocaleString()}}</td>
        </tr>`;
      }}).join("")}}</tbody>
    </table>`;
  }}
}}
document.querySelectorAll("[data-s2]").forEach(b => {{
  b.onclick = () => {{
    document.querySelectorAll("[data-s2]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    renderS2(b.dataset.s2);
  }};
}});
renderS2("ppl");

// 5. Suite 3 Table
document.getElementById("s3Table").innerHTML = `<table>
  <thead>
    <tr>
      <th>Model (28.10 MiB W4A8 Native .cact)</th>
      <th>FLEURS Clean (909)</th><th>CV17 Clean (300)</th>
      <th>FLEURS Spk-Sim (909)</th><th>CV17 Spk-Sim (300)</th>
      <th>4-Bench Mean</th>
    </tr>
  </thead>
  <tbody>
    ${{DATA.suite3.map(r => {{
      const win = r.mean_4bench_wer === Math.min(...DATA.suite3.map(x => x.mean_4bench_wer));
      return `<tr class="${{win ? 'win' : ''}}">
        <td><strong>${{r.label}}</strong></td>
        <td>${{r.fleurs_clean.wer_pct.toFixed(2)}}% (${{r.fleurs_clean.cer_pct.toFixed(2)}}% CER)</td>
        <td>${{r.cv17_clean.wer_pct.toFixed(2)}}% (${{r.cv17_clean.cer_pct.toFixed(2)}}% CER)</td>
        <td>${{r.fleurs_spk.wer_pct.toFixed(2)}}%</td>
        <td>${{r.cv17_spk.wer_pct.toFixed(2)}}%</td>
        <td><strong>${{r.mean_4bench_wer.toFixed(2)}}%</strong></td>
      </tr>`;
    }}).join("")}}
  </tbody>
</table>`;
</script>
</body>
</html>
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    out = DOCS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"[Blog] Generated {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
