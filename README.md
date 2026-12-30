<div align="center">

# PetroAI Studio

### Reproducible Multi-Well Petrophysics, Sonic Log, Permeability & Amaefule (1993) FZI Rock-Type Benchmark

*An audited, pure-NumPy subsurface ML benchmark & interactive web studio built for transparent, editor-ready petroleum geoscience research.*

[![CI](https://github.com/Tirthraval649/petroai-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Tirthraval649/petroai-studio/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-0D9488?style=flat&logo=github)](https://github.com/Tirthraval649/petroai-studio/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](requirements.txt)
[![Engine](https://img.shields.io/badge/ML%20engine-pure%20NumPy-013243?style=flat&logo=numpy&logoColor=white)](#available-models)
[![Dataset](https://img.shields.io/badge/dataset-Equinor%20Volve%20(CC%20BY--NC--SA%204.0)-1D4ED8?style=flat)](https://www.equinor.com/energy/volve-data-sharing)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Tirthraval649/petroai-studio?style=social)](https://github.com/Tirthraval649/petroai-studio/stargazers)
[![Forks](https://img.shields.io/github/forks/Tirthraval649/petroai-studio?style=social)](https://github.com/Tirthraval649/petroai-studio/network/members)

**[Graphical Abstract](#graphical-abstract)** · **[Live Demo & Video](#interactive-demo-video)** · **[Volve Results Gallery](#volve-field-benchmark--norwegian-north-sea-wells-159-19a-159-19_b_t2-159-f-11_a--159-f-1_b)** · **[Quick Start](#getting-started)** · **[Audit & Verification](FORMULA_AUDIT.md)** · **[Cite](#citation)**

</div>

---

## Why PetroAI Studio?

Subsurface machine-learning benchmarks frequently suffer from hidden data leakage, elastic-feature target contamination, unverified unit conversions, and proxy labels presented as geological ground truth. **PetroAI Studio** addresses these gaps directly with a single reproducible codebase:

- **Zero-leakage validation** — Training-well scalers, `GR` P5/P95 baselines, automatic `R_sh`, and `FZI` rock-type cutoffs are strictly isolated from held-out data; in single-well mode, raw DataFrames and core plugs split at 78% depth **before** interpolation or baseline fitting.
- **Strict feature quarantine** — All 8 models predict `DTCO`, `DTSM`, `log₁₀(K)`, and `PRT_REF` solely from the **7 non-elastic logs** (`GR`, `RHOB`, `NPHI`, `log₁₀(RT)`, `VSH`, `PHIT`, `SW`).
- **Implementation-honest benchmarking** — Every model runs in vectorized pure `NumPy` (no `scikit-learn`, `scipy`, or `torch` binaries required) and is named accurately after the exact algorithm implemented.
- **Full transparency on proxy vs. core labels** — Calculated reference rock types (`PRT_REF`) are reported separately from a deterministic shale-only rule and from discrete core-plug `FZI` classes (`72/130 = 55.4%` on `15/9-19_B_T2`).
- **1-command CLI + zero-framework Web Studio** — Reproduce all benchmark tables via `python benchmark.py` or upload your own `.las`, `.csv`, `.xlsx`, `.txt`, or `.tsv` logs in the browser to export Techlog figures, PowerPoint decks (`.pptx`), Word reports (`.docx`), CSV logs, and a complete `.zip` bundle.

---

## Graphical Abstract

<p align="center">
  <img src="docs/graphical_abstract.png" alt="PetroAI Studio Graphical Abstract — 4-Well Volve Field Benchmark" width="100%"/>
</p>

---

## Interactive Demo Video

<p align="center">
  <a href="https://github.com/Tirthraval649/petroai-studio/releases/tag/v1.0.0">
    <img src="docs/demo_preview.gif" alt="PetroAI Studio Animated Web Platform Walkthrough" width="96%"/>
  </a>
</p>

<p align="center">
  <a href="https://github.com/Tirthraval649/petroai-studio/releases/download/v1.0.0/PetroAI_Studio_Demo_Walkthrough.mp4">
    <img src="https://img.shields.io/badge/▶%20Watch%20Full%205%3A13%20HD%20Demo%20MP4-9.9%20MB-DC2626?style=for-the-badge" alt="Watch Full HD Demo Video"/>
  </a>
  &nbsp;
  <a href="https://github.com/Tirthraval649/petroai-studio/releases/download/v1.0.0/PetroAI_Volve_Deliverables_v1.0.0.zip">
    <img src="https://img.shields.io/badge/⬇%20Download%20All%20Volve%20Deliverables%20(ZIP)-48%20MB-1D4ED8?style=for-the-badge" alt="Download Volve Deliverables ZIP"/>
  </a>
  &nbsp;
  <a href="https://github.com/Tirthraval649/petroai-studio/releases/tag/v1.0.0">
    <img src="https://img.shields.io/badge/📊%20PPTX%20%2B%20DOCX%20%2B%20CSVs-Release%20v1.0.0-0D9488?style=for-the-badge" alt="Open Release v1.0.0"/>
  </a>
</p>

> **Video transparency note:** The walkthrough video was recorded on **22 Dec 2026** using the built-in 2-well synthetic CSV snippet (`Well_North_A` / `Well_South_B`) to illustrate the web workflow (data upload, multi-well detection, live compute console, Techlog displays, interactive canvas explorer, and `.pptx` export). It predates the **30 Dec 2026 audit** that renamed the 8 pure-NumPy models, changed `PRT_ACTUAL` to `PRT_REF`, and separated core-plug diagnostics. All **Volve Field** metrics and figures below come directly from the audited `v1.0.0` release.

---

## Volve Field Benchmark — Norwegian North Sea (Wells 15/9-19A, 15/9-19_B_T2, 15/9-F-11_A & 15/9-F-1_B)

Reproduced with:

```bash
python benchmark.py --model all --dataset volve --window 15 --run 1 --out runs/verified_volve_latest --export-figures --dpi 260
```

- **Training Well (`W1`)**: `15/9-19A` (`2,842` samples, `557` core plugs; training FZI cutoffs `[1.209, 2.486, 4.002] µm`)
- **Validation / Model-Selection Well (`W2`)**: `15/9-19_B_T2` (`2,858` samples, `130` matched core plugs)
- **Additional Sonic Evaluation Wells**: `15/9-F-11_A` (`1,153` paired measured sonic samples) and `15/9-F-1_B` (`2,138` paired measured sonic samples)

### 1. Sonic Log Prediction & Physics-Constrained (PIML) Validation

<table>
  <tr>
    <td width="50%"><img src="docs/results/sonic_benchmark_bars.png" alt="Sonic Log 8-Model Benchmark Bars"/></td>
    <td width="50%"><img src="docs/results/sonic_parity_crossplot.png" alt="Sonic Log 1:1 Parity Cross-Plot on 15/9-19_B_T2"/></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/results/sonic_blind_overlay.png" alt="Techlog Sonic Overlay and Residuals on 15/9-19_B_T2"/></td>
    <td width="50%"><img src="docs/results/piml_compliance.png" alt="PIML Gardner and Greenberg-Castagna SI Rock-Physics Compliance"/></td>
  </tr>
</table>

| Well | Purpose | Paired Samples | DTCO R² | DTCO RMSE (µs/ft) | DTSM R² | DTSM RMSE (µs/ft) |
|---|---|---:|---:|---:|---:|---:|
| `15/9-19_B_T2` | Validation / Model Selection | 2,858 | **0.8536** | 5.168 | **0.8795** | 11.538 |
| `15/9-F-1_B` | Additional Well | 2,138 | **0.8061** | 3.985 | **0.8483** | 7.578 |
| `15/9-F-11_A` | Additional Well | 1,153 | **-0.1003** | 10.793 | **0.3961** | 20.224 |

*Selected model:* `MLP (Smoothed Depth Window)`. On `15/9-19_B_T2`, `Physics-Constrained MLP (PIML)` achieves `DTCO R² = 0.8639` and `DTSM R² = 0.7716` with `0.00%` `ν < 0` (confirming post-prediction enforcement of `DTSM ≥ √2·DTCO`). The negative `DTCO R²` on `15/9-F-11_A` highlights cross-well compaction and lithology shifts across fault blocks.

### 2. Core-Calibrated Permeability Prediction (`log₁₀ K`, 130 Core Plugs)

<table>
  <tr>
    <td width="52%"><img src="docs/results/perm_benchmark_bars.png" alt="Permeability log10(K) 8-Model Benchmark"/></td>
    <td width="48%"><img src="docs/results/perm_parity_crossplot.png" alt="Permeability Core vs Predicted Log-Log Cross-Plot"/></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/results/perm_blind_log.png" alt="Techlog Core vs Predicted Permeability Track on 15/9-19_B_T2" width="84%"/></td>
  </tr>
</table>

*Selected model:* `NumPy Random Forest` (`130` matched core plugs on `15/9-19_B_T2`): **`log₁₀(K) R² = 0.0878`**, **`RMSE = 1.113 log₁₀ mD`**, **`MAE = 0.836 log₁₀ mD`**, and **median multiplicative error factor `4.80×`** (confirming weak point-wise wireline-to-core permeability predictability without NMR or borehole-image logs).

### 3. Hydraulic Rock Typing: `PRT_REF` Proxy vs. Discrete Core-Plug `FZI`

<table>
  <tr>
    <td width="46%"><img src="docs/results/prt_confusion_matrix.png" alt="PRT_REF Confusion Matrix with Core-Plug Breakdown"/></td>
    <td width="54%"><img src="docs/results/prt_blind_log.png" alt="11-Track Techlog PRT_REF vs PRT_PRED Display"/></td>
  </tr>
</table>

| Evaluation Comparison on `15/9-19_B_T2` (`NumPy Gradient Boosted Trees`) | Matches | Agreement | Interpretation Caveat |
|---|---:|---:|---|
| Classifier vs. all generated reference classes (`PRT_REF`) | `2,533 / 2,858` | **88.6%** | `83.5%` of rows lie outside the cored interval, where `FZI_REF` depends solely on input `VSH`. |
| Deterministic shale-only `VSH` formula vs. `PRT_REF` | `2,639 / 2,858` | **92.3%** | Exact (`100%`) outside the cored interval by construction. |
| Classifier vs. `PRT_REF` outside core range | `2,275 / 2,387` | **95.3%** | Reflects agreement with the `VSH`-based uncored proxy. |
| Classifier vs. blended `PRT_REF` inside core range | `258 / 471` | **54.8%** | `LOGK_REF` blends `80%` interpolated plug `log₁₀ K` + `20%` proxy. |
| Classifier vs. discrete core-plug `FZI` classes | `72 / 130` | **55.4%** | Computed directly from measured plug `CORE_K` and `CORE_PHI` at `130` plug depths. |

### 4. Explainable AI (`NumPy Gradient Boosted Trees` SHAP)

<table>
  <tr>
    <td width="54%"><img src="docs/results/shap_beeswarm_4targets.png" alt="4-Target Boosted Trees SHAP Beeswarm"/></td>
    <td width="46%"><img src="docs/results/shap_global_bars.png" alt="Global Mean Absolute SHAP Feature Importance"/></td>
  </tr>
</table>

### 5. Complete 4-Well QC, Petrophysics, EDA & Additional Well Propagation

<details>
<summary><b>Click to expand all 14 additional Volve Field plots (Wells 15/9-19A, 15/9-19_B_T2, 15/9-F-11_A & 15/9-F-1_B)</b></summary>

#### Basic Wireline Log QC (4 Wells)
<table>
  <tr>
    <td width="50%"><img src="docs/results/well_qc_W1.png" alt="Well QC 15/9-19A"/></td>
    <td width="50%"><img src="docs/results/well_qc_W2.png" alt="Well QC 15/9-19_B_T2"/></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/results/well_qc_W3.png" alt="Well QC 15/9-F-11_A"/></td>
    <td width="50%"><img src="docs/results/well_qc_W4.png" alt="Well QC 15/9-F-1_B"/></td>
  </tr>
</table>

#### 10-Track Petrophysical Evaluation & FZI Rock Typing (4 Wells)
<table>
  <tr>
    <td width="50%"><img src="docs/results/petrophysics_interp_W1.png" alt="Petrophysics 15/9-19A"/></td>
    <td width="50%"><img src="docs/results/petrophysics_interp_W2.png" alt="Petrophysics 15/9-19_B_T2"/></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/results/petrophysics_interp_W3.png" alt="Petrophysics 15/9-F-11_A"/></td>
    <td width="50%"><img src="docs/results/petrophysics_interp_W4.png" alt="Petrophysics 15/9-F-1_B"/></td>
  </tr>
</table>

#### Exploratory Data Analysis (`15/9-19A`: FZI Histogram, 11×11 Heatmap & 9×9 Cross-Plot Matrix)
<table>
  <tr>
    <td width="50%"><img src="docs/results/fzi_histogram.png" alt="FZI_PRED Histogram and CDF"/></td>
    <td width="50%"><img src="docs/results/correlation_heatmap.png" alt="11x11 Pearson Correlation Heatmap"/></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/results/crossplot_matrix.png" alt="9x9 Multi-Log Pairwise Cross-Plot Matrix" width="84%"/></td>
  </tr>
</table>

#### Additional Well AI Property Propagation (`15/9-F-11_A` & `15/9-F-1_B`)
<table>
  <tr>
    <td width="50%"><img src="docs/results/propagation_W3.png" alt="AI Propagation 15/9-F-11_A"/></td>
    <td width="50%"><img src="docs/results/propagation_W4.png" alt="AI Propagation 15/9-F-1_B"/></td>
  </tr>
</table>

</details>

---

## Full 8-Model Validation Table (`15/9-19_B_T2`, Window `L = 15`, Run `#1`)

| CLI Tag | Model | DTCO R² | DTSM R² | `ν < 0` (%) | `log₁₀(K)` R² | Median Factor | `PRT_REF` Acc (%) | Core-Plug Acc (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gbt` | `NumPy Gradient Boosted Trees` | 0.8434 | 0.8467 | 0.00 | 0.0589 | 4.09× | **88.6** | **55.4** |
| `rf` | `NumPy Random Forest` | 0.8427 | 0.8734 | 0.00 | **0.0878** | 4.80× | 87.2 | 50.8 |
| `exp_win_mlp` | `MLP (Bidirectional Exp. Window)` | 0.8351 | 0.8568 | 0.00 | -0.1223 | 5.00× | 76.8 | 45.4 |
| `attn_win_mlp` | `MLP (Dot-Product Attention Window)` | 0.8292 | 0.8132 | 0.00 | -0.0126 | 4.50× | 78.4 | 46.2 |
| `multitask_mlp` | `Multi-Task MLP (Attention Window)` | 0.8232 | 0.6817 | 0.00 | -0.1221 | 5.04× | 76.6 | 44.6 |
| `smooth_win_mlp` | `MLP (Smoothed Depth Window)` | 0.8536 | **0.8795** | 0.00 | -0.0694 | 4.10× | 78.8 | 47.7 |
| `multiscale_mlp` | `MLP (Multi-Scale Rolling Filter)` | 0.8173 | 0.8344 | 0.00 | -0.0971 | 6.14× | 80.7 | 44.6 |
| `piml_mlp` | `Physics-Constrained MLP (PIML)` | **0.8639** | 0.7716 | 0.00 | 0.0175 | 4.72× | 79.6 | 50.0 |

*Note:* Because `15/9-19_B_T2` is used to pick the top configuration per target, reserve an independent cored and logged well to estimate final post-selection generalization.

---

## Getting Started

```bash
git clone https://github.com/Tirthraval649/petroai-studio.git
cd petroai-studio
pip install -r requirements.txt
```

### Run the Reproducible CLI Benchmark

```bash
# Full 8-model Equinor Volve benchmark (prints tables matching the figures above)
python benchmark.py --model all --dataset volve --window 15 --run 1

# Single-model quick run (also runs in GitHub Actions CI)
python benchmark.py --model gbt --dataset volve --window 15 --run 1

# Export figures, PPTX, DOCX, CSV logs, and ZIP on Volve or any custom folder
python benchmark.py --model all --dataset volve --out runs/volve_cli --export-figures --dpi 260
python benchmark.py --model all --dataset path/to/your_logs --out runs/custom_cli
```

### Launch the Interactive Web Studio

```bash
python app.py --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050` (or double-click `Launch_PetroAI_Platform.bat` on Windows) to drag-and-drop `.las`, `.csv`, `.xlsx`, `.txt`, or `.tsv` files, paste spreadsheet rows, choose how many wells (`1 .. N`) to compute, and download full deliverable bundles.

### Run Automated Verification Suites

```bash
python test_formula_audit.py   # 31 unit, unit-conversion, split-isolation, and parser tests
python test_platform_e2e.py    # 5-stage HTTP upload, Volve run, FZI round-trip & export tests
```

---

## Available Models

All 8 models train strictly on the 7 non-elastic inputs (`GR`, `RHOB`, `NPHI`, `log₁₀(RT)`, `VSH`, `PHIT`, `SW`), standardized using training-well statistics only:

- **`gbt` — `NumPy Gradient Boosted Trees`**: 2nd-order L2-regularized gradient boosted quantile decision trees (`max_depth=4–5`, `lr=0.08–0.10`). Also powers the interventional Monte-Carlo SHAP analysis across all 4 targets.
- **`rf` — `NumPy Random Forest`**: Bootstrap-aggregated unshrunk CART variance-reduction trees (`36–42` trees, `max_depth=8–9`).
- **`exp_win_mlp` — `MLP (Bidirectional Exp. Window)`**: 2-layer leaky-ReLU Adam MLP (`72–36`) on forward/backward exponentially weighted depth windows (`L = 15`).
- **`attn_win_mlp` — `MLP (Dot-Product Attention Window)`**: 2-layer Adam MLP (`72–36` reg / `80–40` cls) on scaled dot-product similarity and contrast context vectors (`L = 15`).
- **`multitask_mlp` — `Multi-Task MLP (Attention Window)`**: Shared `80–48` Adam MLP predicting `DTCO`, `DTSM`, `log₁₀(K)`, and 4 `PRT_REF` logits jointly.
- **`smooth_win_mlp` — `MLP (Smoothed Depth Window)`**: `56–28` Adam MLP on `[0.25, 0.50, 0.25]` binomial depth smoothing plus upper/lower bed averages.
- **`multiscale_mlp` — `MLP (Multi-Scale Rolling Filter)`**: `48–24` Adam MLP on 3- and 5-sample rolling means, rolling std, and local vertical gradient.
- **`piml_mlp` — `Physics-Constrained MLP (PIML)`**: `64–32` smoothed-window MLP augmented with training-calibrated SI Gardner (`ρb = a Vp^0.25`) and Voigt–Reuss–Hill Greenberg–Castagna slowness priors, followed by post-prediction projection `DTSM ← max(DTSM, √2·DTCO)` (`ν_dyn ≥ 0`).

---

## Governing Petrophysical & Rock-Physics Equations

See [FORMULA_AUDIT.md](FORMULA_AUDIT.md) for the complete equation-by-equation audit, unit-conversion verification across the 5 metric LAS wells (`sample data/`), and textbook PDF page citations:

1. **Shale Volume (`VSH`)** — *Rider (2000), Ch. 7, PDF p. 87, Eqs. 1–3* (linear, Larionov pre-Tertiary & Tertiary)
2. **Porosity (`PHIT`, `PHIE`)** — *Schlumberger, Ch. 5–6, PDF pp. 57 Eq. 5-7b, 74–75* (density + Gaymard–Poupon quick-look crossover RMS)
3. **Water Saturation (`SW`)** — *Dandekar, Ch. 5, PDF pp. 87–89; Schlumberger, Ch. 8, PDF p. 137 Eq. 8-33* (Archie & generalized Modified Simandoux)
4. **Hydraulic Flow Units (`FZI`)** — *Amaefule et al. (1993, SPE 26436); Dandekar, Ch. 4, PDF p. 71 Eq. 4.53* (`RQI = 0.0314 √(k/φ)`, exact inverse `k = (FZI/0.0314)² φ³/(1−φ)²`)
5. **SI Rock-Physics & Elastodynamic Bounds** — *Zoback (2007/2010), Ch. 3, pp. 61–69; Gardner et al. (1974); Greenberg & Castagna (1992)* (`V = 304,800 / DT`, `DTSM ≥ √2·DTCO`)

---

## Repository Structure

```text
.
├── .github/
│   ├── workflows/ci.yml        # GitHub Actions CI (Python 3.11 & 3.12: compile, 31 tests, Volve smoke)
│   ├── ISSUE_TEMPLATE/         # Structured bug report & new model/dataset proposal templates
│   └── PULL_REQUEST_TEMPLATE.md
├── docs/
│   ├── graphical_abstract.png  # 4-stage visual summary of the Volve benchmark
│   ├── demo_preview.gif        # Cropped animated preview of the web platform
│   └── results/                # 24 optimized 1600px Volve benchmark & Techlog figures
├── engine/
│   ├── data_parser.py          # Multi-well LAS/CSV/XLSX parser, unit normalizer & duplicate/core guards
│   ├── petrophysics_models.py  # Petrophysics, FZI rock typing, 8 NumPy models & GBT SHAP
│   ├── figure_generator.py     # Techlog multi-track plots, benchmarks & graphical abstract
│   └── report_exporter.py      # Automated CSV, PowerPoint (.pptx), Word (.docx) & ZIP exporter
├── static/                     # Zero-framework Light/Dark/Auto web UI & HTML5 Canvas explorer
├── volve_demo/                 # Equinor Volve 4-well LAS + Core_data + Formation_Tops
├── sample data/                # 5 metric LAS wells (04-07 .. 06-07)
├── app.py                      # ThreadingHTTPServer REST & SPA server
├── benchmark.py                # Reproducible CLI benchmark runner
├── CITATION.cff                # Native GitHub "Cite this repository" metadata
├── CONTRIBUTING.md             # Contributor guide & scientific reporting standards
├── FORMULA_AUDIT.md            # Complete equation, unit, leakage & Volve verification audit
├── test_formula_audit.py       # 31 unit & regression tests
└── test_platform_e2e.py        # 5-stage end-to-end HTTP verification suite
```

---

## Citation

### Authors
1. Tirth Rakeshkumar Raval
2. Dr Vivek Ramalingam
3. Anish Krishnapillai

Use the **"Cite this repository"** button in the GitHub sidebar (powered by [CITATION.cff](CITATION.cff)) or copy:

```bibtex
@software{raval2026petroai,
  author       = {Tirth Rakeshkumar Raval and Dr Vivek Ramalingam and Anish Krishnapillai},
  title        = {PetroAI Studio: Reproducible Multi-Well Petrophysics, Sonic Log, Permeability, and FZI Hydraulic Rock-Type Benchmark},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/Tirthraval649/petroai-studio},
  license      = {MIT}
}
```

## Contributing & Community

Found a petrophysical edge case, want to test another public field dataset, or want to add a true recurrent/attention architecture? See [CONTRIBUTING.md](CONTRIBUTING.md) and open an issue or pull request. If this benchmark helps your research or workflow, consider giving the repository a **Star** so other petrophysicists and editors can find it.

## License & Data Attribution

Source code is released under the [MIT License](LICENSE). Bundled demo well logs and core data are sourced from the public **Equinor Volve Data Village** (Equinor, 2018; CC BY-NC-SA 4.0).
