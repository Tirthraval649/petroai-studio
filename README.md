# PetroAI Studio: Multi-Well Sonic Log, Permeability, and Hydraulic Rock-Type Benchmark

<p align="center">
  <img src="docs/graphical_abstract.png" alt="PetroAI Studio Multi-Well Reservoir Characterization Graphical Abstract" width="940"/>
</p>

## Overview

**PetroAI Studio** is a reproducible Python benchmark and full-stack web platform for multi-well petrophysical evaluation and subsurface property prediction from standard non-elastic wireline logs (`GR`, `RHOB`, `NPHI`, `log10(RT)`, `VSH`, `PHIT`, `SW`). Inspired by modular well-log benchmark repositories such as [uai-ufmg/well-log-lithology-classification](https://github.com/uai-ufmg/well-log-lithology-classification), this repository provides:

1. **A Reproducible CLI Benchmark (`benchmark.py`)** evaluating 8 pure-NumPy tree-ensemble, depth-window MLP, and physics-constrained models across **Compressional & Shear Sonic Logs (`DTCO`, `DTSM`)**, **Core-Calibrated Permeability (`log10 K`)**, and **Amaefule (1993) Hydraulic Flow Unit Rock Types (`PRT_REF 1–4` and discrete core-plug `FZI` classes)**.
2. **An Interactive Zero-Framework Web Studio (`app.py`)** supporting multi-file `.las`, `.csv`, `.xlsx`, `.txt`, and `.tsv` uploads (plus direct clipboard paste), automatic well-count detection, configurable multi-well or chronological single-well (`78% / 22%`) splits, publication-grade Techlog displays, `NumPy Gradient Boosted Trees` SHAP explainability, HTML5 Canvas log/cross-plot exploration, and 1-click `.pptx`, `.docx`, `.csv`, and `.zip` deliverables.
3. **Audited Petrophysical & Rock-Physics Formulations ([FORMULA_AUDIT.md](FORMULA_AUDIT.md))** verified against authoritative formation-evaluation and geomechanics textbooks, with strict quarantine of derived elastic moduli during sonic synthesis and strict isolation of held-out intervals before curve interpolation or baseline estimation.

---

## Repository Structure

```text
.
├── app.py                      # ThreadingHTTPServer web application & REST API
├── benchmark.py                # Reproducible CLI benchmark runner (--model, --dataset, --window, --run)
├── requirements.txt            # Python package dependencies (WDAC-safe pure-NumPy ML engine)
├── FORMULA_AUDIT.md            # Unit-conversion, equation, leakage, and Volve validation audit
├── Launch_PetroAI_Platform.bat # 1-click Windows launcher for the web studio
├── test_formula_audit.py       # 31 numerical, unit, split-isolation, and parser validation tests
├── test_platform_e2e.py        # 5-stage end-to-end HTTP, CSV round-trip, and Volve export suite
├── docs/
│   └── graphical_abstract.png  # Generated 4-well Volve benchmark graphical abstract
├── engine/
│   ├── data_parser.py          # Multi-well LAS/CSV/XLSX parser, unit normalizer & duplicate/core validator
│   ├── petrophysics_models.py  # Deterministic petrophysics, FZI rock typing, 8 NumPy models & GBT SHAP
│   ├── figure_generator.py     # Techlog multi-track plots, parity/benchmark charts & graphical abstract
│   └── report_exporter.py      # Automated CSV, PowerPoint (.pptx), Word (.docx) & ZIP exporter
├── static/
│   ├── index.html              # Responsive Light/Dark/Auto single-page web interface
│   ├── css/styles.css          # Scientific UI design tokens & responsive layout
│   └── js/main.js              # Multi-well configurator, async job poller & HTML5 Canvas explorer
├── volve_demo/                 # Bundled 4-well Equinor Volve North Sea LAS + Core_data + Formation_Tops
└── sample data/                # 5 metric LAS wells (04-07 .. 06-07) testing kg/m³ and µs/m conversions
```

---

## Getting Started

### 1. Install Dependencies

Python 3.10+ is recommended. All machine-learning models run in vectorized pure `NumPy` without requiring `scikit-learn`, `scipy`, or `torch` native extensions:

```bash
pip install -r requirements.txt
```

### 2. Run the Command-Line Benchmark (`benchmark.py`)

Evaluate all 8 models (or a single model tag) from the terminal:

```bash
# Run all 8 models on the 4-well Equinor Volve North Sea benchmark (window L=15, run #1)
python benchmark.py --model all --dataset volve --window 15 --run 1

# Run a single model (e.g., NumPy Gradient Boosted Trees or Dot-Product Attention Window MLP)
python benchmark.py --model gbt --dataset volve --window 15 --run 1
python benchmark.py --model attn_win_mlp --dataset volve --window 15 --run 1

# Benchmark the 5 metric LAS wells in sample data/ or a custom directory and save outputs + figures
python benchmark.py --model all --dataset sample --out runs/sample_cli
python benchmark.py --model all --dataset volve --out runs/volve_cli --export-figures
```

### 3. Launch the Interactive Web Studio (`app.py`)

```bash
python app.py --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050` in your browser (or double-click `Launch_PetroAI_Platform.bat` on Windows) to upload custom `.las`, `.csv`, `.xlsx`, `.txt`, or `.tsv` files, inspect matched core tables, select how many wells to compute (`1 .. N`), and download full figure/report bundles.

### 4. Run Automated Verification Suites

```bash
python test_formula_audit.py
python test_platform_e2e.py
```

---

## Available Models

All models use strictly the **7 non-elastic base features** (`GR`, `RHOB`, `NPHI`, `log10(RT)`, `VSH`, `PHIT`, `SW`) standardized strictly on training-well statistics. Because native deep-learning DLLs are often restricted on locked-down workstations, every model name below transparently describes its exact pure-NumPy implementation:

| CLI `--model` Tag | Model Family | Display Name | Mathematical / Architectural Implementation |
|---|---|---|---|
| `gbt` | Tree Ensembles (NumPy) | `NumPy Gradient Boosted Trees` | 2nd-order Newton L2-regularized gradient boosted quantile decision trees (`lr=0.08–0.10`, `max_depth=4–5`); also supplies interventional Monte-Carlo SHAP attributions across all 4 targets. |
| `rf` | Tree Ensembles (NumPy) | `NumPy Random Forest` | Bootstrap-aggregated unshrunk CART variance-reduction trees (`36–42` trees, `max_depth=8–9`, random feature subsampling). |
| `exp_win_mlp` | Depth-Window MLPs (NumPy) | `MLP (Bidirectional Exp. Window)` | 2-hidden-layer (`72–36`) leaky-ReLU Adam MLP fed by point-wise logs plus forward (shallow-to-deep) and backward (deep-to-shallow) exponentially weighted depth-window summaries (`L = 15`). |
| `attn_win_mlp` | Depth-Window MLPs (NumPy) | `MLP (Dot-Product Attention Window)` | 2-hidden-layer (`72–36` reg / `80–40` cls) Adam MLP fed by fixed scaled dot-product similarity and contrast context vectors around the center depth sample (`L = 15`). |
| `multitask_mlp` | Depth-Window MLPs (NumPy) | `Multi-Task MLP (Attention Window)` | Shared `80–48` Adam MLP predicting `DTCO`, `DTSM`, `log10(K)`, and 4 `PRT_REF` class logits jointly from the attention-window representation. |
| `smooth_win_mlp` | Depth-Window MLPs (NumPy) | `MLP (Smoothed Depth Window)` | `56–28` Adam MLP fed by `[0.25, 0.50, 0.25]` local depth smoothing concatenated with upper and lower bed means (`L = 15`). |
| `multiscale_mlp` | Depth-Window MLPs (NumPy) | `MLP (Multi-Scale Rolling Filter)` | `48–24` Adam MLP fed by 3-sample and 5-sample rolling means, 5-sample rolling standard deviation, and local vertical gradient. |
| `piml_mlp` | Physics-Constrained (PIML) | `Physics-Constrained MLP (PIML)` | `64–32` smoothed-window Adam MLP augmented with training-calibrated SI Gardner (`ρb = a Vp^0.25`) and Voigt–Reuss–Hill Greenberg–Castagna slowness priors, followed by an exact post-prediction projection `DTSM ← max(DTSM, √2 DTCO)` (`ν_dyn ≥ 0`). |

---

## Governing Petrophysical & Rock-Physics Equations

1. **Shale Volume (`VSH`)** — *Rider, The Geological Interpretation of Well Logs (2nd ed., 2000, Ch. 7, p. 78 / PDF p. 87, Eqs. 1–3)*:
   - Gamma-ray index: `I_GR = clip((GR - GR_P5) / (GR_P95 - GR_P5), 0, 1)` (endpoints fitted strictly on training data in single-well splits).
   - Consolidated pre-Tertiary Larionov (1969): `V_sh = 0.33 * (2^(2 * I_GR) - 1)`; unconsolidated Tertiary: `V_sh = 0.083 * (2^(3.7 * I_GR) - 1)`; linear: `V_sh = I_GR`.
2. **Porosity (`PHIT`, `PHIE`)** — *Schlumberger, Log Interpretation Principles/Applications (Ch. 5–6, PDF pp. 57 Eq. 5-7b, 74–75)*:
   - Density porosity: `phi_D = (rho_ma - rho_b) / (rho_ma - rho_f)`.
   - Quick-look neutron–density combination: `sqrt((phi_D^2 + phi_N^2) / 2)` in crossover intervals (`phi_N < phi_D`) and `(phi_D + phi_N) / 2` otherwise. Flow calculations use `PHIE` when available and flag `PHIT` as a proxy when `PHIE` is absent.
3. **Water Saturation (`SW`)** — *Dandekar, Petroleum Reservoir Rock and Fluid Properties (Ch. 5, PDF pp. 87–89); Schlumberger (Ch. 8, PDF p. 137 Eq. 8-33)*:
   - Clean-sand Archie (1942): `S_w = ((a * R_w) / (phi^m * R_t))^(1/n)`.
   - Shaly-sand Modified Simandoux: `1 / R_t = (phi^m * S_w^n) / (a * R_w * (1 - V_sh)) + (V_sh * S_w) / R_sh`.
4. **Amaefule et al. (1993, SPE 26436) Hydraulic Flow Units & Carman–Kozeny Inverse** — *Dandekar (Ch. 4, PDF p. 71 Eq. 4.53)*:
   - `RQI (µm) = 0.0314 * sqrt(k_mD / phi)`, `phi_z = phi / (1 - phi)`, `FZI (µm) = RQI / phi_z`.
   - Exact inverse: `k (mD) = (FZI / 0.0314)^2 * phi^3 / (1 - phi)^2`.
5. **SI Rock-Physics Priors & Elastodynamic Stability** — *Zoback, Reservoir Geomechanics (2007/2010, Ch. 3, pp. 61–69); Schlumberger (Ch. 5 Eqs. 5-1a & 5-4, Ch. 13 Table 13-1); Gardner et al. (1974); Greenberg & Castagna (1992)*:
   - Exact slowness-to-velocity conversion: `V (m/s) = 304,800 / DT (µs/ft)` (`1 ft = 0.3048 m`).
   - Non-negative dynamic Poisson's ratio (`nu_dyn = (Vp^2 - 2 Vs^2) / [2 (Vp^2 - Vs^2)] >= 0`) requires `Vp >= sqrt(2) * Vs`, i.e., `DTSM >= sqrt(2) * DTCO`.

---

## Evaluation Metrics

- **Sonic Log Regression (`DTCO`, `DTSM`, scored strictly on measured samples where present)**:
  - Coefficient of determination (`R²`), Root Mean Squared Error (`RMSE`, `µs/ft`), Mean Absolute Error (`MAE`, `µs/ft`), velocity-reversal rate (`Vs >= Vp`, `%`), and negative-Poisson-ratio rate (`nu_dyn < 0`, `%`).
- **Permeability Regression (`log10 K`, scored strictly on depth-matched core plugs within `0.50 m` when `>= 8` plugs exist)**:
  - `R²` on `log10(K in mD)`, `RMSE` (`log10 mD`), `MAE` (`log10 mD`), and **Median Multiplicative Error Factor** (`10^median(|log10 K_meas - log10 K_pred|)`, the median ratio of larger-to-smaller permeability).
- **Hydraulic Rock-Type Classification (`PRT 1–4`)**:
  - Overall Accuracy (`%`), Weighted `F1` (`%`), Macro Precision / Recall / `F1` (`%`), and Cohen's Kappa (`κ`) against calculated reference classes (`PRT_REF`), paired with **separate diagnostic breakdowns** against: (a) a deterministic shale-only `VSH` formula, (b) uncored vs. cored intervals, and (c) classes computed directly from discrete core-plug permeability and porosity measurements (`Core-Plug FZI Acc %`).

---

## Reproducible Equinor Volve Field Benchmark Results & Validation Caveats

Running `python benchmark.py --model all --dataset volve --window 15 --run 1` trains on **15/9-19A** (`2,842` samples, `557` core plugs; training FZI cutoffs `[1.209, 2.486, 4.002] µm`), selects the top model configuration on **15/9-19_B_T2** (`2,858` samples, `130` valid core plugs), and evaluates multi-well sonic generalization on **15/9-F-11_A** (`1,153` paired sonic samples) and **15/9-F-1_B** (`2,138` paired sonic samples).

### 1. Multi-Well Sonic Performance (Selected Model: `MLP (Smoothed Depth Window)`)

| Well | Purpose | Paired Measured Samples | DTCO R² | DTCO RMSE (µs/ft) | DTSM R² | DTSM RMSE (µs/ft) |
|---|---|---:|---:|---:|---:|---:|
| `15/9-19_B_T2` | Validation / Model Selection | 2,858 | **0.8536** | 5.168 | **0.8795** | 11.538 |
| `15/9-F-11_A` | Additional Well | 1,153 | **-0.1003** | 10.793 | **0.3961** | 20.224 |
| `15/9-F-1_B` | Additional Well | 2,138 | **0.8061** | 3.985 | **0.8483** | 7.578 |

*Validation note:* While sonic transfer to `15/9-F-1_B` remains strong, `DTCO R²` drops to `-0.1003` on `15/9-F-11_A` (a larger squared error than predicting that well's measured mean), highlighting local compaction/mineralogy shift across fault blocks. `Physics-Constrained MLP (PIML)` achieves the highest compressional score on `15/9-19_B_T2` (`DTCO R² = 0.8639`, `DTSM R² = 0.7716`) with `0.00%` `ν < 0` (confirming enforcement of its post-prediction `DTSM ≥ √2 DTCO` projection).

### 2. Core-Plug Permeability & Reference vs. Core-Plug Rock Types on `15/9-19_B_T2`

- **Permeability (`130` matched core plugs)**: `NumPy Random Forest` achieves the highest validation `log10(K)` `R² = 0.0878` with `RMSE = 1.113 log10 mD` and a **median multiplicative error factor of `4.80×`** (confirming weak point-wise wireline-to-core permeability predictability without NMR or image logs; reserve an independent cored well for post-selection evaluation).
- **Rock-Type Diagnostic Breakdown (Selected Model: `NumPy Gradient Boosted Trees`)**:

| Evaluation Comparison on `15/9-19_B_T2` | Matches | Agreement | Interpretation Caveat |
|---|---:|---:|---|
| Classifier vs. all generated reference classes (`PRT_REF`) | `2,533 / 2,858` | **88.6%** | Dominated (`83.5%`) by uncored interval where `FZI_REF` is a deterministic function of input `VSH`. |
| Deterministic shale-only `VSH` formula vs. `PRT_REF` | `2,639 / 2,858` | **92.3%** | `100%` exact outside the cored interval by construction. |
| Classifier vs. `PRT_REF` outside core range | `2,275 / 2,387` | **95.3%** | Reflects agreement with the `VSH`-derived proxy. |
| Classifier vs. blended `PRT_REF` inside core range | `258 / 471` | **54.8%** | `LOGK_REF` blends `80%` interpolated core `log10 K` + `20%` proxy. |
| Classifier vs. discrete core-plug `FZI` classes | `72 / 130` | **55.4%** | Classes computed directly from measured plug `CORE_K` and `CORE_PHI` at `130` plug depths. |

---

## Extending the Benchmark

To add a custom model to both `benchmark.py` and the interactive web studio:

1. Register a `(cli_tag, family_label, display_name)` tuple in `MODEL_SPECS` inside `engine/petrophysics_models.py`.
2. Fit your regressor/classifier on the standardized training matrix `seq_tr[...]` (using `tr_sub_co` / `tr_sub_sm` / `tr_sub_sonic` for measured sonic targets) and register prediction callables in `trained_sonic`, `trained_perm`, and `trained_prt`.
3. Run `python benchmark.py --model <cli_tag> --dataset volve` and `python test_formula_audit.py` to verify unit, physical-constraint, and split-isolation compliance.

---

## License

Released under the [MIT License](LICENSE). Bundled Equinor Volve demo logs are derived from the open [Equinor Volve Data Village](https://www.equinor.com/energy/volve-data-sharing) dataset.
