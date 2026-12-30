# PetroAI Studio formula and validation audit

This audit covers the calculation path from LAS and tabular imports through petrophysics, rock-physics priors, pure-NumPy benchmarks, plots, and exported reports. Textbook page citations use one-based PDF page numbers unless marked `printed p.`.

## Effect on the bundled metric LAS wells (`sample data/`)

Values below are medians over the default active intervals, in percent, using Archie (`a = 1`, `m = n = 2`, `Rw = 0.05 Ω·m`, `ρma = 2.65 g/cm³`, `ρf = 1.00 g/cm³`). They verify unit and equation fixes rather than field-specific calibration.

| Well | Zone samples | Previous PHIT (%) | Corrected PHIT (%) | Previous Sw (%) | Corrected Sw (%) |
|---|---:|---:|---:|---:|---:|
| 04-07 | 376 | 28.60 | 18.39 | 21.45 | 34.04 |
| 04-17 | 336 | 29.09 | 19.04 | 21.59 | 33.22 |
| 05-07 | 381 | 28.97 | 18.32 | 20.68 | 32.70 |
| 05-17 | 426 | 28.18 | 17.74 | 22.48 | 35.87 |
| 06-07 | 341 | 28.78 | 17.60 | 20.89 | 34.53 |

On well `05-07` (`635–711 m`, 381 depth rows), bulk density converts from `kg/m³` to a median of `2.52508 g/cm³`. Converting the **371 measured `DT` readings** from `µs/m` to `µs/ft` gives a measured median of **`88.295 µs/ft`** (and `88.185 µs/ft` across all 381 rows after linearly filling the 10 unlogged rows at the base of the interval).

## Data hygiene and split isolation

- **Units.** Supply LAS curve units or a secondary units row below CSV/XLSX headings. Internal calculation units are `g/cm³`, `µs/ft`, `inches`, `Ω·m`, `mD`, and fractions (`V/V`). Metric density (`kg/m³`) divides by `1,000`; `µs/m` multiplies by `0.3048`; `mm` divides by `25.4` (`cm` by `2.54`); darcies multiply by `1,000` (`µm²` by `1000 / 0.9869233`; `m²` divides by `9.869233e-16`, Dandekar Ch. 4). Core plug depth matching uses a `0.50 m` (`1.64042 ft`) tolerance. Legacy binary `.xls` files are rejected explicitly; use `.xlsx` or `.csv`.
- **Well identity and core matching.** Duplicate wireline wells (matching normalized well names or identical depth-and-curve SHA-256 fingerprints) are rejected so identical records cannot split across training and validation. Conflicting or unmatched external core and formation-top files raise explicit validation errors instead of overwriting matched wells, and the matched `core_source` file is shown on each well card before computation.
- **Single-well 78% / 22% chronological split.** Raw DataFrames and core plug tables are partitioned at the `78%` depth index **before** curve interpolation, `GR` P5/P95 endpoint estimation, or automatic `Rsh` estimation. Non-measured sonic gap rows (`~DTCO_MEASURED`, `~DTSM_MEASURED`) are excluded from supervised sonic training whenever measured sonic logs exist.

## Equations checked

| Calculation | Implementation and textbook reference |
|---|---|
| Shale volume (`VSH`) | `I_GR = clip((GR − GR_P5) / (GR_P95 − GR_P5), 0, 1)`. Supports linear (`I_GR`), Larionov pre-Tertiary (`0.33 (2^(2 I_GR) − 1)`), and Larionov Tertiary (`0.083 (2^(3.7 I_GR) − 1)`). Rider, *The Geological Interpretation of Well Logs* (2nd ed., 2000), Ch. 7, PDF p. 87, Eqs. 1–3. |
| Porosity (`PHIT`, `PHIE`) | Density porosity `φD = (ρma − ρb) / (ρma − ρf)`. With neutron log `φN`, crossover (`φN < φD`) uses the Gaymard–Poupon RMS `√((φD² + φN²) / 2)` as a quick-look estimate and other depths use `(φD + φN) / 2`. Flow calculations use `PHIE` when supplied and identify `PHIT` as a proxy otherwise. Schlumberger, *Log Interpretation Principles/Applications*, Ch. 5, PDF p. 57, Eq. 5-7b, and Ch. 6, PDF pp. 74–75. |
| Water saturation (`SW`) | Archie: `Sw = [a Rw / (φᵐ Rt)]^(1/n)`. Modified Simandoux: `1/Rt = φᵐ Swⁿ / [a Rw (1 − Vsh)] + Vsh Sw / Rsh` (rationalized quadratic root at `n = 2`, monotonic bisection for general `n > 0`, reducing to Archie at `Vsh = 0` and assuming `Sw = 1` at `Vsh = 1` when no `SW` log is supplied). Dandekar, *Petroleum Reservoir Rock and Fluid Properties*, Ch. 5, PDF pp. 87–89; Schlumberger, Ch. 8, PDF p. 137, Eq. 8-33. |
| Sonic & rock-physics priors | `Vp (m/s) = 304,800 / DTCO (µs/ft)`. Synthetic `DTCO` (used only when measured `DTCO` is absent) blends volumetrically closed 3-component Wyllie and inverse Raymer–Hunt–Gardner (`C = 0.67` over `φ ≤ 0.37`, linear transition to `189 µs/ft` fluid slowness for `φ > 0.37`; Schlumberger Ch. 5, PDF pp. 51–53, Eqs. 5-1a & 5-4). Brine-saturated shear velocity uses the Voigt–Reuss–Hill Greenberg & Castagna (1992) sand/shale mix (constituent `Vs` floored at `100 m/s`). `Physics-Constrained MLP (PIML)` fits Gardner's coefficient on measured training sonic data (`[0.22, 0.38]`) and applies a post-prediction projection `DTSM ← max(DTSM, √2 DTCO)` (`ν_dyn ≥ 0`), so `0.00%` `ν < 0` verifies constraint enforcement. Zoback, *Reservoir Geomechanics* (2007/2010), Ch. 3, printed pp. 61–69. |
| Hydraulic flow units (`FZI`) | `RQI = 0.0314 √(k / φ)`, `φz = φ / (1 − φ)`, `FZI (µm) = RQI / φz`, and exact inverse `k (mD) = (FZI / 0.0314)² φ³ / (1 − φ)²` (`1 / 0.0314² = 1014.24`). Amaefule et al. (1993, SPE 26436); Dandekar, Ch. 4, PDF p. 71, Eq. 4.53. |

## Reference rock types (`PRT_REF`) vs. discrete core-plug measurements

- `PRT_REF` (tracks, confusion matrix, and exported CSVs) classifies `FZI_REF` using training-well FZI cutoffs (`[1.209, 2.486, 4.002] µm` on Volve `15/9-19A`), ignoring any uploaded LAS facies curve (`PRT_CODE`).
- Outside the cored interval (`2,387 / 2,858 = 83.5%` of validation well `15/9-19_B_T2`), `FZI_REF` follows the uncored proxy `4.65 × (1 − min(VSH, 0.96))^1.30 µm`, where `VSH` is also a classifier input. Inside the cored interval (`471` rows), `LOGK_REF` blends `80%` interpolated plug `log10(CORE_K)` with `20%` proxy `log10(k)`.
- Consequently, `benchmark.py`, the web UI, `Benchmark_RockType_Diagnostics.csv`, and the DOCX/PPTX exports report all five comparisons separately on `15/9-19_B_T2`:
  1. Selected classifier vs. all `PRT_REF` rows: `2,533 / 2,858` (`88.6%`)
  2. Shale-only `VSH` formula vs. `PRT_REF`: `2,639 / 2,858` (`92.3%`)
  3. Selected classifier vs. `PRT_REF` outside core range: `2,275 / 2,387` (`95.3%`)
  4. Selected classifier vs. blended `PRT_REF` inside core range: `258 / 471` (`54.8%`)
  5. Selected classifier vs. discrete core-plug `FZI` classes (computed directly from `130` plugs with measured `CORE_K` and `CORE_PHI`): `72 / 130` (`55.4%`)
- Neither `PRT_REF` nor core-plug `FZI` classes represent independent geological facies descriptions.
- Because `15/9-19_B_T2` selects the top model out of 8 candidates for each property, reserve an independent cored and logged well to estimate post-selection generalization. Multi-well sonic performance is reported separately across `15/9-19_B_T2` (`DTCO R² = 0.8536`, `DTSM R² = 0.8795`), `15/9-F-11_A` (`DTCO R² = -0.1003`, `DTSM R² = 0.3961`), and `15/9-F-1_B` (`DTCO R² = 0.8061`, `DTSM R² = 0.8483`). For permeability on `15/9-19_B_T2` (`130` matched core plugs), the top `log10(K)` `R²` is `0.0878` (`RMSE = 1.113 log10 mD`, median multiplicative error factor `4.80×`).

## Model implementations and SHAP attribution

All 8 benchmark models are pure-NumPy implementations (running without `scikit-learn`, `scipy`, or `torch` binaries):
- `NumPy Gradient Boosted Trees` (`gbt`) and `NumPy Random Forest` (`rf`) train custom quantile-split trees on the 7 point-wise non-elastic logs (`GR, RHOB, NPHI, log10(RT), VSH, PHIT, SW`).
- The five depth-window neural models (`exp_win_mlp`, `attn_win_mlp`, `multitask_mlp`, `smooth_win_mlp`, `multiscale_mlp`) feed deterministic rolling filters, bidirectional exponential window averages, or scaled dot-product window summaries (`L = 15`) into 2-layer Adam multilayer perceptrons.
- `Physics-Constrained MLP (PIML)` (`piml_mlp`) appends calibrated SI Gardner and Greenberg–Castagna slowness priors to the smoothed-window features and enforces `DTSM ≥ √2 DTCO` post-prediction.
- SHAP beeswarm and bar charts explain the `NumPy Gradient Boosted Trees` models across the 7 non-elastic inputs.

## Repeat the verification checks

Run the automated test suites and CLI benchmark from the repository root:

```bash
python test_formula_audit.py
python test_platform_e2e.py
python benchmark.py --model all --dataset volve --window 15 --run 1
```

All **31 unit and regression tests** in [test_formula_audit.py](test_formula_audit.py) and **all 5 end-to-end HTTP integration stages** in [test_platform_e2e.py](test_platform_e2e.py) verify unit conversions, split leakage invariance, core/duplicate-well validation, exact FZI round-trips across all 9,938 exported Volve rows, and figure/report generation (previewed in [docs/graphical_abstract.png](docs/graphical_abstract.png)).
