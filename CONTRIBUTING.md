# Contributing to PetroAI Studio

Contributions that strengthen petrophysical accuracy, cross-well generalization, model diversity, or documentation are welcome.

## Development Workflow

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the verification suites before opening a pull request:
   ```bash
   python test_formula_audit.py
   python benchmark.py --model gbt --dataset volve --window 15 --run 1
   python test_platform_e2e.py
   ```

## Adding a New Model

1. Register a `(cli_tag, family_label, display_name)` entry in `MODEL_SPECS` inside `engine/petrophysics_models.py`.
2. Name the model after its actual mathematical implementation (do not reuse framework labels such as LSTM or Transformer unless the layer is implemented and trained end to end).
3. Fit only on training-well statistics (`mu_x`, `sd_x`, `GR_BOUNDS`, `RSH`, and `tr_sub_co` / `tr_sub_sm` / `tr_sub_sonic` measured sonic masks).
4. Add or update unit tests in `test_formula_audit.py` and keep CI passing.

## Scientific Reporting Standards

- Report `15/9-19_B_T2` as a **validation / model-selection well** when picking among competing models, and keep additional wells (`15/9-F-1_B`, `15/9-F-11_A`) reported separately.
- Keep `PRT_REF` (calculated reference rock types) distinct from discrete core-plug `FZI` classes and independent geological facies.
- Cite primary textbook or peer-reviewed sources for any added petrophysical or rock-physics correlation.
