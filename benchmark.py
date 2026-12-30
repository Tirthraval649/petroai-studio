"""
Reproducible Command-Line Benchmark Runner for PetroAI Studio.

Modeled on reproducible subsurface benchmark workflows (e.g., uai-ufmg/well-log-lithology-classification):
evaluates one or all 8 pure-NumPy models across Sonic Logs (DTCO, DTSM), Core-Calibrated
Permeability (log10 K), and Amaefule (1993) Reference vs. Core-Plug Hydraulic Rock Types (PRT 1-4).

Examples:
    python benchmark.py --model all --dataset volve --window 15 --run 1
    python benchmark.py --model gbt --dataset sample --wells 3
    python benchmark.py --model all --dataset path/to/custom_logs --out results/custom_run --export-figures
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from engine.data_parser import parse_uploaded_dataset
from engine.petrophysics_models import MODEL_SPECS, MODEL_TAG_MAP, run_full_reservoir_pipeline
from engine.figure_generator import generate_all_figures
from engine.report_exporter import build_all_exports, export_csv_tables_and_logs


def collect_dataset_files(dataset_arg):
    """Resolve built-in benchmark datasets ('volve', 'sample') or a user file/directory path."""
    key = str(dataset_arg).strip()
    low = key.lower()

    if low == "volve":
        vdir = BASE_DIR / "volve_demo"
        if not vdir.is_dir():
            raise FileNotFoundError(f"Bundled Volve directory not found: {vdir}")
        entries = []
        for fn in ("15!9-19a_wire_ai.las", "15!9-19_b_t2_wire_ai.las",
                   "15!9-f-11_a_wire_ai.las", "15!9-f-1_b_wire_ai.las"):
            p = vdir / fn
            if p.is_file():
                entries.append((str(p), fn))
        for fn in ("15!9-19a_core.csv", "15!9-19_b_t2_core.csv"):
            p = vdir / "Core_data" / fn
            if p.is_file():
                entries.append((str(p), fn))
        for fn in ("15!9-19a_tops.csv", "15!9-19_b_t2_tops.csv",
                   "15!9-f-11_a_tops.csv", "15!9-f-1_b_tops.csv"):
            p = vdir / "Formation_Tops" / fn
            if p.is_file():
                entries.append((str(p), fn))
        return "Equinor Volve Field (North Sea)", entries

    if low == "sample":
        sdir = BASE_DIR / "sample data"
        if not sdir.is_dir():
            raise FileNotFoundError(f"Bundled sample data directory not found: {sdir}")
        las_files = sorted(sdir.glob("*.LAS"))
        return "Bundled 5-Well Metric LAS Suite", [(str(p), p.name) for p in las_files]

    target = Path(key)
    if target.is_file():
        return target.name, [(str(target), target.name)]
    if target.is_dir():
        allowed = {".las", ".csv", ".xlsx", ".txt", ".tsv"}
        files = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in allowed)
        if not files:
            raise FileNotFoundError(f"No .las, .csv, .xlsx, .txt, or .tsv files found under {target}")
        return str(target), [(str(p), p.name) for p in files]

    raise FileNotFoundError(f"Dataset '{dataset_arg}' does not match 'volve', 'sample', or an existing path.")


def resolve_model_filter(model_arg):
    key = str(model_arg).strip().lower()
    if key == "all":
        return None
    if key in MODEL_TAG_MAP:
        return [MODEL_TAG_MAP[key]]
    by_lower_name = {name.lower(): name for _, _, name in MODEL_SPECS}
    if key in by_lower_name:
        return [by_lower_name[key]]
    valid_tags = ", ".join(["all"] + list(MODEL_TAG_MAP.keys()))
    raise ValueError(f"Unknown --model '{model_arg}'. Choose from: {valid_tags}")


def _print_table(title, headers, rows):
    print(f"\n{title}")
    widths = [len(h) for h in headers]
    str_rows = [[str(v) for v in r] for r in rows]
    for r in str_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(sep)
    print("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print(sep)
    for r in str_rows:
        print("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    print(sep)


def run_cli_benchmark(args):
    t0 = time.time()
    dataset_label, entries = collect_dataset_files(args.dataset)
    wells = parse_uploaded_dataset(entries)
    if not wells:
        raise RuntimeError("No valid wireline wells detected in dataset.")

    ranked = sorted(wells, key=lambda w: w["priority_rank"])
    k_wells = len(ranked) if args.wells <= 0 else min(args.wells, len(ranked))
    chosen = ranked[:k_wells]
    selected_configs = []
    for idx, w in enumerate(chosen):
        if k_wells == 1:
            role = "single_split"
        elif idx == 0:
            role = "train"
        elif idx == 1:
            role = "blind_test"
        else:
            role = "propagation"
        selected_configs.append({
            "well_id": w["well_id"],
            "role": role,
            "zone_top": w["zone_top"],
            "zone_bot": w["zone_bot"],
        })

    petrophys_params = {
        "rho_ma": args.rho_ma,
        "rho_f": args.rho_f,
        "a": args.a,
        "m": args.m,
        "n": args.n,
        "rw": args.rw,
        "rsh": args.rsh,
        "vsh_method": args.vsh_method,
        "sw_method": args.sw_method,
    }
    model_filter = resolve_model_filter(args.model)
    seed_offset = max(0, int(args.run) - 1) * 100

    res = run_full_reservoir_pipeline(
        wells,
        selected_configs,
        petrophys_params=petrophys_params,
        model_filter=model_filter,
        window_size=args.window,
        seed_offset=seed_offset,
    )
    elapsed = round(time.time() - t0, 2)
    w_test = res["prepared_eval"][res["test_id"]]
    diag = res["prt_diagnostics"]

    print("=" * 88)
    print(f"PetroAI Benchmark  |  Dataset: {dataset_label}")
    print(f"Wells Computed: {len(res['prepared_wells'])} / {len(wells)}  |  Window L={args.window}  |  Run #{args.run}  |  Time: {elapsed:.2f}s")
    print(f"Validation / Selection Well: {w_test['well_name']}  |  Training FZI Cutoffs (µm): {res['fzi_cutoffs']}")
    print("Note: Model selection uses the validation well; reserve an independent well for final post-selection evaluation.")
    print("=" * 88)

    _print_table(
        "1. Sonic Log Prediction Benchmark (DTCO & DTSM)",
        ["Model", "DTCO R2", "DTCO RMSE", "DTSM R2", "DTSM RMSE", "Vs>=Vp (%)", "nu<0 (%)"],
        [[r["model"], f"{r['DTCO_R2']:.4f}", f"{r['DTCO_RMSE']:.3f}", f"{r['DTSM_R2']:.4f}",
          f"{r['DTSM_RMSE']:.3f}", f"{r['viol_Vs_gt_Vp_pct']:.2f}", f"{r['viol_nu_lt_0_pct']:.2f}"]
         for r in res["benchmarks"]["sonic"]],
    )

    _print_table(
        f"2. Permeability log10(K) Benchmark ({'Core Plugs' if res['perm_evaluated_on_core'] else 'Modelled Reference'})",
        ["Model", "R2", "RMSE (log10 mD)", "MAE (log10 mD)", "Median Error Factor"],
        [[r["model"], f"{r['R2']:.4f}", f"{r['RMSE']:.3f}", f"{r['MAE']:.3f}", f"{r['Median_Factor']:.2f}x"]
         for r in res["benchmarks"]["permeability"]],
    )

    _print_table(
        "3. Reference Hydraulic Rock Type (PRT_REF 1-4) & Core-Plug FZI Benchmark",
        ["Model", "PRT_REF Acc (%)", "Weighted F1 (%)", "Macro F1 (%)", "Kappa", "Core-Plug Acc (%)"],
        [[r["model"], f"{r['Accuracy']:.1f}", f"{r['Weighted_F1']:.1f}", f"{r['Macro_F1']:.1f}",
          f"{r['Kappa']:.3f}", f"{r['Core_Plug_Acc']:.1f}" if r["Core_Plug_Acc"] is not None else "N/A"]
         for r in res["benchmarks"]["rock_types"]],
    )

    diag_rows = [
        ["Selected classifier vs. all generated reference classes (PRT_REF)", f"{diag['ref_matches']} / {diag['n_total']}", f"{diag['ref_acc_pct']:.1f}%"],
        ["Shale-only VSH formula vs. PRT_REF", f"{diag['shale_matches']} / {diag['n_total']}", f"{diag['shale_acc_pct']:.1f}%"],
    ]
    if diag["n_outside_core"] > 0:
        diag_rows.append(["Selected classifier vs. PRT_REF outside core range", f"{diag['outside_core_matches']} / {diag['n_outside_core']}", f"{diag['outside_core_acc_pct']:.1f}%"])
    if diag["n_inside_core"] > 0:
        diag_rows.append(["Selected classifier vs. blended PRT_REF inside core range", f"{diag['inside_core_matches']} / {diag['n_inside_core']}", f"{diag['inside_core_acc_pct']:.1f}%"])
    if diag["n_plugs"] > 0:
        diag_rows.append(["Selected classifier vs. discrete core-plug FZI classes", f"{diag['plug_matches']} / {diag['n_plugs']}", f"{diag['plug_acc_pct']:.1f}%"])
    _print_table(f"3B. Rock-Type Reference vs. Core-Plug Diagnostic Breakdown ({w_test['well_name']})",
                 ["Comparison", "Matches", "Agreement"], diag_rows)

    if res["benchmarks"]["multiwell_sonic"]:
        _print_table(
            "4. Multi-Well Sonic Generalization (Paired Measured Samples)",
            ["Well", "Purpose", "Samples", "DTCO R2", "DTCO RMSE", "DTSM R2", "DTSM RMSE"],
            [[r["well_name"], r["role"], r["n_samples"], f"{r['DTCO_R2']:.4f}", f"{r['DTCO_RMSE']:.3f}",
              f"{r['DTSM_R2']:.4f}", f"{r['DTSM_RMSE']:.3f}"]
             for r in res["benchmarks"]["multiwell_sonic"]],
        )

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_json = {
            "dataset": dataset_label,
            "window": args.window,
            "run": args.run,
            "elapsed_sec": elapsed,
            "fzi_cutoffs_um": res["fzi_cutoffs"],
            "gardner_coefficient": res["gardner_coefficient"],
            "piml_nu_lt_0_pct": res["piml_violations"],
            "prt_diagnostics": res["prt_diagnostics"],
            "winners": res["winners"],
            "benchmarks": res["benchmarks"],
        }
        (out_dir / "benchmark_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
        if args.export_figures:
            fig_dir = out_dir / "figures"
            manifest = generate_all_figures(res, str(fig_dir), dpi=args.dpi)
            build_all_exports(res, manifest, str(out_dir))
            print(f"\nSaved figures, PPTX, DOCX, CSVs, and ZIP bundle to: {out_dir}")
        else:
            export_csv_tables_and_logs(res, str(out_dir / "tables_and_logs"))
            print(f"\nSaved benchmark_summary.json and CSV logs/tables to: {out_dir}")

    return res


def build_arg_parser():
    valid_tags = ["all"] + list(MODEL_TAG_MAP.keys())
    p = argparse.ArgumentParser(description="PetroAI Multi-Well Reservoir Characterization CLI Benchmark")
    p.add_argument("--model", default="all",
                   help=f"Model tag to evaluate ({', '.join(valid_tags)})")
    p.add_argument("--dataset", default="volve",
                   help="'volve' (4-well North Sea benchmark), 'sample' (5 metric LAS wells), or file/folder path")
    p.add_argument("--wells", type=int, default=0,
                   help="Number of priority-ranked wells to compute (0 = all detected wells, 1 = 78%%/22%% single-well split)")
    p.add_argument("--window", type=int, default=15,
                   help="Sliding depth window size L for depth-window MLPs (default: 15)")
    p.add_argument("--run", type=int, default=1,
                   help="1-based run index controlling deterministic random seed offset (default: 1)")
    p.add_argument("--vsh-method", default="larionov_older", choices=["larionov_older", "larionov_tertiary", "linear"])
    p.add_argument("--sw-method", default="archie", choices=["archie", "simandoux"])
    p.add_argument("--rho-ma", type=float, default=2.65)
    p.add_argument("--rho-f", type=float, default=1.00)
    p.add_argument("--a", type=float, default=1.00)
    p.add_argument("--m", type=float, default=2.00)
    p.add_argument("--n", type=float, default=2.00)
    p.add_argument("--rw", type=float, default=0.05)
    p.add_argument("--rsh", type=float, default=0.0)
    p.add_argument("--out", default="", help="Optional output directory for JSON/CSV results")
    p.add_argument("--export-figures", action="store_true", help="Also render all Techlog/analytical PNGs, PPTX, DOCX, and ZIP")
    p.add_argument("--dpi", type=int, default=260, help="Figure DPI when --export-figures is set (default: 260)")
    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    run_cli_benchmark(parser.parse_args())
