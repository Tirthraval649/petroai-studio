"""
Automated Export Engine for PetroAI Studio:
  - Predicted Well Logs CSV per computed well + Benchmark Summary CSVs
  - Widescreen 16:9 PowerPoint Presentation (.pptx) with all generated figures
  - Publication Word Technical Report (.docx) with tables, winners, and all figures
  - Complete All-in-One ZIP Bundle (.zip)
"""
import os
import csv
import zipfile
import numpy as np
import docx
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import pptx
from pptx.util import Inches as PptInches, Pt as PptPt
from pptx.dml.color import RGBColor as PptRGB


def export_csv_tables_and_logs(pipeline_res, export_dir):
    os.makedirs(export_dir, exist_ok=True)
    csv_files = []

    # 1. Predicted well logs CSV for every computed well
    for wid, pw in pipeline_res["prepared_wells"].items():
        safe_nm = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in pw["well_name"])
        fn = f"Predicted_Logs_{wid}_{safe_nm}.csv"
        fpath = os.path.join(export_dir, fn)
        cols = ["DEPTH", "GR", "RHOB", "NPHI", "RT", "VSH", "PHIT", "SW",
                "DTCO", "DTCO_PRED", "DTSM", "DTSM_PRED", "PERM_PRED", "FZI_PRED", "PRT_REF", "PRT_PRED",
                "PHIE", "PERM_REF", "FZI_REF"]
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols + ["DEPTH_UNIT", "PHIE_SOURCE", "DTCO_SOURCE", "DTSM_SOURCE"])
            sources = [pw["depth_unit"], "PHIT proxy" if pw["PHIE_IS_PROXY"] else "log"]
            n = len(pw["DEPTH"])
            for i in range(n):
                sonic_sources = [
                    "log" if pw[curve + "_MEASURED"][i] else ("interpolated" if pw["HAS_" + curve] else "synthetic")
                    for curve in ("DTCO", "DTSM")
                ]
                w.writerow([pw[c][i] for c in cols] + sources + sonic_sources)
        csv_files.append(fpath)

    # 2. Benchmark summary CSVs
    for bkey, fn in [("sonic", "Benchmark_Sonic_8Models.csv"),
                     ("permeability", "Benchmark_Permeability_8Models.csv"),
                     ("rock_types", "Benchmark_RockTypes_8Models.csv"),
                     ("multiwell_sonic", "Benchmark_MultiWell_Blind_Sonic.csv")]:
        rows = pipeline_res["benchmarks"].get(bkey, [])
        if not rows:
            continue
        fpath = os.path.join(export_dir, fn)
        keys = [k for k in rows[0].keys() if not isinstance(rows[0][k], list)]
        with open(fpath, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        csv_files.append(fpath)

    # 3. Separate Reference vs. Shale-Proxy vs. Discrete Core-Plug Rock-Type Diagnostics CSV
    diag = pipeline_res.get("prt_diagnostics")
    if diag:
        diag_path = os.path.join(export_dir, "Benchmark_RockType_Diagnostics.csv")
        with open(diag_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Comparison", "Matches", "Samples", "Agreement_pct"])
            w.writerow(["Classifier vs. all reference classes (PRT_REF)", diag["ref_matches"], diag["n_total"], diag["ref_acc_pct"]])
            w.writerow(["Shale-only VSH formula vs. PRT_REF", diag["shale_matches"], diag["n_total"], diag["shale_acc_pct"]])
            if diag["n_outside_core"] > 0:
                w.writerow(["Classifier vs. PRT_REF outside core range", diag["outside_core_matches"], diag["n_outside_core"], diag["outside_core_acc_pct"]])
            if diag["n_inside_core"] > 0:
                w.writerow(["Classifier vs. blended PRT_REF inside core range", diag["inside_core_matches"], diag["n_inside_core"], diag["inside_core_acc_pct"]])
            if diag["n_plugs"] > 0:
                w.writerow(["Classifier vs. discrete core-plug FZI classes", diag["plug_matches"], diag["n_plugs"], diag["plug_acc_pct"]])
        csv_files.append(diag_path)

    return csv_files


def export_pptx_deck(pipeline_res, manifest, fig_dir, out_pptx):
    prs = pptx.Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    blank = prs.slide_layouts[6]

    # Title Slide
    s0 = prs.slides.add_slide(blank)
    tb = s0.shapes.add_textbox(PptInches(0.7), PptInches(1.6), PptInches(11.9), PptInches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "Automated Property-Specific ML Reservoir Characterization"
    p0.font.size = PptPt(32); p0.font.bold = True; p0.font.color.rgb = PptRGB(11, 31, 58)

    ws = pipeline_res["winners"]["sonic"]
    wp = pipeline_res["winners"]["permeability"]
    wr = pipeline_res["winners"]["rock_types"]
    w_test = pipeline_res["prepared_eval"][pipeline_res["test_id"]]
    diag = pipeline_res.get("prt_diagnostics") or {}
    mw_lines = [
        f"   - {r['well_name']} ({r['role']}, n={r['n_samples']}): DTCO R² = {r['DTCO_R2']:.4f}, DTSM R² = {r['DTSM_R2']:.4f}"
        for r in pipeline_res["benchmarks"].get("multiwell_sonic", [])
    ]
    plug_note = (
        f" | Shale Rule = {diag['shale_acc_pct']:.1f}% | Discrete Core Plugs = {diag['plug_acc_pct']:.1f}% ({diag['plug_matches']}/{diag['n_plugs']})"
        if diag.get("plug_acc_pct") is not None else ""
    )
    p1 = tf.add_paragraph()
    p1.space_before = PptPt(14)
    p1.text = (
        f"Wells Computed: {len(pipeline_res['prepared_wells'])}  |  Validation / Selection Well: {w_test['well_name']}\n"
        f"• Selected Sonic Model: {ws['model']} (DTCO R² = {ws['DTCO_R2']:.4f}, DTSM R² = {ws['DTSM_R2']:.4f})\n"
        f"• Selected Permeability Model: {wp['model']} (log₁₀K R² = {wp['R2']:.4f}, RMSE = {wp['RMSE']:.3f} log₁₀ mD, Median Factor = {wp.get('Median_Factor', 1.0):.2f}×)\n"
        f"• Selected Rock Type Model: {wr['model']} (PRT_REF = {wr['Accuracy']:.1f}%, κ = {wr['Kappa']:.3f}{plug_note})\n"
        f"• PIML Constraint Check: {pipeline_res['piml_violations']:.2f}% ν < 0 (enforced post-prediction via DTSM ≥ √2·DTCO)\n"
        f"• Note: Model selection uses {w_test['well_name']}; reserve an independent cored/logged well for final post-selection evaluation."
        + ("\n• Per-Well Sonic Generalization:\n" + "\n".join(mw_lines) if mw_lines else "")
    )
    p1.font.size = PptPt(14.5); p1.font.color.rgb = PptRGB(30, 41, 59)

    for idx, item in enumerate(manifest, 1):
        img_p = os.path.join(fig_dir, item["filename"])
        if not os.path.exists(img_p):
            continue
        sl = prs.slides.add_slide(blank)
        th = sl.shapes.add_textbox(PptInches(0.45), PptInches(0.18), PptInches(12.4), PptInches(0.6))
        p = th.text_frame.paragraphs[0]
        p.text = f"Fig {idx} : {item['title']}"
        p.font.size = PptPt(18); p.font.bold = True; p.font.color.rgb = PptRGB(11, 31, 58)

        # Preserve image aspect ratio centered inside slide canvas
        from PIL import Image
        with Image.open(img_p) as im:
            iw, ih = im.size
        max_w, max_h = 12.3, 6.45
        ratio = min(max_w / iw, max_h / ih)
        disp_w, disp_h = iw * ratio, ih * ratio
        left = (13.333 - disp_w) / 2.0
        top = 0.82 + (max_h - disp_h) / 2.0
        sl.shapes.add_picture(img_p, PptInches(left), PptInches(top), width=PptInches(disp_w))

    prs.save(out_pptx)
    return out_pptx


def export_docx_report(pipeline_res, manifest, fig_dir, out_docx):
    doc = docx.Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.85)
    sec.top_margin = sec.bottom_margin = Inches(0.85)

    h0 = doc.add_heading("Property-Specific Machine Learning Reservoir Characterization Report", level=0)
    h0.alignment = WD_ALIGN_PARAGRAPH.CENTER

    ws = pipeline_res["winners"]["sonic"]
    wp = pipeline_res["winners"]["permeability"]
    wr = pipeline_res["winners"]["rock_types"]
    w_test = pipeline_res["prepared_eval"][pipeline_res["test_id"]]
    diag = pipeline_res.get("prt_diagnostics") or {}

    p_exec = doc.add_paragraph()
    p_exec.add_run("Executive Summary & Validation Scope: ").bold = True
    p_exec.add_run(
        f"PetroAI used training-well reference FZI cutoffs of {pipeline_res['fzi_cutoffs']} µm to define four "
        f"reference hydraulic rock types (PRT_REF 1–4) and compared {len(pipeline_res['benchmarks']['sonic'])} "
        f"pure-NumPy models across {len(pipeline_res['prepared_wells'])} selected well(s). "
        f"On Validation / Model-Selection Well ({w_test['well_name']}), {ws['model']} achieved the highest sonic score "
        f"(DTCO R² = {ws['DTCO_R2']:.4f}, DTSM R² = {ws['DTSM_R2']:.4f}), {wp['model']} led log-permeability "
        f"prediction (R² = {wp['R2']:.4f}, RMSE = {wp['RMSE']:.3f} log₁₀ mD, median multiplicative error factor = "
        f"{wp.get('Median_Factor', 1.0):.2f}×), and {wr['model']} achieved {wr['Accuracy']:.1f}% agreement against "
        f"calculated PRT_REF (κ = {wr['Kappa']:.3f}). Because {w_test['well_name']} is used to select the top model "
        "configuration per target, an independent cored and logged well is required to estimate final post-selection generalization."
    )
    perm_basis = "matched core plugs" if pipeline_res["perm_evaluated_on_core"] else "a modelled permeability reference"
    plug_sentence = ""
    if diag.get("n_plugs", 0) > 0:
        plug_sentence = (
            f" Outside the cored interval ({diag['outside_core_share_pct']:.1f}% of {w_test['well_name']}), "
            f"FZI_REF depends solely on VSH, so a deterministic shale-only formula matches {diag['shale_acc_pct']:.1f}% "
            f"of PRT_REF ({diag['shale_matches']}/{diag['n_total']}); against classes computed directly from "
            f"{diag['n_plugs']} discrete core plugs' measured permeability and porosity, classifier agreement is "
            f"{diag['plug_acc_pct']:.1f}% ({diag['plug_matches']}/{diag['n_plugs']}). Neither comparison uses independent geological facies labels."
        )
    doc.add_paragraph(
        f"The permeability benchmark uses {perm_basis}. FZI_REF uses reference permeability and "
        "FZI_PRED uses predicted permeability; both use effective porosity or the total porosity proxy named below. "
        "The PRT classifier predicts calculated PRT_REF classes independently and ignores any uploaded LAS facies/PRT_CODE curve."
        + plug_sentence
        + f" The Gardner coefficient fitted on measured training sonic data was {pipeline_res['gardner_coefficient']:.5f} "
        "for density in g/cm³ and velocity in m/s. Physics-Constrained MLP (PIML) enforces DTSM ≥ √2·DTCO after prediction, "
        f"so {pipeline_res['piml_violations']:.2f}% ν < 0 verifies enforcement of that inequality. "
        "SHAP values explain the NumPy Gradient Boosted Trees models across the 7 non-elastic base inputs."
    )

    for well in pipeline_res["prepared_wells"].values():
        phi_source = "PHIT proxy" if well["PHIE_IS_PROXY"] else "PHIE log"
        dtco = "log" if well["HAS_DTCO"] else "synthetic"
        dtsm = "log" if well["HAS_DTSM"] else "synthetic"
        sw = f"modified Simandoux with Rsh = {well['RSH']:.4g} Ω·m" if well["RSH"] is not None else "Archie"
        doc.add_paragraph(f"{well['well_name']} uses {phi_source} for flow calculations, {sw} for missing Sw, "
                          f"DTCO ({dtco}) and DTSM ({dtsm}).")

    doc.add_paragraph(
        f"Sonic validation used {ws['DTCO_measured_count']} measured DTCO and "
        f"{ws['DTSM_measured_count']} measured DTSM samples. Where a count is zero, the corresponding "
        "score describes agreement with the generated reference only."
    )
    p_refs = doc.add_paragraph()
    p_refs.add_run("Reference Standards: ").bold = True
    p_refs.add_run(
        "Schlumberger, Log Interpretation Principles/Applications (Ch. 2, 5, 6, 8, 10, 13, PDF pp. 26–30, 51–57, "
        "74–75, 137 Eq. 8-33, 172, 225–229); Schlumberger, Log Interpretation Charts (2009 Ed., PDF pp. 224–284); "
        "M. Rider, The Geological Interpretation of Well Logs (2nd ed., 2000, PDF pp. 66, 87, 106–108, 128); "
        "A. Y. Dandekar, Petroleum Reservoir Rock and Fluid Properties (Ch. 3–5, PDF pp. 35–36, 70–71 Eq. 4.53, 87–94); "
        "M. D. Zoback, Reservoir Geomechanics (Cambridge Univ. Press, 2007/2010, Ch. 3, printed pp. 61–69); "
        "X. Hu et al., Physics of Petroleum Reservoirs (Springer, 2017, Ch. 2 & 4); AAPG Memoir 69 (1997, Ch. 1–2); "
        "Amaefule et al. (1993, SPE 26436); Gardner et al. (1974); Greenberg & Castagna (1992)."
    )

    def _add_table(title_txt, headers, rows):
        doc.add_heading(title_txt, level=2)
        tbl = doc.add_table(rows=1, cols=len(headers))
        tbl.style = "Table Grid"
        for i, h in enumerate(headers):
            c = tbl.rows[0].cells[i]
            c.text = h
            for r in c.paragraphs[0].runs:
                r.bold = True
                r.font.size = Pt(9)
        for row in rows:
            rc = tbl.add_row().cells
            for i, val in enumerate(row):
                rc[i].text = str(val)
                for r in rc[i].paragraphs[0].runs:
                    r.font.size = Pt(9)

    # Benchmark tables
    _add_table(
        "1. Sonic Log Benchmark (DTCO & DTSM)",
        ["Family", "Model", "DTCO R²", "DTCO RMSE", "DTSM R²", "DTSM RMSE", "Viol. ν<0 (%)"],
        [[r["paradigm"], r["model"], f"{r['DTCO_R2']:.4f}", f"{r['DTCO_RMSE']:.2f}",
          f"{r['DTSM_R2']:.4f}", f"{r['DTSM_RMSE']:.2f}", f"{r['viol_nu_lt_0_pct']:.2f}%"]
         for r in pipeline_res["benchmarks"]["sonic"]]
    )
    _add_table(
        "2. Permeability log₁₀(K) Benchmark",
        ["Family", "Model", "R² (—)", "RMSE (log₁₀ mD)", "MAE (log₁₀ mD)", "Median Factor (×)"],
        [[r["paradigm"], r["model"], f"{r['R2']:.4f}", f"{r['RMSE']:.3f}", f"{r['MAE']:.3f}",
          f"{r.get('Median_Factor', 1.0):.2f}×"]
         for r in pipeline_res["benchmarks"]["permeability"]]
    )
    _add_table(
        "3. Reference Hydraulic Rock Type (PRT_REF 1–4) Benchmark",
        ["Family", "Model", "PRT_REF Acc (%)", "Weighted F1 (%)", "Macro F1 (%)", "Cohen's κ", "Core-Plug Acc (%)"],
        [[r["paradigm"], r["model"], f"{r['Accuracy']:.1f}%", f"{r['Weighted_F1']:.1f}%",
          f"{r['Macro_F1']:.1f}%", f"{r['Kappa']:.3f}",
          f"{r['Core_Plug_Acc']:.1f}%" if r.get("Core_Plug_Acc") is not None else "N/A"]
         for r in pipeline_res["benchmarks"]["rock_types"]]
    )
    if diag:
        diag_rows = [
            ["Classifier vs. all generated reference classes (PRT_REF)", f"{diag['ref_matches']} / {diag['n_total']}", f"{diag['ref_acc_pct']:.1f}%"],
            ["Shale-only VSH formula vs. PRT_REF", f"{diag['shale_matches']} / {diag['n_total']}", f"{diag['shale_acc_pct']:.1f}%"],
        ]
        if diag.get("n_outside_core", 0) > 0:
            diag_rows.append(["Classifier vs. PRT_REF outside core range", f"{diag['outside_core_matches']} / {diag['n_outside_core']}", f"{diag['outside_core_acc_pct']:.1f}%"])
        if diag.get("n_inside_core", 0) > 0:
            diag_rows.append(["Classifier vs. blended PRT_REF inside core range", f"{diag['inside_core_matches']} / {diag['n_inside_core']}", f"{diag['inside_core_acc_pct']:.1f}%"])
        if diag.get("n_plugs", 0) > 0:
            diag_rows.append(["Classifier vs. discrete core-plug FZI classes", f"{diag['plug_matches']} / {diag['n_plugs']}", f"{diag['plug_acc_pct']:.1f}%"])
        _add_table(
            f"3B. Rock-Type Reference vs. Core-Plug Breakdown ({w_test['well_name']})",
            ["Comparison", "Matches", "Agreement"],
            diag_rows,
        )
    if pipeline_res["benchmarks"].get("multiwell_sonic"):
        _add_table(
            "4. Multi-Well Sonic Performance (Paired Measured Samples)",
            ["Well", "Purpose", "Paired Samples", "DTCO R²", "DTCO RMSE (µs/ft)", "DTSM R²", "DTSM RMSE (µs/ft)"],
            [[r["well_name"], r["role"], r["n_samples"], f"{r['DTCO_R2']:.4f}", f"{r['DTCO_RMSE']:.2f}",
              f"{r['DTSM_R2']:.4f}", f"{r['DTSM_RMSE']:.2f}"]
             for r in pipeline_res["benchmarks"]["multiwell_sonic"]]
        )

    doc.add_heading("5. Generated Figures & Graphical Abstract", level=1)
    for idx, item in enumerate(manifest, 1):
        img_p = os.path.join(fig_dir, item["filename"])
        if not os.path.exists(img_p):
            continue
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(img_p, width=Inches(6.4))
        p_cap = doc.add_paragraph()
        r_b = p_cap.add_run(f"Figure {idx}. {item['title']}: ")
        r_b.bold = True
        p_cap.add_run(item["caption"])

    doc.save(out_docx)
    return out_docx


def build_all_exports(pipeline_res, manifest, run_dir):
    fig_dir = os.path.join(run_dir, "figures")
    exp_dir = os.path.join(run_dir, "exports")
    os.makedirs(exp_dir, exist_ok=True)

    csv_paths = export_csv_tables_and_logs(pipeline_res, exp_dir)
    pptx_path = export_pptx_deck(pipeline_res, manifest, fig_dir, os.path.join(exp_dir, "PetroAI_Results_Presentation.pptx"))
    docx_path = export_docx_report(pipeline_res, manifest, fig_dir, os.path.join(exp_dir, "PetroAI_Technical_Report.docx"))

    zip_path = os.path.join(exp_dir, "PetroAI_Complete_Deliverables.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in manifest:
            fp = os.path.join(fig_dir, item["filename"])
            if os.path.exists(fp):
                zf.write(fp, arcname=f"figures/{item['filename']}")
        for cp in csv_paths:
            zf.write(cp, arcname=f"tables_and_logs/{os.path.basename(cp)}")
        zf.write(pptx_path, arcname=os.path.basename(pptx_path))
        zf.write(docx_path, arcname=os.path.basename(docx_path))

    return {
        "zip": os.path.basename(zip_path),
        "pptx": os.path.basename(pptx_path),
        "docx": os.path.basename(docx_path),
        "csvs": [os.path.basename(p) for p in csv_paths],
    }
