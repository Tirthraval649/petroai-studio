"""
Universal Multi-Well Subsurface Data Parser & Smart Curve Detector.
Supports:
  - .las (LAS 2.0 / 3.0 via lasio)
  - .csv / .txt / .tsv (single-well or multi-well with WELL/UWI column, auto-skipping unit rows)
  - .xlsx (single-sheet multi-well or multi-sheet per-well via pandas/openpyxl)
  - Strict validation and linking of Wireline Logs, Core Plug Tables, and Formation Tops
"""
import os
import re
import io
import hashlib
import numpy as np
import pandas as pd
import lasio

# Comprehensive industry mnemonic dictionary for automatic curve mapping
CURVE_ALIASES = {
    "DEPTH":    ["DEPTH", "DEPT", "MD", "MEASURED_DEPTH", "TDEP", "TVD", "TVDSS", "DEPTH_M"],
    "GR":       ["GR", "GAMMA", "CGR", "SGR", "GRC", "GR_EDTC", "GAMMARAY", "GAMMA_RAY", "GR_ARC"],
    "RHOB":     ["RHOB", "RHOZ", "DEN", "ZDEN", "BDEN", "DENSITY", "BULK_DENSITY", "RHO", "RHOB_CORR"],
    "NPHI":     ["NPHI", "TNPH", "NPOR", "PHIN", "NEUT", "CNL", "NPHI_LS", "NEUTRON", "NPHI_CORR"],
    "RT":       ["RT", "RDEP", "ILD", "LLD", "RESD", "AT90", "HDRS", "RD", "RTRUE", "RESISTIVITY", "RDEEP", "HRLT"],
    "RXO":      ["RXO", "RMIC", "MSFL", "LLS", "RESS", "RSHAL", "AT10", "RS", "RSHALLOW", "MLL"],
    "CALI":     ["CALI", "CAL", "HCAL", "CALIPER", "CALX", "CALY"],
    "DTCO":     ["DTCO", "DTC", "DT", "AC", "DT4P", "DT_COMP", "SONIC", "DTC_ACT"],
    "DTSM":     ["DTSM", "DTS", "DT4S", "DTSH", "DT_SHEAR", "DTS_ACT"],
    "VSH":      ["VSH", "VCL", "VSHALE", "VCLAY", "ISH", "SHALE_VOL"],
    "PHIT":     ["PHIT", "POR_LOG", "PHI_LOG", "TOTAL_POROSITY"],
    "PHIE":     ["PHIE", "EFFECTIVE_POROSITY", "PHI_E"],
    "SW":       ["SW", "SWE", "SWT", "WATER_SAT", "SW_ARCHIE"],
    "CORE_K":   ["CORE_K", "PERM_CORE", "PERM_CORE_1", "CPERM", "CORE_PERM", "K_CORE", "KLINK", "KAIR", "PERMEABILITY_CORE"],
    "CORE_PHI": ["CORE_PHI", "PHI_CORE", "PHI_CORE_1", "CPHI", "CPOR", "CORE_POR", "POROSITY_CORE"],
    "PERM_LOG": ["PERM_FZI", "PERM_PRED", "PERM", "K_LOG"],
    "PRT":      ["PRT_CODE", "PRT", "FACIES", "ROCK_TYPE", "HFU", "LITHOFACIES"],
}

WELL_ID_COLS = ["WELL", "WELL_NAME", "WELLNAME", "UWI", "BOREHOLE", "WELLBORE", "API", "HOLE_ID"]
TOPS_NAME_COLS = ["INTERVAL", "INTERVAL_1", "FORMATION", "TOP", "HORIZON", "ZONE", "SURFACE", "MARKER"]


def _norm_key(s):
    """Normalize well names/filenames so '15!9-19a_core' matches '15/9-19A'."""
    s = str(s).upper().strip()
    s = re.sub(r"\.(LAS|CSV|XLSX|XLS|TXT|TSV)$", "", s)
    for tag in ["_WIRE_AI", "_WIRE", "_CORE", "_TOPS", "_LOGS", "_LOG", "_DATA", "WELL_", "WELL"]:
        s = s.replace(tag, "")
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def auto_map_columns(columns):
    """Map raw column names to canonical petrophysical roles."""
    upper_map = {str(c).strip().upper(): str(c) for c in columns}
    mapping = {}
    used = set()
    for role, aliases in CURVE_ALIASES.items():
        for al in aliases:
            if al in upper_map and upper_map[al] not in used:
                mapping[role] = upper_map[al]
                used.add(upper_map[al])
                break
        if role not in mapping:
            # Substring fallback for prefixed/suffixed mnemonics like GR_1 or RHOB_FINAL
            for ucol, orig in upper_map.items():
                if orig in used:
                    continue
                for al in aliases:
                    if len(al) >= 3 and (ucol.startswith(al + "_") or ucol.endswith("_" + al)):
                        mapping[role] = orig
                        used.add(orig)
                        break
                if role in mapping:
                    break
    return mapping


def _unit(df, column):
    value = df.attrs.get("units", {}).get(column, "")
    return str(value).strip().upper().replace(" ", "").replace("³", "3").replace("^", "").replace("Μ", "U")


def _depth_unit(df, column):
    unit = _unit(df, column)
    if not unit and "DEPTH_UNIT" in df:
        labels = df["DEPTH_UNIT"].dropna().astype(str).str.strip().str.upper().unique()
        if len(labels) == 1:
            unit = labels[0]
    if unit in {"F", "FT", "FEET", "FOOT"} or str(column).upper().endswith("_FT"):
        return "ft"
    if unit in {"M", "METRES", "METERS", "METRE", "METER"} or str(column).upper().endswith("_M"):
        return "m"
    return None


def curve_values(df, column, role):
    """Normalize before QC, including manually mapped curves. Preserve raw input data.

    Schlumberger Log Interpretation, Ch. 5, PDF pp. 51, 55–57 uses µs/ft,
    g/cm³ and inches. One foot is exactly 0.3048 m, one inch is 25.4 mm.
    """
    values = pd.to_numeric(df[column], errors="coerce").astype(float)
    values = values.where(np.isfinite(values) & (values > -900))
    unit = _unit(df, column)
    if role in {"DTCO", "DTSM"} and unit in {"US/M", "USEC/M", "US/METRE", "US/METER", "US.M-1", "USM-1"}:
        return values * 0.3048
    if role == "RHOB" and unit in {"K/M3", "KG/M3", "KGM-3", "KG.M-3", "KGM3"}:
        return values / 1000.
    if role == "CALI" and unit in {"MM", "CM"}:
        return values / (25.4 if unit == "MM" else 2.54)
    if role == "CORE_K":
        if unit in {"D", "DARCY", "DARCIES"}:
            return values * 1000.
        if unit in {"UM2", "MICROMETER2"}:
            # Dandekar Ch. 4: 1 Darcy = 0.9869233 um^2 => 1 um^2 = 1013.25 mD
            return values * (1000.0 / 0.9869233)
        if unit == "M2":
            return values / 9.869233e-16
    if role in {"NPHI", "PHIT", "PHIE", "VSH", "SW", "CORE_PHI"}:
        # Some legacy LAS logs declare NPHI.FRAC but store porosity units
        # (e.g. a median of 29). Isolated bad fraction samples must not rescale a log.
        valid = values.dropna()
        percent = unit in {"%", "PCT", "PERCENT", "PU", "P.U."}
        if len(valid) and not percent:
            if not unit:
                percent = 1.05 < valid.median() <= 100.
            elif role == "NPHI" and unit in {"FRAC", "V/V"}:
                percent = 1.05 < valid.median() <= 60.
        if percent:
            return values / 100.
        if role == "VSH" and unit in {"V/V", "FRAC"}:
            # An unbounded shale index supplied as a fraction can overshoot 1.
            return values.clip(0.0, 1.0)
    return values


def _core_table(df, dcol, kcol, pcol):
    """Keep valid mD measurements even where plug porosity is unavailable."""
    depth = pd.to_numeric(df[dcol], errors="coerce")
    k = curve_values(df, kcol, "CORE_K")
    phi = curve_values(df, pcol, "CORE_PHI") if pcol else pd.Series(np.nan, index=df.index)
    valid = np.isfinite(depth) & (depth > -900) & (k > 0) & (k < 1e6)
    table = pd.DataFrame({"DEPTH": depth, "CORE_K": k, "CORE_PHI": phi.where((phi > 0) & (phi < 1))})
    return table.loc[valid].sort_values("DEPTH").reset_index(drop=True)


def _clean_dataframe(df):
    """Drop secondary unit row (e.g. METRES, mD, %) and coerce numeric columns cleanly."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) > 1:
        # Check if row 0 is a non-numeric units row (like 'METRES', 'GAPI', '')
        first_row = df.iloc[0]
        num_ok = 0
        non_empty = 0
        for val in first_row:
            sval = str(val).strip()
            if sval and sval.lower() != "nan":
                non_empty += 1
                try:
                    float(sval)
                    num_ok += 1
                except ValueError:
                    pass
        if non_empty > 0 and num_ok == 0:
            df.attrs["units"] = first_row.dropna().to_dict()
            df = df.iloc[1:].reset_index(drop=True)

    # Replace standard oilfield null sentinels
    for col in df.columns:
        if str(col).strip().upper() in WELL_ID_COLS + TOPS_NAME_COLS:
            continue
        ser = pd.to_numeric(df[col], errors="coerce")
        if ser.notna().sum() >= max(1, int(0.3 * len(df))):
            ser = ser.mask(ser <= -900.0, np.nan)
            df[col] = ser
    return df


def _classify_table(df, filename):
    """Classify a tabular DataFrame as 'tops', 'core', or 'wireline'."""
    ucols = [str(c).strip().upper() for c in df.columns]
    fname_l = filename.lower()

    # 1. Formation Tops check
    has_top_col = any(c in ucols for c in TOPS_NAME_COLS)
    if (has_top_col and len(df) <= 150) or ("top" in fname_l and len(df) <= 150 and len(df.columns) <= 5):
        return "tops"

    # 2. Core Plug table check
    cmap = auto_map_columns(df.columns)
    has_wireline = sum(1 for k in ["GR", "RHOB", "NPHI", "RT", "DTCO"] if k in cmap) >= 2
    has_core_cols = ("CORE_K" in cmap or "CORE_PHI" in cmap or "core" in fname_l)
    if has_core_cols and not has_wireline:
        return "core"

    return "wireline"


def _read_las_file(filepath, display_name):
    las = lasio.read(filepath)
    df = las.df().reset_index()
    df.columns = [str(c).strip() for c in df.columns]
    df.attrs["units"] = {col: c.unit for col, c in zip(df.columns, las.curves)}
    for col in df.columns:
        ser = pd.to_numeric(df[col], errors="coerce")
        ser = ser.mask(ser <= -900.0, np.nan)
        df[col] = ser

    well_name = ""
    try:
        well_name = str(las.well.WELL.value).strip()
    except Exception:
        pass
    if not well_name or well_name.lower() in ("none", "null", "unknown", ""):
        well_name = os.path.splitext(display_name)[0]

    depth_unit = _depth_unit(df, df.columns[0]) or "m"

    return [{
        "well_name": well_name,
        "source_file": display_name,
        "depth_unit": depth_unit,
        "df": df,
    }]


def compute_log_fingerprint(df, cmap):
    """Compute a deterministic SHA-256 fingerprint of depth grid and canonical log curves."""
    h = hashlib.sha256()
    d_arr = df["_DEPTH_"].to_numpy(dtype=float)
    h.update(f"n={len(d_arr)}|d0={d_arr[0]:.3f}|d1={d_arr[-1]:.3f}|dm={np.median(d_arr):.3f}".encode("utf-8"))
    for role in ("GR", "RHOB", "NPHI", "RT", "DTCO", "DTSM", "PHIT", "PHIE", "VSH", "SW"):
        col = cmap.get(role)
        if col and col in df.columns:
            vals = curve_values(df, col, role).to_numpy(dtype=float)
            clean = np.nan_to_num(np.round(vals, 4), nan=-9999.0)
            h.update(f"|{role}:".encode("utf-8"))
            h.update(clean.tobytes())
    return h.hexdigest()[:24]


def _read_tabular_file(filepath, display_name):
    ext = os.path.splitext(display_name)[1].lower()
    if ext == ".xls":
        raise ValueError(
            f"Legacy binary Excel file '{display_name}' (.xls) is not supported. "
            "Please save the workbook as .xlsx or .csv and upload again."
        )
    tables = []
    if ext == ".xlsx":
        xls = pd.ExcelFile(filepath, engine="openpyxl")
        for sname in xls.sheet_names:
            sdf = xls.parse(sname)
            if len(sdf) > 0:
                tables.append((f"{os.path.splitext(display_name)[0]}_{sname}", _clean_dataframe(sdf), sname))
    else:
        # Auto-detect separator
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            sample = f.read(4096)
        sep = ","
        if sample.count("\t") > sample.count(","):
            sep = "\t"
        elif sample.count(";") > sample.count(","):
            sep = ";"
        df = pd.read_csv(filepath, sep=sep, low_memory=False)
        tables.append((display_name, _clean_dataframe(df), None))
    return tables


def parse_uploaded_dataset(file_entries):
    """
    Parse a list of (filepath, original_filename) entries.
    Automatically detects all wells, links matching core & formation-top files,
    maps curve mnemonics, and computes summary statistics + recommended roles.
    """
    wireline_wells = []
    core_tables = []
    tops_tables = []

    for fpath, fname in file_entries:
        ext = os.path.splitext(fname)[1].lower()
        if ext == ".xls":
            raise ValueError(
                f"Legacy binary Excel file '{fname}' (.xls) is not supported. "
                "Please save the workbook as .xlsx or .csv and upload again."
            )
        if ext == ".las":
            for w in _read_las_file(fpath, fname):
                wireline_wells.append(w)
        elif ext in (".csv", ".txt", ".tsv", ".xlsx"):
            for sub_name, df, sheet_name in _read_tabular_file(fpath, fname):
                kind = _classify_table(df, sub_name)
                if kind == "tops":
                    tops_tables.append((sub_name, df))
                elif kind == "core":
                    # Check if multi-well core table
                    ucols = {str(c).strip().upper(): c for c in df.columns}
                    wcol = next((ucols[k] for k in WELL_ID_COLS if k in ucols), None)
                    if wcol is not None and df[wcol].nunique() >= 1:
                        for wval, gdf in df.groupby(wcol):
                            core_tables.append((str(wval), gdf.reset_index(drop=True)))
                    else:
                        core_tables.append((sub_name, df))
                else:
                    # Wireline table — check if it contains multiple wells via WELL/UWI column!
                    ucols = {str(c).strip().upper(): c for c in df.columns}
                    wcol = next((ucols[k] for k in WELL_ID_COLS if k in ucols), None)
                    if wcol is not None and df[wcol].dropna().nunique() >= 1:
                        for wval, gdf in df.groupby(wcol):
                            wireline_wells.append({
                                "well_name": str(wval).strip(),
                                "source_file": fname,
                                "depth_unit": "m",
                                "df": gdf.drop(columns=[wcol]).reset_index(drop=True),
                            })
                    else:
                        wname = sheet_name if sheet_name else os.path.splitext(fname)[0]
                        wireline_wells.append({
                            "well_name": str(wname).strip(),
                            "source_file": fname,
                            "depth_unit": "m",
                            "df": df,
                        })

    # Validate well identity uniqueness & log fingerprints so identical wells never split across train/test
    wells_out = []
    seen_norm_keys = {}
    seen_fingerprints = {}
    for w in wireline_wells:
        df = w["df"]
        cmap = auto_map_columns(df.columns)
        dcol = cmap.get("DEPTH", df.columns[0])
        w["depth_unit"] = _depth_unit(df, dcol) or w["depth_unit"]
        depth = pd.to_numeric(df[dcol], errors="coerce")
        valid_d = depth.dropna()
        if len(valid_d) < 5:
            continue
        df = df.loc[valid_d.index].copy()
        df["_DEPTH_"] = pd.to_numeric(df[dcol], errors="coerce")
        df = df.sort_values("_DEPTH_").reset_index(drop=True)

        nkey = _norm_key(w["well_name"]) or _norm_key(w["source_file"])
        fp = compute_log_fingerprint(df, cmap)
        if nkey and nkey in seen_norm_keys:
            prev = seen_norm_keys[nkey]
            raise ValueError(
                f"Duplicate well identity '{w['well_name']}' uploaded in '{w['source_file']}' "
                f"(already present from '{prev['source_file']}'). Upload each well once so the same "
                "well cannot appear on both sides of a train/validation split."
            )
        if fp in seen_fingerprints:
            prev = seen_fingerprints[fp]
            raise ValueError(
                f"Duplicate wireline log records detected: '{w['source_file']}' has identical depth and "
                f"curve values to '{prev['well_name']}' ('{prev['source_file']}')."
            )

        d_arr = df["_DEPTH_"].values
        diffs = np.diff(d_arr)
        pos_diffs = diffs[diffs > 1e-5]
        step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.1524

        # Check inline core columns inside the wireline file itself
        core_df = None
        if "CORE_K" in cmap:
            plugs = _core_table(df, "_DEPTH_", cmap["CORE_K"], cmap.get("CORE_PHI"))
            if len(plugs):
                core_df = plugs

        well_entry = {
            "well_id": f"W{len(wells_out) + 1}",
            "well_name": w["well_name"],
            "norm_key": nkey,
            "file_norm_key": _norm_key(w["source_file"]),
            "log_fingerprint": fp,
            "source_file": w["source_file"],
            "depth_unit": w["depth_unit"],
            "df": df,
            "curve_map": cmap,
            "all_columns": [c for c in df.columns if c != "_DEPTH_"],
            "depth_min": round(float(d_arr.min()), 2),
            "depth_max": round(float(d_arr.max()), 2),
            "step": round(step, 4),
            "n_samples": int(len(df)),
            "core_df": core_df,
            "core_source": f"{w['source_file']} (inline)" if core_df is not None else None,
            "_has_external_core": False,
            "tops": {},
        }
        if nkey:
            seen_norm_keys[nkey] = well_entry
        seen_fingerprints[fp] = well_entry
        wells_out.append(well_entry)

    def _match_auxiliary_well(table_name, tkey, kind_label, total_kind_tables):
        if not wells_out:
            return None
        exact = [w for w in wells_out if tkey and (tkey == w["norm_key"] or tkey == w["file_norm_key"])]
        if len(exact) > 1:
            raise ValueError(
                f"{kind_label} file '{table_name}' ambiguously matches multiple wells: "
                f"{', '.join(w['well_name'] for w in exact)}."
            )
        if len(exact) == 1:
            return exact[0]
        if len(tkey) >= 3:
            sub_matches = [
                w for w in wells_out
                if any(key and (tkey in key or key in tkey) for key in (w["norm_key"], w["file_norm_key"]))
            ]
            if len(sub_matches) > 1:
                raise ValueError(
                    f"{kind_label} file '{table_name}' ambiguously matches multiple wells: "
                    f"{', '.join(w['well_name'] for w in sub_matches)}."
                )
            if len(sub_matches) == 1:
                return sub_matches[0]
        # Only allow an unnamed generic file (e.g., 'core.csv' -> tkey == '') when 1 well and 1 auxiliary table exist
        if not tkey and len(wells_out) == 1 and total_kind_tables == 1:
            return wells_out[0]
        raise ValueError(
            f"{kind_label} file '{table_name}' does not match any uploaded wireline well "
            f"({', '.join(w['well_name'] for w in wells_out)}). Remove unmatched files or align the well name."
        )

    # Attach external Core tables strictly by validated well identity
    for cname, cdf in core_tables:
        ckey = _norm_key(cname)
        cmap_c = auto_map_columns(cdf.columns)
        dcol_c = cmap_c.get("DEPTH", cdf.columns[0])
        names = {str(c).upper(): c for c in cdf.columns}
        kcol_c = cmap_c.get("CORE_K") or next((names[c] for c in ("K", "PERM", "PERMEABILITY", "K_MD", "PERM_MD") if c in names), None)
        pcol_c = cmap_c.get("CORE_PHI") or cmap_c.get("PHIE") or cmap_c.get("PHIT") or names.get("PHI") or names.get("POROSITY")
        if kcol_c is None:
            raise ValueError(f"Core table '{cname}' has no recognizable permeability column (e.g., PERM_CORE, CORE_K, PERM).")

        clean_core = _core_table(cdf, dcol_c, kcol_c, pcol_c)
        if clean_core.empty:
            raise ValueError(f"Core table '{cname}' contains zero valid positive permeability measurements.")

        best_w = _match_auxiliary_well(cname, ckey, "Core", len(core_tables))
        if best_w is not None:
            if best_w.get("_has_external_core"):
                raise ValueError(
                    f"Conflicting core files '{best_w['core_source']}' and '{cname}' both target well "
                    f"'{best_w['well_name']}'. Provide at most one core table per well."
                )
            unit = _depth_unit(cdf, dcol_c)
            if unit and unit != best_w["depth_unit"]:
                clean_core["DEPTH"] *= 0.3048 if unit == "ft" else 1 / 0.3048
            best_w["core_df"] = clean_core
            best_w["core_source"] = cname
            best_w["_has_external_core"] = True

    # Attach Formation Tops tables strictly by validated well identity
    for tname, tdf in tops_tables:
        tkey = _norm_key(tname)
        ucols = {str(c).strip().upper(): c for c in tdf.columns}
        dcol_t = next((ucols[a] for a in CURVE_ALIASES["DEPTH"] if a in ucols), tdf.columns[0])
        ncol_t = next((ucols[a] for a in TOPS_NAME_COLS if a in ucols), tdf.columns[1] if len(tdf.columns) > 1 else None)
        tops_dict = {}
        all_depths = []
        for _, row in tdf.iterrows():
            try:
                dv = float(row[dcol_t])
                all_depths.append(dv)
                lbl = str(row[ncol_t]).strip().upper() if ncol_t is not None and pd.notna(row[ncol_t]) else ""
                if lbl and lbl != "NAN":
                    tops_dict[lbl] = dv
            except Exception:
                pass
        if all_depths and "BASE" not in tops_dict:
            tops_dict["_MAX_TOP_DEPTH_"] = max(all_depths)

        target_w = _match_auxiliary_well(tname, tkey, "Formation tops", len(tops_tables))
        if target_w is not None:
            unit = _depth_unit(tdf, dcol_t)
            scale = 1.0 if not unit or unit == target_w["depth_unit"] else (0.3048 if unit == "ft" else 1 / 0.3048)
            target_w["tops"] = {name: depth * scale for name, depth in tops_dict.items()}

    # Compute recommended reservoir analysis window & capabilities per well
    for w in wells_out:
        df = w["df"]
        cmap = w["curve_map"]
        tops = w["tops"]

        # Determine active formation / reservoir analysis window
        zone_top = w["depth_min"]
        zone_bot = w["depth_max"]
        top_vals = [float(v) for v in tops.values() if isinstance(v, (int, float)) and np.isfinite(v)]
        margin = 25.0 / 0.3048 if w["depth_unit"] == "ft" else 25.0
        if len(top_vals) >= 2 and (max(top_vals) - min(top_vals)) >= margin:
            zone_top = max(w["depth_min"], min(top_vals))
            zone_bot = min(w["depth_max"], max(top_vals))
        elif "RESERVOIR" in tops:
            zone_top = max(w["depth_min"], float(tops["RESERVOIR"]))
        elif "HOTSHALE" in tops:
            zone_top = max(w["depth_min"], float(tops["HOTSHALE"]))
        else:
            # Auto-find window where primary quad-combo logs overlap
            quad = [cmap[k] for k in ["GR", "RHOB", "NPHI", "RT"] if k in cmap]
            if quad:
                valid_q = df[quad].notna().all(axis=1)
                if valid_q.sum() >= 30:
                    vd = df.loc[valid_q, "_DEPTH_"]
                    zone_top = float(vd.min())
                    zone_bot = float(vd.max())

        # Ensure core interval is fully enclosed if core exists
        if w["core_df"] is not None and len(w["core_df"]) > 0:
            zone_top = min(zone_top, max(w["depth_min"], float(w["core_df"]["DEPTH"].min()) - margin))
            zone_bot = max(zone_bot, min(w["depth_max"], float(w["core_df"]["DEPTH"].max()) + margin))

        w["zone_top"] = round(zone_top, 2)
        w["zone_bot"] = round(zone_bot, 2)

        sub = df[(df["_DEPTH_"] >= zone_top) & (df["_DEPTH_"] <= zone_bot)]
        has_dtco = "DTCO" in cmap and curve_values(sub, cmap["DTCO"], "DTCO").between(42., 190.).sum() >= 5
        has_dtsm = "DTSM" in cmap and curve_values(sub, cmap["DTSM"], "DTSM").between(72., 350.).sum() >= 5
        w["has_sonic"] = bool(has_dtco and has_dtsm)
        w["has_dtco_only"] = bool(has_dtco and not has_dtsm)
        w["n_core_plugs"] = int(len(w["core_df"])) if w["core_df"] is not None else 0
        w["has_core"] = w["n_core_plugs"] >= 5
        w["n_zone_samples"] = int(len(sub))

        # Curve coverage summary
        detected_roles = []
        for r in ["GR", "RHOB", "NPHI", "RT", "RXO", "CALI", "DTCO", "DTSM", "VSH", "PHIT", "PHIE", "SW", "PRT"]:
            if r in cmap and sub[cmap[r]].notna().sum() >= 10:
                detected_roles.append(r)
        w["detected_curves"] = detected_roles
        w["has_uploaded_prt"] = bool("PRT" in cmap and sub[cmap["PRT"]].notna().sum() >= 5)

    # Assign intelligent default computing roles across detected wells
    # Sort priority: (has_core + has_sonic, n_core_plugs, has_sonic, n_zone_samples)
    ranked = sorted(
        range(len(wells_out)),
        key=lambda i: (
            int(wells_out[i]["has_core"] and wells_out[i]["has_sonic"]),
            wells_out[i]["n_core_plugs"],
            int(wells_out[i]["has_sonic"]),
            wells_out[i]["n_zone_samples"],
        ),
        reverse=True,
    )
    for rank_pos, wi in enumerate(ranked):
        if len(wells_out) == 1:
            wells_out[wi]["recommended_role"] = "single_split"
        elif rank_pos == 0:
            wells_out[wi]["recommended_role"] = "train"
        elif rank_pos == 1:
            wells_out[wi]["recommended_role"] = "blind_test"
        else:
            wells_out[wi]["recommended_role"] = "propagation"
        wells_out[wi]["priority_rank"] = rank_pos + 1

    return wells_out


def serialize_wells_metadata(wells):
    """Return JSON-safe summary of all detected wells for the frontend configurator."""
    out = []
    for w in wells:
        out.append({
            "well_id": w["well_id"],
            "well_name": w["well_name"],
            "source_file": w["source_file"],
            "depth_unit": w["depth_unit"],
            "depth_min": w["depth_min"],
            "depth_max": w["depth_max"],
            "zone_top": w["zone_top"],
            "zone_bot": w["zone_bot"],
            "step": w["step"],
            "n_samples": w["n_samples"],
            "n_zone_samples": w["n_zone_samples"],
            "has_sonic": w["has_sonic"],
            "has_core": w["has_core"],
            "n_core_plugs": w["n_core_plugs"],
            "core_source": w["core_source"],
            "detected_curves": w["detected_curves"],
            "curve_map": w["curve_map"],
            "all_columns": w["all_columns"],
            "tops": {k: round(v, 2) for k, v in w["tops"].items() if not k.startswith("_")},
            "recommended_role": w["recommended_role"],
            "priority_rank": w["priority_rank"],
        })
    return out
