"""
Complete WDAC-Safe Pure-NumPy Petrophysics, Amaefule (1993) FZI Rock Typing,
8-Model Tri-Paradigm AI Benchmark (Classical ML, Deep Learning, PIML), and SHAP Engine.

Authoritative Petroleum Engineering Reference Library Citations:
  - Shale Volume (I_GR & Larionov 1969 pre-Tertiary/Tertiary): M. Rider, The Geological
    Interpretation of Well Logs, 2nd ed. (2000), Ch. 7, PDF p. 87 Eqs. 1-3; Schlumberger,
    Log Interpretation Principles/Applications, Ch. 8, PDF p. 139.
  - Density & Gas-Corrected Neutron-Density Porosity (Gaymard-Poupon RMS / arithmetic mean):
    Schlumberger, Log Interpretation Principles/Applications, Ch. 5-6, PDF pp. 57 (Eq. 5-7b), 74-75;
    Schlumberger, Log Interpretation Charts (2009), PDF pp. 237-245; Rider (2000), PDF p. 128.
  - Archie (1942) & Modified Simandoux (1963/1969) Water Saturation: A. Y. Dandekar,
    Petroleum Reservoir Rock and Fluid Properties, Ch. 5, PDF pp. 87-94; Schlumberger,
    Log Interpretation Principles/Applications, Ch. 2 PDF pp. 26-30 & Ch. 8 PDF p. 137 Eq. 8-33; Rider (2000), Ch. 6, PDF p. 66.
  - Wyllie (1956) Time-Average & Raymer-Hunt-Gardner (1980) Sonic Transit-Time Transforms:
    Schlumberger, Log Interpretation Principles/Applications, Ch. 5, PDF pp. 51-53 Eqs. 5-1a & 5-4;
    Schlumberger Charts (2009), PDF pp. 224-228; Rider (2000), Ch. 8, PDF pp. 106-108.
  - Carman-Kozeny Permeability & Amaefule et al. (1993, SPE 26436) RQI / PHIZ / FZI:
    Dandekar, Petroleum Reservoir Rock and Fluid Properties, Ch. 4, PDF pp. 70-71 Eq. 4.53
    (1 / 0.0314^2 = 1014.24 mD/um^2); X. Hu et al., Physics of Petroleum Reservoirs (Springer,
    2017), Ch. 2 & 4, Google Books C0UwDwAAQBAJ; AAPG Memoir 69 (1997), Ch. 1-2, PDF pp. 25-42.
  - Dynamic Elastic Moduli, Poisson's Ratio Stability (Vp >= sqrt(2)*Vs <=> nu_dyn >= 0),
    Gardner et al. (1974), and Lithology-Weighted Greenberg-Castagna (1992):
    M. D. Zoback, Reservoir Geomechanics (Cambridge Univ. Press, 2007/2010), Ch. 3, printed
    pp. 61-69, Google Books Xx63OaM2JIIC; Schlumberger, Log Interpretation Principles/Applications,
    Ch. 13, PDF pp. 225-229 Table 13-1.
"""
import numpy as np

from .data_parser import _norm_key, compute_log_fingerprint, curve_values

MAIN_7_FEATURES = ["GR", "RHOB", "NPHI", "RT", "VSH", "PHIT", "SW"]
MODEL_SPECS = [
    ("gbt",            "Tree Ensembles (NumPy)",     "NumPy Gradient Boosted Trees"),
    ("rf",             "Tree Ensembles (NumPy)",     "NumPy Random Forest"),
    ("exp_win_mlp",    "Depth-Window MLPs (NumPy)",  "MLP (Bidirectional Exp. Window)"),
    ("attn_win_mlp",   "Depth-Window MLPs (NumPy)",  "MLP (Dot-Product Attention Window)"),
    ("multitask_mlp",  "Depth-Window MLPs (NumPy)",  "Multi-Task MLP (Attention Window)"),
    ("smooth_win_mlp", "Depth-Window MLPs (NumPy)",  "MLP (Smoothed Depth Window)"),
    ("multiscale_mlp", "Depth-Window MLPs (NumPy)",  "MLP (Multi-Scale Rolling Filter)"),
    ("piml_mlp",       "Physics-Constrained (PIML)", "Physics-Constrained MLP (PIML)"),
]
MODEL_ORDER = [(paradigm, name) for _, paradigm, name in MODEL_SPECS]
MODEL_TAG_MAP = {tag: name for tag, _, name in MODEL_SPECS}


# =============================================================================
# 1. DETERMINISTIC PETROPHYSICS & AMAEFULE (1993) FZI ROCK TYPING
# =============================================================================
RQI_FACTOR = 0.0314  # µm / sqrt(mD), Amaefule et al. (1993), SPE 26436


def flow_zone_indicator(k_md, phi):
    """FZI in µm for k in mD and effective porosity as a fraction (SPE 26436)."""
    return RQI_FACTOR * np.sqrt(k_md / phi) * (1.0 - phi) / phi


def permeability_from_fzi(fzi_um, phi):
    """Inverse Amaefule relation. See also Dandekar, Ch. 4, PDF p. 71 Eq. 4.53."""
    return (fzi_um / RQI_FACTOR) ** 2 * phi ** 3 / (1.0 - phi) ** 2


def greenberg_castagna(vp_ms, vsh):
    """Greenberg & Castagna (1992), brine-saturated sand/shale, velocities in m/s.

    Mix the two lithology regressions using the Voigt-Reuss-Hill mean.
    The model uses VSH as a proxy for the shale fraction of the solid mix.
    Constituent shear velocities are floored at 100 m/s so unconsolidated
    low-Vp intervals never hit a Reuss harmonic zero-crossing singularity.
    """
    vp_arr = np.asarray(vp_ms, dtype=float)
    vsh_arr = np.asarray(vsh, dtype=float)
    sand = np.maximum(0.80416 * vp_arr - 855.88, 100.0)
    shale = np.maximum(0.76969 * vp_arr - 867.35, 100.0)
    voigt = (1.0 - vsh_arr) * sand + vsh_arr * shale
    reuss = 1.0 / ((1.0 - vsh_arr) / sand + vsh_arr / shale)
    return 0.5 * (voigt + reuss)


def _water_saturation(phi, rt, rw, a, m, n, vsh=None, rsh=None):
    """Fractional Sw, fractional phi and Vsh, all resistivities in ohm·m.

    Dandekar Ch. 5 PDF p. 89 and Schlumberger Ch. 8 PDF p. 137 Eq. 8-33.
    The printed total-shale equation has m=n=2. User exponents generalize
    the sand term. The pure-shale endpoint is outside this model's domain.
    """
    sand = phi ** m / (a * rw)
    target = 1.0 / rt
    if vsh is None:
        return np.minimum(target / sand, 1.0) ** (1.0 / n)

    pure_shale = vsh >= 1.0
    sand = sand / np.where(pure_shale, 1.0, 1.0 - vsh)
    clay = vsh / rsh
    if n == 2.0:
        # Rationalized positive root avoids subtracting nearly equal numbers.
        sw = 2.0 * target / (clay + np.sqrt(clay ** 2 + 4.0 * sand * target))
    else:
        # Conductivity increases monotonically. A root above 1 saturates at 1.
        lo, hi = np.zeros_like(phi), np.ones_like(phi)
        for _ in range(52):
            mid = (lo + hi) / 2.0
            below = sand * mid ** n + clay * mid < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        sw = hi
    # Conservative non-pay assumption for pure shale, unless an SW log is supplied.
    return np.where(pure_shale, 1.0, np.minimum(sw, 1.0))


def _reference_flow(depth, phie, vsh, core_d, core_k):
    """Return reference k (mD), log10 k and FZI (µm) for one modelling interval."""
    # Apply the empirical shale cap only to the proxy. A fixed k floor would
    # falsely raise reference FZI as porosity approaches zero.
    grain_fzi = 4.65 * (1.0 - np.minimum(vsh, 0.96)) ** 1.30
    perm_ref = permeability_from_fzi(grain_fzi, phie)
    if len(core_d) >= 5:
        logk_interp = np.interp(depth, core_d, np.log10(core_k), left=np.nan, right=np.nan)
        inside = np.isfinite(logk_interp)
        perm_ref[inside] = 10.0 ** (0.80 * logk_interp[inside] + 0.20 * np.log10(perm_ref[inside]))
    return perm_ref, np.log10(perm_ref), flow_zone_indicator(perm_ref, phie)


def prepare_well_petrophysics(well_obj, zone_top=None, zone_bot=None, params=None,
                              curve_overrides=None, fitted_baselines=None, min_samples=5):
    """
    Extract active depth zone for a well, apply QC & curve interpolation,
    compute deterministic VSH, PHIT, SW (Eqs. 1-3), align core plugs, and compute
    Amaefule (1993) RQI, PHIZ, FZI (um), and 4-class Reference Hydraulic Rock Types (PRT 1-4).
    """
    params = params or {}
    fitted_baselines = fitted_baselines or {}
    fallback_curves = fitted_baselines.get("fallback_curves") or {}
    rho_ma = float(params.get("rho_ma", 2.65))
    rho_f  = float(params.get("rho_f", 1.00))
    a_arch = float(params.get("a", 1.00))
    m_arch = float(params.get("m", 2.00))
    n_arch = float(params.get("n", 2.00))
    rw     = float(params.get("rw", 0.05))
    vsh_method = str(params.get("vsh_method", "larionov_older")).strip().lower()
    sw_method  = str(params.get("sw_method", "archie")).strip().lower()
    rsh_param  = float(params.get("rsh", 0.0))  # 0 => auto-estimate R_sh as median RT over the top-15% VSH beds

    if not (np.isfinite([rho_ma, rho_f, a_arch, m_arch, n_arch, rw, rsh_param]).all()
            and rho_ma > rho_f > 0 and min(a_arch, m_arch, n_arch, rw) > 0 and rsh_param >= 0):
        raise ValueError("Use finite positive densities with matrix > fluid, positive a, m, n and Rw, and Rsh ≥ 0.")
    if vsh_method not in {"larionov_older", "larionov_tertiary", "linear"} or sw_method not in {"archie", "simandoux"}:
        raise ValueError("Unknown shale volume or water saturation method.")

    df = well_obj["df"]
    cmap = dict(well_obj["curve_map"])
    if curve_overrides:
        for k, v in curve_overrides.items():
            if v == "":
                cmap.pop(k, None)  # Explicitly choose the computed curve.
            elif v in df.columns:
                cmap[k] = v

    ztop = float(zone_top if zone_top is not None else well_obj["zone_top"])
    zbot = float(zone_bot if zone_bot is not None else well_obj["zone_bot"])
    if zbot <= ztop:
        raise ValueError("Zone bottom must be deeper than zone top.")

    sub = df[(df["_DEPTH_"] >= ztop) & (df["_DEPTH_"] <= zbot)].copy().reset_index(drop=True)
    if len(sub) < min_samples:
        raise ValueError(f"{well_obj['well_name']} needs at least {min_samples} samples in the selected zone.")

    depth = sub["_DEPTH_"].values.astype(float)
    n = len(depth)
    req_pts = min(5, max(1, int(min_samples)))

    sonic_masks = {role: np.zeros(n, dtype=bool) for role in ("DTCO", "DTSM")}

    def _get_curve(role, default_val, qc_lo, qc_hi=np.inf):
        if cmap.get(role) in sub.columns:
            s = curve_values(sub, cmap[role], role)
            s = s.where(s.between(qc_lo, qc_hi))
            if s.notna().sum() >= req_pts:
                valid = s.notna().to_numpy()
                if role in sonic_masks:
                    sonic_masks[role] = valid
                return np.interp(depth, depth[valid], s[valid].to_numpy()), True
        fb_val = fallback_curves.get(role, default_val)
        return np.full(n, fb_val, dtype=float), False

    gr, has_gr = _get_curve("GR", 48.0, 0.0, 260.0)
    rhob, has_rhob = _get_curve("RHOB", 2.40, 1.65, 3.2)
    nphi, has_nphi = _get_curve("NPHI", 0.18, -0.03, 0.60)
    rt, has_rt = _get_curve("RT", 4.0, 0.05)
    rxo, has_rxo = _get_curve("RXO", 2.5, 0.05)
    if not has_rxo:
        rxo = np.clip(rt * 0.75, 0.1, 5000.0)
    cali, has_cali = _get_curve("CALI", 8.5, 3.5, 24.0)
    dtco, has_dtco = _get_curve("DTCO", np.nan, 42.0, 190.0)
    dtsm, has_dtsm = _get_curve("DTSM", np.nan, 72.0, 350.0)

    # Rider Ch. 7, PDF p. 87 Eqs. 1–3. P5/P95 are estimated local baselines (fitted on train only in single-well splits).
    vsh, has_vsh = _get_curve("VSH", np.nan, 0.0, 1.0)
    gr_bounds = fitted_baselines.get("gr_bounds")
    if not has_vsh:
        if gr_bounds is not None:
            gr_clean, gr_shale = float(gr_bounds[0]), float(gr_bounds[1])
        else:
            gr_clean, gr_shale = (float(v) for v in np.percentile(gr, [5, 95]))
            if gr_shale == gr_clean:
                gr_clean, gr_shale = float(gr.min()), float(gr.max())
        gr_bounds = (gr_clean, gr_shale)
        igr = (np.clip((gr - gr_clean) / (gr_shale - gr_clean), 0., 1.)
               if gr_shale > gr_clean else np.zeros_like(gr))
        if vsh_method == "larionov_tertiary":
            vsh = 0.083 * (2.0 ** (3.7 * igr) - 1.0)
        elif vsh_method == "linear":
            vsh = igr
        else:
            vsh = 0.33 * (2.0 ** (2.0 * igr) - 1.0)

    # Schlumberger Ch. 5, PDF p. 57 Eq. 5-7b. Crossover is a quick-look gas proxy.
    phit, has_phit = _get_curve("PHIT", np.nan, 0.0001, 0.65)
    phie, has_phie = _get_curve("PHIE", np.nan, 0.0001, 0.65)
    if not has_phit:
        phid = (rho_ma - rhob) / (rho_ma - rho_f)
        if has_rhob and has_nphi:
            phit = np.where(nphi < phid, np.sqrt((phid ** 2 + nphi ** 2) / 2.0), (phid + nphi) / 2.0)
        elif has_rhob:
            phit = phid
        elif has_nphi:
            phit = nphi
        elif has_phie:
            phit = phie.copy()
        else:
            phit = np.full(n, 0.18)
        # A negative apparent porosity cannot define a flow unit.
        valid_phi = (phit > 0) & (phit <= .65)
        if valid_phi.any():
            phit = np.interp(depth, depth[valid_phi], phit[valid_phi])
        elif has_phie:
            phit = phie.copy()
        else:
            raise ValueError("No positive porosity in this interval. Check the logs and density parameters.")
    if not has_phie:
        # No shale-porosity measurement is available. Mark the total-porosity proxy.
        phie = phit.copy()

    # Synthetic sonic fallbacks ONLY when uploaded file lacks measured DTCO or DTSM
    # Volumetrically closed 3-component Wyllie (1956, Eq. 5-1a) / Raymer-Hunt-Gardner (1980, Eq. 5-4):
    # f_ma = (1 - phi_t)*(1 - Vsh), f_sh = (1 - phi_t)*Vsh, f_fl = phi_t => f_ma + f_sh + f_fl == 1.0
    if not has_dtco:
        dt_ma_qtz = 55.5   # Quartz sandstone matrix transit time (us/ft), Schlumberger Table 5-1 PDF p. 51
        dt_sh_dry = 95.0   # ASSUMED compacted-shale transit time (us/ft); Schlumberger PDF p. 52 flags >100 us/ft as
                           # uncompacted. Calibrate to the local shale baseline when possible.
        dt_fl     = 189.0  # Fresh mud filtrate transit time (us/ft), Schlumberger PDF p. 51
        dt_solid  = (1.0 - vsh) * dt_ma_qtz + vsh * dt_sh_dry
        dt_wyllie = (1.0 - phit) * dt_solid + phit * dt_fl
        # Schlumberger PDF p. 53 Eq. 5-4 applies over consolidated-to-37% porosity; above 0.37
        # transition linearly toward fluid slowness (189 us/ft) to prevent 1 - phi/0.67 singularity.
        dt_rhg_37 = dt_solid / (1.0 - 0.37 / 0.67)
        dt_rhg = np.where(
            phit <= 0.37,
            dt_solid / (1.0 - np.minimum(phit, 0.37) / 0.67),
            dt_rhg_37 + ((phit - 0.37) / (1.0 - 0.37)) * np.maximum(dt_fl - dt_rhg_37, 0.0),
        )
        # The 50/50 blend and synthetic slowness bounds are local modelling choices.
        dtco = np.clip(0.5 * (dt_wyllie + dt_rhg), 48.0, 189.0)
    if not has_dtsm:
        vp_ms = 304800.0 / dtco
        vs_ms = np.minimum(greenberg_castagna(vp_ms, vsh), vp_ms / np.sqrt(2.0))
        dtsm = 304800.0 / vs_ms

    # Core Plug alignment (within active depth zone)
    core_d, core_k, core_phi, core_fzi = np.array([]), np.array([]), np.array([]), np.array([])
    core_matched_idx = np.array([], dtype=int)
    core_matched_logk = np.array([], dtype=float)
    core_plug_prt_idx = np.array([], dtype=int)
    core_plug_fzi = np.array([], dtype=float)

    if well_obj.get("core_df") is not None and len(well_obj["core_df"]) > 0:
        cdf = well_obj["core_df"]
        units_per_m = 1.0 / 0.3048 if well_obj["depth_unit"] == "ft" else 1.0
        cmask = cdf["DEPTH"].between(ztop, zbot) & (cdf["CORE_K"] > 0)
        plugs = cdf[cmask].sort_values("DEPTH")
        if len(plugs):
            core_d = plugs["DEPTH"].to_numpy(dtype=float)
            core_k = plugs["CORE_K"].to_numpy(dtype=float)
            core_phi = plugs["CORE_PHI"].to_numpy(dtype=float)
            core_phi = np.where((core_phi > 0) & (core_phi < 1), core_phi, np.nan)
            core_fzi = flow_zone_indicator(core_k, core_phi)
            # Keep the closest measured plug per log sample within 0.50 m.
            matches = {}
            matches_fzi = {}
            for cd, ck, cfzi in zip(core_d, core_k, core_fzi):
                j = int(np.argmin(np.abs(depth - cd)))
                distance = abs(depth[j] - cd)
                if distance <= 0.50 * units_per_m:
                    if j not in matches or distance < matches[j][0]:
                        matches[j] = (distance, np.log10(ck))
                    if np.isfinite(cfzi) and (j not in matches_fzi or distance < matches_fzi[j][0]):
                        matches_fzi[j] = (distance, float(cfzi))
            core_matched_idx = np.array(list(matches), dtype=int)
            core_matched_logk = np.array([v[1] for v in matches.values()], dtype=float)
            core_plug_prt_idx = np.array(list(matches_fzi), dtype=int)
            core_plug_fzi = np.array([v[1] for v in matches_fzi.values()], dtype=float)

    # 3. Water saturation. Use actual supplied SW where valid and model gaps.
    r_sh = None
    if sw_method == "simandoux":
        if rsh_param > 0:
            r_sh = rsh_param
        elif fitted_baselines.get("rsh") is not None:
            r_sh = float(fitted_baselines["rsh"])
        else:
            shale_mask = vsh >= np.percentile(vsh, 85)
            r_sh = float(np.median(rt[shale_mask]))
        r_sh = max(float(r_sh), 1e-4)
        sw = _water_saturation(phie, rt, rw, a_arch, m_arch, n_arch, vsh, r_sh)
    else:
        sw = _water_saturation(phie, rt, rw, a_arch, m_arch, n_arch)
    if cmap.get("SW") in sub.columns:
        supplied = curve_values(sub, cmap["SW"], "SW")
        sw = np.where(supplied.between(0., 1.), supplied, sw)

    # 4. Keep core calibration in the reference target, out of wireline inputs.
    perm_ref, logk_ref, fzi_ref = _reference_flow(depth, phie, vsh, core_d, core_k)

    return {
        "well_id": well_obj["well_id"],
        "well_name": well_obj["well_name"],
        "depth_unit": well_obj["depth_unit"],
        "zone_top": ztop,
        "zone_bot": zbot,
        "DEPTH": depth,
        "GR": gr,
        "GR_BOUNDS": gr_bounds,
        "RHOB": rhob,
        "NPHI": nphi,
        "RT": rt,
        "LOGRT": np.log10(rt),
        "RXO": rxo,
        "CALI": cali,
        "VSH": vsh,
        "PHIT": phit,
        "PHIE": phie,
        "PHIE_IS_PROXY": not has_phie,
        "RSH": r_sh,
        "DTCO_MEASURED": sonic_masks["DTCO"],
        "DTSM_MEASURED": sonic_masks["DTSM"],
        "HAS_DTCO": has_dtco,
        "HAS_DTSM": has_dtsm,
        "SW": sw,
        "DTCO": dtco,
        "DTSM": dtsm,
        "HAS_MEASURED_SONIC": bool(has_dtco and has_dtsm),
        "PERM_REF": perm_ref,
        "LOGK_REF": logk_ref,
        "FZI_REF": fzi_ref,
        "CORE_D": core_d,
        "CORE_K": core_k,
        "CORE_PHI": core_phi,
        "CORE_FZI": core_fzi,
        "CORE_MATCHED_IDX": core_matched_idx,
        "CORE_MATCHED_LOGK": core_matched_logk,
        "CORE_PLUG_PRT_IDX": core_plug_prt_idx,
        "CORE_PLUG_FZI": core_plug_fzi,
        "BS": 8.5,
    }


def assign_fzi_rock_types(prepared_wells, train_keys):
    """
    Determine 3 reference FZI hydraulic flow unit cutoffs from the training well(s)
    and classify every well into reference PRT_REF 1 (Poor), 2 (Moderate), 3 (Good), 4 (Excellent).
    Also classify discrete measured core-plug FZI values (CORE_PLUG_PRT) using the same cutoffs.
    """
    fzi_pool = np.concatenate([prepared_wells[k]["FZI_REF"] for k in train_keys])
    q28, q58, q84 = np.percentile(fzi_pool, [28, 58, 84])
    c1 = float(max(0.25, q28))
    c2 = float(max(c1 + 0.20, q58))
    c3 = float(max(c2 + 0.35, q84))
    cutoffs = (round(c1, 3), round(c2, 3), round(c3, 3))

    for w in prepared_wells.values():
        w["PRT_REF"] = np.digitize(w["FZI_REF"], cutoffs) + 1
        w["FZI_CUTOFFS"] = cutoffs
        if len(w.get("CORE_PLUG_FZI", [])) > 0:
            w["CORE_PLUG_PRT"] = np.digitize(w["CORE_PLUG_FZI"], cutoffs) + 1
        else:
            w["CORE_PLUG_PRT"] = np.array([], dtype=int)
    return cutoffs


# =============================================================================
# 2. VECTORIZED PURE-NUMPY 8-MODEL TRI-PARADIGM AI ENGINE
# =============================================================================
def _build_base_X(w):
    """Strictly the 7 non-elastic main inputs: GR, RHOB, NPHI, log10(RT), VSH, PHIT, SW."""
    return np.column_stack([
        w["GR"], w["RHOB"], w["NPHI"], w["LOGRT"], w["VSH"], w["PHIT"], w["SW"]
    ])


def _build_seq_features(X_std, mode="bilstm", window_size=15):
    """
    Construct fixed rolling/exponential/dot-product depth-window feature representations
    (default L = 15 samples) feeding the pure-NumPy multilayer perceptrons.
    """
    n, d = X_std.shape
    pad = max(2, int(window_size) // 2)
    c = pad
    Xp = np.pad(X_std, ((pad, pad), (0, 0)), mode="edge")
    idx = np.arange(n)[:, None] + np.arange(2 * pad + 1)[None, :]
    W = Xp[idx]  # (n, 2*pad + 1, d)

    if mode == "cnn1d":
        # Local 3-step and 5-step depth filters + bed-boundary vertical derivative
        m3 = W[:, c - 1:c + 2, :].mean(axis=1)
        m5 = W[:, c - 2:c + 3, :].mean(axis=1)
        s5 = W[:, c - 2:c + 3, :].std(axis=1)
        grad = W[:, c + 1, :] - W[:, c - 1, :]
        return np.hstack([X_std, m3, m5, s5, grad])

    elif mode == "bilstm":
        # Forward (shallow->deep) and Backward (deep->shallow) exponentially weighted depth averages
        w_fwd = np.exp(-0.35 * np.arange(c, -1, -1))
        w_fwd /= w_fwd.sum()
        w_bwd = np.exp(-0.35 * np.arange(0, c + 1))
        w_bwd /= w_bwd.sum()
        h_fwd = np.tensordot(W[:, :c + 1, :], w_fwd, axes=([1], [0]))
        h_bwd = np.tensordot(W[:, c:, :], w_bwd, axes=([1], [0]))
        diff_fb = h_bwd - h_fwd
        lo_s, hi_s = max(0, c - 3), min(2 * pad + 1, c + 4)
        loc_std = W[:, lo_s:hi_s, :].std(axis=1)
        return np.hstack([X_std, h_fwd, h_bwd, diff_fb, loc_std])

    elif mode == "cnnlstm":
        # Fixed 3-point binomial depth smoothing + upper/lower bed averages
        conv_loc = 0.25 * W[:, c - 1, :] + 0.50 * W[:, c, :] + 0.25 * W[:, c + 1, :]
        h_up = W[:, max(0, c - 5):c, :].mean(axis=1)
        h_dn = W[:, c + 1:min(2 * pad + 1, c + 6), :].mean(axis=1)
        return np.hstack([conv_loc, h_up, h_dn, h_dn - h_up])

    elif mode == "transformer":
        # Fixed scaled dot-product similarity and contrast context around center sample W[:, c, :]
        q = W[:, c:c + 1, :]
        scores = np.sum(W * q, axis=-1) / np.sqrt(float(d))
        scores = scores - scores.max(axis=1, keepdims=True)
        attn = np.exp(scores)
        attn /= (attn.sum(axis=1, keepdims=True) + 1e-9)
        ctx_sim = np.sum(W * attn[:, :, None], axis=1)

        scores2 = -scores * 0.6
        scores2 -= scores2.max(axis=1, keepdims=True)
        attn2 = np.exp(scores2)
        attn2 /= (attn2.sum(axis=1, keepdims=True) + 1e-9)
        ctx_diff = np.sum(W * attn2[:, :, None], axis=1)
        win_mean = W.mean(axis=1)
        return np.hstack([X_std, ctx_sim, ctx_diff, X_std - win_mean])

    return X_std


# --- Fast Vectorized Decision Tree (Regression & Multi-Class) ---
class _FastTree:
    __slots__ = ("feat", "thr", "left", "right", "val")
    def __init__(self, val):
        self.feat = -1
        self.thr = 0.0
        self.left = None
        self.right = None
        self.val = val


def _fit_reg_tree(X, g, h, depth=5, min_leaf=6, lam=1.5, col_mask=None, n_bins=20):
    val = -np.sum(g) / (np.sum(h) + lam)
    node = _FastTree(val)
    n = len(g)
    if depth <= 0 or n < 2 * min_leaf:
        return node

    G_tot, H_tot = float(np.sum(g)), float(np.sum(h))
    base = (G_tot * G_tot) / (H_tot + lam)
    best_gain = 1e-6
    best_f, best_thr = -1, 0.0
    feats = col_mask if col_mask is not None else range(X.shape[1])

    for f in feats:
        col = X[:, f]
        qs = np.unique(np.quantile(col, np.linspace(0.08, 0.92, n_bins)))
        if len(qs) == 0:
            continue
        # Vectorized threshold evaluation: (n, len(qs))
        cmp = col[:, None] <= qs[None, :]
        n_l = cmp.sum(axis=0)
        n_r = n - n_l
        valid = (n_l >= min_leaf) & (n_r >= min_leaf)
        if not np.any(valid):
            continue
        G_l = (g[:, None] * cmp).sum(axis=0)
        H_l = (h[:, None] * cmp).sum(axis=0)
        G_r = G_tot - G_l
        H_r = H_tot - H_l
        gains = np.where(valid, (G_l * G_l) / (H_l + lam) + (G_r * G_r) / (H_r + lam) - base, -1.0)
        bi = int(np.argmax(gains))
        if gains[bi] > best_gain:
            best_gain = float(gains[bi])
            best_f = int(f)
            best_thr = float(qs[bi])

    if best_f == -1:
        return node
    lm = X[:, best_f] <= best_thr
    node.feat = best_f
    node.thr = best_thr
    node.left = _fit_reg_tree(X[lm], g[lm], h[lm], depth - 1, min_leaf, lam, col_mask, n_bins)
    node.right = _fit_reg_tree(X[~lm], g[~lm], h[~lm], depth - 1, min_leaf, lam, col_mask, n_bins)
    return node


def _pred_tree(node, X):
    out = np.empty(len(X), dtype=float)
    def _walk(nd, idx):
        if nd.feat == -1 or len(idx) == 0:
            out[idx] = nd.val
            return
        lm = X[idx, nd.feat] <= nd.thr
        _walk(nd.left, idx[lm])
        _walk(nd.right, idx[~lm])
    _walk(node, np.arange(len(X)))
    return out


class PureXGBRegressor:
    def __init__(self, n_estimators=75, max_depth=5, lr=0.08, lam=1.5, subsample=0.85, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.lam = lam
        self.subsample = subsample
        self.seed = seed
        self.base = 0.0
        self.trees = []

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.base = float(np.mean(y))
        pred = np.full(len(y), self.base)
        h_all = np.ones(len(y), dtype=float)
        self.trees = []
        n = len(y)
        m_sub = max(12, int(self.subsample * n))
        for _ in range(self.n_estimators):
            g = pred - y
            sub_idx = rng.choice(n, size=m_sub, replace=False) if m_sub < n else np.arange(n)
            cols = rng.choice(X.shape[1], size=max(3, int(0.8 * X.shape[1])), replace=False)
            tr = _fit_reg_tree(X[sub_idx], g[sub_idx], h_all[sub_idx],
                               depth=self.max_depth, min_leaf=max(4, n // 65), lam=self.lam, col_mask=cols)
            pred += self.lr * _pred_tree(tr, X)
            self.trees.append(tr)
        return self

    def predict(self, X):
        p = np.full(len(X), self.base)
        for tr in self.trees:
            p += self.lr * _pred_tree(tr, X)
        return p


class PureXGBClassifier:
    def __init__(self, n_classes=4, n_estimators=55, max_depth=4, lr=0.10, lam=1.5, seed=42):
        self.n_classes = n_classes
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.lam = lam
        self.seed = seed
        self.trees = []  # list of [tree_c0 .. tree_cK]

    @staticmethod
    def _softmax(logits):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(axis=1, keepdims=True) + 1e-12)

    def fit(self, X, y_int):
        rng = np.random.default_rng(self.seed)
        n = len(y_int)
        Y_oh = np.eye(self.n_classes)[y_int]
        logits = np.zeros((n, self.n_classes), dtype=float)
        self.trees = []
        for _ in range(self.n_estimators):
            probs = self._softmax(logits)
            round_trees = []
            cols = rng.choice(X.shape[1], size=max(3, int(0.8 * X.shape[1])), replace=False)
            for c in range(self.n_classes):
                g = probs[:, c] - Y_oh[:, c]
                h = np.maximum(probs[:, c] * (1.0 - probs[:, c]), 0.04)
                tr = _fit_reg_tree(X, g, h, depth=self.max_depth,
                                   min_leaf=max(5, n // 70), lam=self.lam, col_mask=cols)
                logits[:, c] += self.lr * _pred_tree(tr, X)
                round_trees.append(tr)
            self.trees.append(round_trees)
        return self

    def predict_proba(self, X):
        logits = np.zeros((len(X), self.n_classes), dtype=float)
        for round_trees in self.trees:
            for c, tr in enumerate(round_trees):
                logits[:, c] += self.lr * _pred_tree(tr, X)
        return self._softmax(logits)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


class PureRFRegressor:
    def __init__(self, n_estimators=40, max_depth=8, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.y_mean = 0.0
        self.trees = []

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.y_mean = float(np.mean(y))
        yc = y - self.y_mean
        self.trees = []
        for _ in range(self.n_estimators):
            b_idx = rng.choice(n, size=n, replace=True)
            cols = rng.choice(X.shape[1], size=max(2, int(0.65 * X.shape[1])), replace=False)
            # Centered y with h=1, lam=1e-9 yields exact unshrunk CART variance-reduction & leaf mean
            tr = _fit_reg_tree(X[b_idx], -yc[b_idx], np.ones(n), depth=self.max_depth,
                               min_leaf=max(4, n // 75), lam=1e-9, col_mask=cols)
            self.trees.append(tr)
        return self

    def predict(self, X):
        preds = np.column_stack([_pred_tree(tr, X) for tr in self.trees])
        return self.y_mean + preds.mean(axis=1)


class PureRFClassifier:
    def __init__(self, n_classes=4, n_estimators=40, max_depth=8, seed=42):
        self.n_classes = n_classes
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.class_forests = []

    def fit(self, X, y_int):
        Y_oh = np.eye(self.n_classes)[y_int]
        self.class_forests = []
        for c in range(self.n_classes):
            rf_c = PureRFRegressor(n_estimators=self.n_estimators, max_depth=self.max_depth, seed=self.seed + c)
            rf_c.fit(X, Y_oh[:, c])
            self.class_forests.append(rf_c)
        return self

    def predict_proba(self, X):
        raw = np.clip(np.column_stack([rf.predict(X) for rf in self.class_forests]), 1e-4, None)
        return raw / raw.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# --- Pure-NumPy Deep Neural MLP / Sequence / Attention Learner (Adam Optimizer) ---
class PureAdamMLP:
    """2-hidden-layer GELU/ReLU Neural Network trained with Adam + L2 weight decay."""
    def __init__(self, hidden1=64, hidden2=32, epochs=130, lr=0.008, wd=1e-3, task="reg", n_out=1, seed=42):
        self.h1 = hidden1
        self.h2 = hidden2
        self.epochs = epochs
        self.lr = lr
        self.wd = wd
        self.task = task
        self.n_out = n_out
        self.seed = seed
        self.params = {}

    @staticmethod
    def _act(z):
        # Smooth leaky ReLU / GELU-like nonlinearity
        return np.where(z > 0, z, 0.12 * z)

    @staticmethod
    def _dact(z):
        return np.where(z > 0, 1.0, 0.12)

    @staticmethod
    def _softmax(z):
        s = z - z.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / (e.sum(axis=1, keepdims=True) + 1e-12)

    def fit(self, X, Y):
        rng = np.random.default_rng(self.seed)
        n, din = X.shape
        if self.task == "reg" and Y.ndim == 1:
            Y_mat = Y[:, None]
        elif self.task == "cls":
            Y_mat = np.eye(self.n_out)[Y]
        else:
            Y_mat = Y

        dout = Y_mat.shape[1]
        self.y_mean = Y_mat.mean(axis=0, keepdims=True) if self.task == "reg" else np.zeros((1, dout))
        self.y_std = (Y_mat.std(axis=0, keepdims=True) + 1e-6) if self.task == "reg" else np.ones((1, dout))
        Yt = (Y_mat - self.y_mean) / self.y_std if self.task == "reg" else Y_mat

        W1 = rng.normal(0, np.sqrt(2.0 / din), (din, self.h1))
        b1 = np.zeros((1, self.h1))
        W2 = rng.normal(0, np.sqrt(2.0 / self.h1), (self.h1, self.h2))
        b2 = np.zeros((1, self.h2))
        W3 = rng.normal(0, np.sqrt(1.0 / self.h2), (self.h2, dout))
        b3 = np.zeros((1, dout))

        weights = [W1, b1, W2, b2, W3, b3]
        m_st = [np.zeros_like(w) for w in weights]
        v_st = [np.zeros_like(w) for w in weights]
        bsize = min(128, max(24, n // 4))
        step = 0

        for ep in range(self.epochs):
            perm = rng.permutation(n)
            lr_ep = self.lr * (0.985 ** (ep // 8))
            for s in range(0, n, bsize):
                bi = perm[s:s + bsize]
                xb, yb = X[bi], Yt[bi]
                nb = float(len(bi))
                step += 1

                z1 = xb @ weights[0] + weights[1]
                a1 = self._act(z1)
                z2 = a1 @ weights[2] + weights[3]
                a2 = self._act(z2)
                out = a2 @ weights[4] + weights[5]

                if self.task == "cls":
                    prob = self._softmax(out)
                    dout_g = (prob - yb) / nb
                else:
                    dout_g = 2.0 * (out - yb) / nb

                dW3 = a2.T @ dout_g + self.wd * weights[4]
                db3 = dout_g.sum(axis=0, keepdims=True)
                da2 = dout_g @ weights[4].T
                dz2 = da2 * self._dact(z2)
                dW2 = a1.T @ dz2 + self.wd * weights[2]
                db2 = dz2.sum(axis=0, keepdims=True)
                da1 = dz2 @ weights[2].T
                dz1 = da1 * self._dact(z1)
                dW1 = xb.T @ dz1 + self.wd * weights[0]
                db1 = dz1.sum(axis=0, keepdims=True)

                grads = [dW1, db1, dW2, db2, dW3, db3]
                for i in range(6):
                    g_clip = np.clip(grads[i], -2.0, 2.0)
                    m_st[i] = 0.9 * m_st[i] + 0.1 * g_clip
                    v_st[i] = 0.999 * v_st[i] + 0.001 * (g_clip * g_clip)
                    mh = m_st[i] / (1.0 - 0.9 ** step)
                    vh = v_st[i] / (1.0 - 0.999 ** step)
                    weights[i] -= lr_ep * mh / (np.sqrt(vh) + 1e-8)

        self.weights = weights
        return self

    def _forward(self, X):
        z1 = X @ self.weights[0] + self.weights[1]
        a1 = self._act(z1)
        z2 = a1 @ self.weights[2] + self.weights[3]
        a2 = self._act(z2)
        return a2 @ self.weights[4] + self.weights[5]

    def predict(self, X):
        raw = self._forward(X)
        if self.task == "cls":
            return np.argmax(self._softmax(raw), axis=1)
        res = raw * self.y_std + self.y_mean
        return res[:, 0] if res.shape[1] == 1 else res

    def predict_proba(self, X):
        return self._softmax(self._forward(X))


# =============================================================================
# 3. METRICS & SHAP ATTRIBUTION HELPERS
# =============================================================================
def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    # For constant targets use the finite scoring convention, 1 for exact and 0 otherwise.
    if np.ptp(y_true) == 0:
        r2 = float(np.array_equal(y_true, y_pred))
    else:
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)
    return {"R2": round(r2, 4), "RMSE": round(rmse, 3), "MAE": round(mae, 3)}


def sonic_violation_rates(dtco, dtsm):
    """Separate non-physical Vs >= Vp from negative Poisson ratios (Zoback Ch. 3).

    Isotropic thermodynamic stability (K > 0, G > 0) requires Vp > sqrt(4/3)*Vs > Vs
    (dtco < dtsm), so degenerate dtco >= dtsm is a velocity-ordering violation.
    Non-negative Poisson's ratio (nu_dyn >= 0) requires DTSM >= sqrt(2)*DTCO.
    """
    dtco_a = np.asarray(dtco, dtype=float)
    dtsm_a = np.asarray(dtsm, dtype=float)
    reversed_velocity = dtco_a >= dtsm_a
    negative_nu = (dtco_a < dtsm_a) & (np.sqrt(2.0) * dtco_a - dtsm_a > 1e-9)
    return tuple(round(float(mask.mean() * 100), 2) for mask in (reversed_velocity, negative_nu))


def classification_metrics(y_true, y_pred, n_classes=4):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = max(len(y_true), 1)
    acc = float(np.mean(y_true == y_pred))

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < n_classes and 0 <= yp < n_classes:
            cm[yt, yp] += 1

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, (cm / np.maximum(row_sums, 1)) * 100.0, 0.0)

    precs, recs, f1s, supports = [], [], [], []
    for c in range(n_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        sup = float(cm[c, :].sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        supports.append(sup)

    # Macro scores include classes appearing only in predictions.
    present = np.flatnonzero(cm.sum(axis=0) + cm.sum(axis=1))
    macro_p = float(np.mean([precs[i] for i in present]))
    macro_r = float(np.mean([recs[i] for i in present]))
    macro_f1 = float(np.mean([f1s[i] for i in present]))
    weighted_f1 = float(np.sum([f1s[i] * supports[i] for i in range(n_classes)]) / n)

    # Cohen's Kappa
    pe = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / float(n * n)
    kappa = (acc - pe) / max(1.0 - pe, 1e-9)

    return {
        "Accuracy": round(acc * 100.0, 1),
        "Weighted_F1": round(weighted_f1 * 100.0, 1),
        "Macro_Precision": round(macro_p * 100.0, 1),
        "Macro_Recall": round(macro_r * 100.0, 1),
        "Macro_F1": round(macro_f1 * 100.0, 1),
        "Kappa": round(float(kappa), 3),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_norm": np.round(cm_norm, 1).tolist(),
    }


def compute_marginal_shap(predict_fn, X_eval, n_draws=12, seed=42):
    """
    Fast Monte-Carlo interventional Shapley attribution across the 7 main features.
    Returns (shap_values_matrix [N_sub, 7], mean_abs_shap [7], X_sub [N_sub, 7]).
    """
    rng = np.random.default_rng(seed)
    n = len(X_eval)
    sub_idx = np.linspace(0, n - 1, min(n, 220)).astype(int)
    Xs = X_eval[sub_idx]
    bg_idx = rng.choice(n, size=min(n, 60), replace=False)
    Xbg = X_eval[bg_idx]

    m = Xs.shape[1]
    phi = np.zeros((len(Xs), m), dtype=float)

    for _ in range(n_draws):
        bg_row = Xbg[rng.integers(0, len(Xbg), size=len(Xs))]
        order = np.array([rng.permutation(m) for _ in range(len(Xs))])
        cur = bg_row.copy()
        prev_pred = predict_fn(cur)
        for pos in range(m):
            f_idx = order[:, pos]
            rows = np.arange(len(Xs))
            cur[rows, f_idx] = Xs[rows, f_idx]
            new_pred = predict_fn(cur)
            diff = new_pred - prev_pred
            for j in range(m):
                mj = (f_idx == j)
                if np.any(mj):
                    phi[mj, j] += diff[mj]
            prev_pred = new_pred

    phi /= float(n_draws)
    mean_abs = np.mean(np.abs(phi), axis=0)
    return phi, mean_abs, Xs


# =============================================================================
# 4. END-TO-END MULTI-WELL COMPUTATION ORCHESTRATOR
# =============================================================================
def run_full_reservoir_pipeline(wells_raw, selected_configs, petrophys_params=None,
                                progress_cb=None, model_filter=None, window_size=15, seed_offset=0):
    """
    Execute the complete property-specific petrophysics + FZI + 8-model AI + SHAP +
    field propagation pipeline on the user's selected K wells.
    """
    def _prog(pct, msg):
        if progress_cb:
            progress_cb(pct, msg)

    active_configs = [cfg for cfg in selected_configs if cfg.get("well_id") in {w["well_id"] for w in wells_raw}]
    if not active_configs:
        raise ValueError("No valid wells selected for computation.")

    active_models = list(MODEL_ORDER)
    if model_filter:
        wanted = set(model_filter)
        active_models = [(p, m) for p, m in MODEL_ORDER if m in wanted]
        if not active_models:
            raise ValueError(f"Unknown model filter: {model_filter}")

    _prog(6, f"Initializing petrophysical QC across {len(active_configs)} selected well(s)...")
    raw_by_id = {w["well_id"]: w for w in wells_raw}

    prepared = {}
    roles = {}
    single_well_mode = (len(active_configs) == 1)

    if single_well_mode:
        # Split raw DataFrame & core plugs at 78% depth boundary FIRST so zero held-out
        # readings enter training curve interpolation, GR/Rsh baselines, or core blending.
        cfg = active_configs[0]
        only_id = cfg["well_id"]
        raw_w = raw_by_id[only_id]
        ztop = float(cfg.get("zone_top") if cfg.get("zone_top") is not None else raw_w["zone_top"])
        zbot = float(cfg.get("zone_bot") if cfg.get("zone_bot") is not None else raw_w["zone_bot"])
        if zbot <= ztop:
            raise ValueError("Zone bottom must be deeper than zone top.")
        overrides = cfg.get("curve_overrides")

        sub_raw = raw_w["df"][(raw_w["df"]["_DEPTH_"] >= ztop) & (raw_w["df"]["_DEPTH_"] <= zbot)].copy().reset_index(drop=True)
        sub_raw.attrs = dict(raw_w["df"].attrs)
        n0 = len(sub_raw)
        if n0 < 10:
            raise ValueError(f"{raw_w['well_name']} needs at least 10 samples in the selected zone for a 78%/22% split.")
        split_pt = int(0.78 * n0)

        df_tr = sub_raw.iloc[:split_pt].copy().reset_index(drop=True)
        df_tr.attrs = dict(raw_w["df"].attrs)
        df_te = sub_raw.iloc[split_pt:].copy().reset_index(drop=True)
        df_te.attrs = dict(raw_w["df"].attrs)

        d_tr_max = float(df_tr["_DEPTH_"].iloc[-1])
        d_te_min = float(df_te["_DEPTH_"].iloc[0])

        core_tr, core_te = None, None
        if raw_w.get("core_df") is not None and len(raw_w["core_df"]) > 0:
            core_tr = raw_w["core_df"][raw_w["core_df"]["DEPTH"] <= d_tr_max].copy().reset_index(drop=True)
            core_te = raw_w["core_df"][raw_w["core_df"]["DEPTH"] >= d_te_min].copy().reset_index(drop=True)

        raw_tr_obj = {
            **raw_w,
            "well_id": only_id + "_TR",
            "well_name": f"{raw_w['well_name']} (Train Interval)",
            "df": df_tr,
            "core_df": core_tr,
            "zone_top": float(df_tr["_DEPTH_"].iloc[0]),
            "zone_bot": d_tr_max,
        }
        train_w = prepare_well_petrophysics(
            raw_tr_obj, raw_tr_obj["zone_top"], raw_tr_obj["zone_bot"],
            petrophys_params, overrides, min_samples=5
        )

        # Fit preprocessing baselines strictly on training slice and apply to held-out slice
        fitted_for_test = {
            "gr_bounds": train_w["GR_BOUNDS"],
            "rsh": train_w["RSH"],
            "fallback_curves": {
                k: float(train_w[k][-1])
                for k in ("GR", "RHOB", "NPHI", "RT", "RXO", "CALI", "DTCO", "DTSM")
                if np.isfinite(train_w[k][-1])
            },
        }
        raw_te_obj = {
            **raw_w,
            "well_id": only_id + "_TE",
            "well_name": f"{raw_w['well_name']} (Validation Interval)",
            "df": df_te,
            "core_df": core_te,
            "zone_top": d_te_min,
            "zone_bot": float(df_te["_DEPTH_"].iloc[-1]),
        }
        test_w = prepare_well_petrophysics(
            raw_te_obj, raw_te_obj["zone_top"], raw_te_obj["zone_bot"],
            petrophys_params, overrides, fitted_baselines=fitted_for_test, min_samples=2
        )

        # Reconstruct combined display record strictly by concatenating isolated train_w + test_w
        w0 = dict(train_w)
        w0["well_id"] = only_id
        w0["well_name"] = raw_w["well_name"]
        w0["zone_top"] = train_w["zone_top"]
        w0["zone_bot"] = test_w["zone_bot"]
        for k in ["DEPTH", "GR", "RHOB", "NPHI", "RT", "LOGRT", "RXO", "CALI",
                  "VSH", "PHIT", "PHIE", "SW", "DTCO", "DTSM", "PERM_REF", "LOGK_REF", "FZI_REF",
                  "DTCO_MEASURED", "DTSM_MEASURED"]:
            w0[k] = np.concatenate([train_w[k], test_w[k]])
        w0["HAS_DTCO"] = bool(train_w["HAS_DTCO"] or test_w["HAS_DTCO"])
        w0["HAS_DTSM"] = bool(train_w["HAS_DTSM"] or test_w["HAS_DTSM"])
        w0["HAS_MEASURED_SONIC"] = bool(w0["HAS_DTCO"] and w0["HAS_DTSM"])
        w0["CORE_D"] = np.concatenate([train_w["CORE_D"], test_w["CORE_D"]])
        w0["CORE_K"] = np.concatenate([train_w["CORE_K"], test_w["CORE_K"]])
        w0["CORE_PHI"] = np.concatenate([train_w["CORE_PHI"], test_w["CORE_PHI"]])
        w0["CORE_FZI"] = np.concatenate([train_w["CORE_FZI"], test_w["CORE_FZI"]])
        w0["CORE_MATCHED_IDX"] = np.concatenate([train_w["CORE_MATCHED_IDX"], test_w["CORE_MATCHED_IDX"] + split_pt])
        w0["CORE_MATCHED_LOGK"] = np.concatenate([train_w["CORE_MATCHED_LOGK"], test_w["CORE_MATCHED_LOGK"]])
        w0["CORE_PLUG_PRT_IDX"] = np.concatenate([train_w["CORE_PLUG_PRT_IDX"], test_w["CORE_PLUG_PRT_IDX"] + split_pt])
        w0["CORE_PLUG_FZI"] = np.concatenate([train_w["CORE_PLUG_FZI"], test_w["CORE_PLUG_FZI"]])

        prepared[only_id] = w0
        roles[only_id] = "single_split"
        prepared_eval = {train_w["well_id"]: train_w, test_w["well_id"]: test_w}
        train_ids = [train_w["well_id"]]
        test_id = test_w["well_id"]
        prop_ids = []
        assign_fzi_rock_types({**prepared, **prepared_eval}, train_ids)
    else:
        for cfg in active_configs:
            wid = cfg["well_id"]
            role = cfg.get("role", "propagation")
            ztop = cfg.get("zone_top")
            zbot = cfg.get("zone_bot")
            overrides = cfg.get("curve_overrides")
            pw = prepare_well_petrophysics(raw_by_id[wid], ztop, zbot, petrophys_params, overrides)
            prepared[wid] = pw
            roles[wid] = role

        train_ids = [wid for wid, r in roles.items() if r == "train"]
        test_candidates = [wid for wid, r in roles.items() if r == "blind_test"]

        if not train_ids:
            train_ids = [next((wid for wid in prepared if wid not in test_candidates), next(iter(prepared)))]
        test_id = next((wid for wid in test_candidates if wid not in train_ids), None)
        if test_id is None:
            test_id = next((wid for wid in prepared if wid not in train_ids), None)
        if test_id is None:
            test_id = train_ids.pop()
        prop_ids = [wid for wid in prepared if wid not in train_ids and wid != test_id]

        # Enforce distinct well identities and log fingerprints across train / validation / propagation splits
        def _well_identity(wid):
            rw = raw_by_id[wid]
            nk = rw.get("norm_key") or _norm_key(rw.get("well_name", "")) or wid
            fp = rw.get("log_fingerprint") or compute_log_fingerprint(rw["df"], rw["curve_map"])
            return nk, fp

        tr_nks = {_well_identity(wid)[0] for wid in train_ids}
        tr_fps = {_well_identity(wid)[1] for wid in train_ids}
        for eval_wid in [test_id] + prop_ids:
            enk, efp = _well_identity(eval_wid)
            if enk in tr_nks or efp in tr_fps:
                raise ValueError(
                    f"Well '{raw_by_id[eval_wid]['well_name']}' shares identity or identical log records "
                    "with a training well. Assign distinct physical wells to train and validation splits."
                )

        roles = {wid: ("train" if wid in train_ids else "blind_test" if wid == test_id else "propagation")
                 for wid in prepared}
        prepared_eval = prepared
        assign_fzi_rock_types(prepared_eval, train_ids)

    _prog(16, "Completed FZI hydraulic flow unit rock typing (PRT_REF 1–4). Scaling non-elastic input logs...")

    # Assemble training & validation matrices
    X_tr_raw = np.vstack([_build_base_X(prepared_eval[k]) for k in train_ids])
    y_dtco_tr = np.concatenate([prepared_eval[k]["DTCO"] for k in train_ids])
    y_dtsm_tr = np.concatenate([prepared_eval[k]["DTSM"] for k in train_ids])
    y_prt_tr  = np.concatenate([prepared_eval[k]["PRT_REF"] - 1 for k in train_ids])

    # Exclude missing/interpolated target readings from supervised sonic training whenever measured sonic exists
    co_tr_valid = np.concatenate([
        prepared_eval[k]["DTCO_MEASURED"] if prepared_eval[k]["HAS_DTCO"]
        else np.ones(len(prepared_eval[k]["DEPTH"]), dtype=bool)
        for k in train_ids
    ])
    sm_tr_valid = np.concatenate([
        prepared_eval[k]["DTSM_MEASURED"] if prepared_eval[k]["HAS_DTSM"]
        else np.ones(len(prepared_eval[k]["DEPTH"]), dtype=bool)
        for k in train_ids
    ])
    both_tr_valid = co_tr_valid & sm_tr_valid
    if not both_tr_valid.any():
        both_tr_valid = co_tr_valid | sm_tr_valid
    if not both_tr_valid.any():
        both_tr_valid = np.ones(len(X_tr_raw), dtype=bool)

    # Permeability training target: use core-calibrated continuous + weighted core plugs where available
    y_perm_tr_list, X_perm_tr_list = [], []
    has_any_train_core = False
    for k in train_ids:
        wk = prepared_eval[k]
        Xk = _build_base_X(wk)
        X_perm_tr_list.append(Xk)
        y_perm_tr_list.append(wk["LOGK_REF"])
        if len(wk["CORE_MATCHED_IDX"]) >= 5:
            has_any_train_core = True
            # Upweight verified laboratory core plugs 3x
            for _ in range(3):
                X_perm_tr_list.append(Xk[wk["CORE_MATCHED_IDX"]])
                y_perm_tr_list.append(wk["CORE_MATCHED_LOGK"])
    X_perm_tr_raw = np.vstack(X_perm_tr_list)
    y_perm_tr = np.concatenate(y_perm_tr_list)

    # Fit StandardScaler strictly on Training Well(s) (zero blind leakage!)
    mu_x = X_tr_raw.mean(axis=0, keepdims=True)
    sd_x = X_tr_raw.std(axis=0, keepdims=True) + 1e-6

    def _scale(X):
        return np.clip((X - mu_x) / sd_x, -4.2, 4.2)

    X_tr_s = _scale(X_tr_raw)
    X_perm_tr_s = _scale(X_perm_tr_raw)

    w_test = prepared_eval[test_id]
    X_te_raw = _build_base_X(w_test)
    X_te_s = _scale(X_te_raw)
    y_dtco_te = w_test["DTCO"]
    y_dtsm_te = w_test["DTSM"]
    y_prt_te  = w_test["PRT_REF"] - 1
    co_mask = w_test["DTCO_MEASURED"]
    sm_mask = w_test["DTSM_MEASURED"]
    # A synthetic-only target can be compared to its reference, never to a measurement.
    co_eval = co_mask if co_mask.any() else np.ones_like(co_mask)
    sm_eval = sm_mask if sm_mask.any() else np.ones_like(sm_mask)

    # Validation permeability evaluation: strictly on verified laboratory core plugs if >= 8 plugs exist!
    eval_on_core_plugs = len(w_test["CORE_MATCHED_IDX"]) >= 8
    if eval_on_core_plugs:
        perm_eval_idx = w_test["CORE_MATCHED_IDX"]
        y_perm_te = w_test["CORE_MATCHED_LOGK"]
    else:
        perm_eval_idx = np.arange(len(X_te_s))
        y_perm_te = w_test["LOGK_REF"]

    # Build fixed depth-window feature matrices independently per well
    per_well = [_scale(_build_base_X(prepared_eval[k])) for k in train_ids]
    seq_tr = {"tab": X_tr_s}
    for kind in ("cnn1d", "bilstm", "cnnlstm", "transformer"):
        seq_tr[kind] = np.vstack([_build_seq_features(x, kind, window_size=window_size) for x in per_well])
    seq_te = {
        "tab": X_te_s,
        "cnn1d": _build_seq_features(X_te_s, "cnn1d", window_size=window_size),
        "bilstm": _build_seq_features(X_te_s, "bilstm", window_size=window_size),
        "cnnlstm": _build_seq_features(X_te_s, "cnnlstm", window_size=window_size),
        "transformer": _build_seq_features(X_te_s, "transformer", window_size=window_size),
    }

    # For continuous permeability sequence models, fit on continuous sequence windows of train wells
    X_tr_cont_bilstm = seq_tr["bilstm"]
    y_perm_tr_cont = np.concatenate([prepared_eval[k]["LOGK_REF"] for k in train_ids])

    # Physics-informed auxiliary features calibrated strictly on measured training sonic samples:
    vp_tr_ms = 304800.0 / y_dtco_tr[co_tr_valid]
    a_gard_cal = float(np.median(X_tr_raw[co_tr_valid, 1] / (vp_tr_ms ** 0.25)))
    a_gard_cal = float(np.clip(a_gard_cal, 0.22, 0.38))
    SQRT2 = float(np.sqrt(2.0))
    INV_SQRT2 = 1.0 / SQRT2

    def _piml_features(X_raw_mat, X_seq_mat):
        rh = X_raw_mat[:, 1]
        phi_m = X_raw_mat[:, 5]
        vsh_m = X_raw_mat[:, 4]
        vp_gard = np.clip((rh / a_gard_cal) ** 4.0, 2100.0, 5900.0)
        dt_solid = (1.0 - vsh_m) * 55.5 + vsh_m * 95.0
        dt_wyllie_closed = (1.0 - phi_m) * dt_solid + phi_m * 189.0
        dtco_gard = 0.55 * (304800.0 / vp_gard) + 0.45 * dt_wyllie_closed
        vp_eff = 304800.0 / np.clip(dtco_gard, 48.0, 150.0)
        vs_gc = greenberg_castagna(vp_eff, vsh_m)
        vs_gc = np.clip(vs_gc, 900.0, vp_eff * INV_SQRT2)
        dtsm_gc = 304800.0 / vs_gc
        g_norm = np.clip((dtco_gard - 78.0) / 18.0, -3.5, 3.5)
        gc_norm = np.clip((dtsm_gc - 140.0) / 30.0, -3.5, 3.5)
        return np.column_stack([X_seq_mat, g_norm, gc_norm]), dtco_gard, dtsm_gc

    X_piml_tr, dtco_g_tr, dtsm_gc_tr = _piml_features(X_tr_raw, seq_tr["cnnlstm"])
    X_piml_te, dtco_g_te, dtsm_gc_te = _piml_features(X_te_raw, seq_te["cnnlstm"])

    # -------------------------------------------------------------------------
    # TRAIN ALL 8 MODELS ACROSS SONIC (DTCO, DTSM), PERMEABILITY (log10 K) & PRT (1-4)
    # -------------------------------------------------------------------------
    sonic_benchmarks = []
    perm_benchmarks = []
    prt_benchmarks = []

    trained_sonic = {}
    trained_perm = {}
    trained_prt = {}

    # Subsample cap for ultra-fast neural/tree training if massive LAS uploaded (> 4500 rows)
    max_tr = 3800
    def _cap_idx(mask_bool, cap):
        valid_idx = np.flatnonzero(mask_bool)
        if len(valid_idx) > cap:
            return valid_idx[np.linspace(0, len(valid_idx) - 1, cap).astype(int)]
        return valid_idx

    tr_sub = _cap_idx(np.ones(len(X_tr_s), dtype=bool), max_tr)
    tr_sub_co = _cap_idx(co_tr_valid, max_tr)
    tr_sub_sm = _cap_idx(sm_tr_valid, max_tr)
    tr_sub_sonic = _cap_idx(both_tr_valid, max_tr)
    if len(X_perm_tr_s) > max_tr + 1600:
        perm_sub = np.linspace(0, len(X_perm_tr_s) - 1, max_tr + 1600).astype(int)
    else:
        perm_sub = np.arange(len(X_perm_tr_s))

    wanted_names = {m for _, m in active_models}
    so = int(seed_offset)

    _prog(28, "Training NumPy tree ensemble models (Gradient Boosted Trees & Random Forest)...")
    # 1. NumPy Gradient Boosted Trees (also always fit when full 8-model suite runs so SHAP explains it)
    need_gbt = ("NumPy Gradient Boosted Trees" in wanted_names) or (model_filter is None)
    xgb_dtco = xgb_dtsm = xgb_perm = xgb_prt = None
    if need_gbt:
        xgb_dtco = PureXGBRegressor(n_estimators=85, max_depth=5, lr=0.08, lam=1.4, seed=42 + so).fit(seq_tr["tab"][tr_sub_co], y_dtco_tr[tr_sub_co])
        xgb_dtsm = PureXGBRegressor(n_estimators=85, max_depth=5, lr=0.08, lam=1.4, seed=43 + so).fit(seq_tr["tab"][tr_sub_sm], y_dtsm_tr[tr_sub_sm])
        xgb_perm = PureXGBRegressor(n_estimators=80, max_depth=5, lr=0.07, lam=1.6, seed=44 + so).fit(X_perm_tr_s[perm_sub], y_perm_tr[perm_sub])
        xgb_prt  = PureXGBClassifier(n_classes=4, n_estimators=55, max_depth=4, lr=0.10, seed=45 + so).fit(seq_tr["tab"][tr_sub], y_prt_tr[tr_sub])
        trained_sonic["NumPy Gradient Boosted Trees"] = ("tab", lambda X: (xgb_dtco.predict(X), xgb_dtsm.predict(X)), xgb_dtco, xgb_dtsm)
        trained_perm["NumPy Gradient Boosted Trees"]  = ("tab", lambda X: xgb_perm.predict(X), xgb_perm)
        trained_prt["NumPy Gradient Boosted Trees"]   = ("tab", lambda X: xgb_prt.predict(X), xgb_prt.predict_proba)

    # 2. NumPy Random Forest
    if "NumPy Random Forest" in wanted_names:
        rf_dtco = PureRFRegressor(n_estimators=42, max_depth=9, seed=51 + so).fit(seq_tr["tab"][tr_sub_co], y_dtco_tr[tr_sub_co])
        rf_dtsm = PureRFRegressor(n_estimators=42, max_depth=9, seed=52 + so).fit(seq_tr["tab"][tr_sub_sm], y_dtsm_tr[tr_sub_sm])
        rf_perm = PureRFRegressor(n_estimators=42, max_depth=8, seed=53 + so).fit(X_perm_tr_s[perm_sub], y_perm_tr[perm_sub])
        rf_prt  = PureRFClassifier(n_classes=4, n_estimators=36, max_depth=8, seed=54 + so).fit(seq_tr["tab"][tr_sub], y_prt_tr[tr_sub])
        trained_sonic["NumPy Random Forest"] = ("tab", lambda X: (rf_dtco.predict(X), rf_dtsm.predict(X)), rf_dtco, rf_dtsm)
        trained_perm["NumPy Random Forest"]  = ("tab", lambda X: rf_perm.predict(X), rf_perm)
        trained_prt["NumPy Random Forest"]   = ("tab", lambda X: rf_prt.predict(X), rf_prt.predict_proba)

    _prog(45, "Training fixed depth-window NumPy MLPs (Exp-Window, Attention-Window, Multi-Task, Smoothed, Multi-Scale)...")
    # 3. MLP (Bidirectional Exp. Window)
    if "MLP (Bidirectional Exp. Window)" in wanted_names:
        bilstm_sonic = PureAdamMLP(72, 36, epochs=135, lr=0.007, wd=1.5e-3, task="reg", n_out=2, seed=61 + so).fit(
            seq_tr["bilstm"][tr_sub_sonic], np.column_stack([y_dtco_tr[tr_sub_sonic], y_dtsm_tr[tr_sub_sonic]])
        )
        bilstm_perm = PureAdamMLP(72, 36, epochs=145, lr=0.007, wd=1.5e-3, task="reg", n_out=1, seed=62 + so).fit(
            X_tr_cont_bilstm[tr_sub], y_perm_tr_cont[tr_sub]
        )
        bilstm_prt = PureAdamMLP(72, 36, epochs=135, lr=0.007, wd=1.5e-3, task="cls", n_out=4, seed=63 + so).fit(
            seq_tr["bilstm"][tr_sub], y_prt_tr[tr_sub]
        )
        trained_sonic["MLP (Bidirectional Exp. Window)"] = ("bilstm", lambda X: (bilstm_sonic.predict(X)[:, 0], bilstm_sonic.predict(X)[:, 1]), None, None)
        trained_perm["MLP (Bidirectional Exp. Window)"]  = ("bilstm", lambda X: bilstm_perm.predict(X), bilstm_perm)
        trained_prt["MLP (Bidirectional Exp. Window)"]   = ("bilstm", lambda X: bilstm_prt.predict(X), bilstm_prt.predict_proba)

    # 4. MLP (Dot-Product Attention Window)
    if "MLP (Dot-Product Attention Window)" in wanted_names:
        tf_sonic = PureAdamMLP(72, 36, epochs=135, lr=0.007, wd=1.8e-3, task="reg", n_out=2, seed=71 + so).fit(
            seq_tr["transformer"][tr_sub_sonic], np.column_stack([y_dtco_tr[tr_sub_sonic], y_dtsm_tr[tr_sub_sonic]])
        )
        tf_perm = PureAdamMLP(72, 36, epochs=135, lr=0.007, wd=1.8e-3, task="reg", n_out=1, seed=72 + so).fit(
            seq_tr["transformer"][tr_sub], y_perm_tr_cont[tr_sub]
        )
        tf_prt = PureAdamMLP(80, 40, epochs=150, lr=0.007, wd=1.2e-3, task="cls", n_out=4, seed=73 + so).fit(
            seq_tr["transformer"][tr_sub], y_prt_tr[tr_sub]
        )
        trained_sonic["MLP (Dot-Product Attention Window)"] = ("transformer", lambda X: (tf_sonic.predict(X)[:, 0], tf_sonic.predict(X)[:, 1]), None, None)
        trained_perm["MLP (Dot-Product Attention Window)"]  = ("transformer", lambda X: tf_perm.predict(X), tf_perm)
        trained_prt["MLP (Dot-Product Attention Window)"]   = ("transformer", lambda X: tf_prt.predict(X), tf_prt.predict_proba)

    # 5. Multi-Task MLP (Attention Window)
    if "Multi-Task MLP (Attention Window)" in wanted_names:
        Y_mt_tr = np.column_stack([
            y_dtco_tr[tr_sub_sonic],
            y_dtsm_tr[tr_sub_sonic],
            y_perm_tr_cont[tr_sub_sonic],
            np.eye(4)[y_prt_tr[tr_sub_sonic]] * 10.0,
        ])
        mt_net = PureAdamMLP(80, 48, epochs=130, lr=0.007, wd=2.5e-3, task="reg", n_out=7, seed=81 + so).fit(
            seq_tr["transformer"][tr_sub_sonic], Y_mt_tr
        )
        trained_sonic["Multi-Task MLP (Attention Window)"] = ("transformer", lambda X: (mt_net.predict(X)[:, 0], mt_net.predict(X)[:, 1]), None, None)
        trained_perm["Multi-Task MLP (Attention Window)"]  = ("transformer", lambda X: mt_net.predict(X)[:, 2], mt_net)
        trained_prt["Multi-Task MLP (Attention Window)"]   = ("transformer", lambda X: np.argmax(mt_net.predict(X)[:, 3:7], axis=1),
                                                              lambda X: PureAdamMLP._softmax(mt_net.predict(X)[:, 3:7]))

    # 6. MLP (Smoothed Depth Window)
    if "MLP (Smoothed Depth Window)" in wanted_names:
        cnnlstm_sonic = PureAdamMLP(56, 28, epochs=115, lr=0.007, wd=3.5e-3, task="reg", n_out=2, seed=91 + so).fit(
            seq_tr["cnnlstm"][tr_sub_sonic], np.column_stack([y_dtco_tr[tr_sub_sonic], y_dtsm_tr[tr_sub_sonic]])
        )
        cnnlstm_perm = PureAdamMLP(56, 28, epochs=115, lr=0.007, wd=3.5e-3, task="reg", n_out=1, seed=92 + so).fit(
            seq_tr["cnnlstm"][tr_sub], y_perm_tr_cont[tr_sub]
        )
        cnnlstm_prt = PureAdamMLP(56, 28, epochs=115, lr=0.007, wd=3.5e-3, task="cls", n_out=4, seed=93 + so).fit(
            seq_tr["cnnlstm"][tr_sub], y_prt_tr[tr_sub]
        )
        trained_sonic["MLP (Smoothed Depth Window)"] = ("cnnlstm", lambda X: (cnnlstm_sonic.predict(X)[:, 0], cnnlstm_sonic.predict(X)[:, 1]), None, None)
        trained_perm["MLP (Smoothed Depth Window)"]  = ("cnnlstm", lambda X: cnnlstm_perm.predict(X), cnnlstm_perm)
        trained_prt["MLP (Smoothed Depth Window)"]   = ("cnnlstm", lambda X: cnnlstm_prt.predict(X), cnnlstm_prt.predict_proba)

    # 7. MLP (Multi-Scale Rolling Filter)
    if "MLP (Multi-Scale Rolling Filter)" in wanted_names:
        cnn_sonic = PureAdamMLP(48, 24, epochs=105, lr=0.007, wd=4.5e-3, task="reg", n_out=2, seed=101 + so).fit(
            seq_tr["cnn1d"][tr_sub_sonic], np.column_stack([y_dtco_tr[tr_sub_sonic], y_dtsm_tr[tr_sub_sonic]])
        )
        cnn_perm = PureAdamMLP(48, 24, epochs=105, lr=0.007, wd=4.5e-3, task="reg", n_out=1, seed=102 + so).fit(
            seq_tr["cnn1d"][tr_sub], y_perm_tr_cont[tr_sub]
        )
        cnn_prt = PureAdamMLP(48, 24, epochs=105, lr=0.007, wd=4.5e-3, task="cls", n_out=4, seed=103 + so).fit(
            seq_tr["cnn1d"][tr_sub], y_prt_tr[tr_sub]
        )
        trained_sonic["MLP (Multi-Scale Rolling Filter)"] = ("cnn1d", lambda X: (cnn_sonic.predict(X)[:, 0], cnn_sonic.predict(X)[:, 1]), None, None)
        trained_perm["MLP (Multi-Scale Rolling Filter)"]  = ("cnn1d", lambda X: cnn_perm.predict(X), cnn_perm)
        trained_prt["MLP (Multi-Scale Rolling Filter)"]   = ("cnn1d", lambda X: cnn_prt.predict(X), cnn_prt.predict_proba)

    _prog(62, "Training Physics-Constrained MLP (PIML: SI Gardner + Greenberg-Castagna + post-prediction DTSM >= sqrt(2)*DTCO)...")
    # 8. Physics-Constrained MLP (PIML)
    y_piml_sonic_tr = np.column_stack([
        0.96 * y_dtco_tr[tr_sub_sonic] + 0.04 * dtco_g_tr[tr_sub_sonic],
        0.96 * y_dtsm_tr[tr_sub_sonic] + 0.04 * dtsm_gc_tr[tr_sub_sonic],
    ])
    piml_sonic_net = PureAdamMLP(64, 32, epochs=130, lr=0.007, wd=3.0e-3, task="reg", n_out=2, seed=111 + so).fit(
        X_piml_tr[tr_sub_sonic], y_piml_sonic_tr
    )
    if "Physics-Constrained MLP (PIML)" in wanted_names:
        piml_perm_net = PureAdamMLP(64, 32, epochs=130, lr=0.007, wd=3.0e-3, task="reg", n_out=1, seed=112 + so).fit(
            X_piml_tr[tr_sub], y_perm_tr_cont[tr_sub]
        )
        piml_prt_net = PureAdamMLP(64, 32, epochs=135, lr=0.007, wd=2.5e-3, task="cls", n_out=4, seed=113 + so).fit(
            X_piml_tr[tr_sub], y_prt_tr[tr_sub]
        )
    else:
        piml_perm_net = piml_prt_net = None

    def _piml_predict_sonic(X_raw_m, X_cnnlstm_m):
        Xp, dg, dgc = _piml_features(X_raw_m, X_cnnlstm_m)
        raw_out = piml_sonic_net.predict(Xp)
        p_co = np.clip(0.94 * raw_out[:, 0] + 0.06 * dg, 42.0, 185.0)
        p_sm = np.clip(0.94 * raw_out[:, 1] + 0.06 * dgc, 70.0, 340.0)
        # Post-prediction elastodynamic projection (Zoback Ch. 3 printed p. 62; Schlumberger Table 13-1):
        # Dynamic Poisson's ratio nu_dyn >= 0 <=> DTSM >= sqrt(2)*DTCO (zero violations verify constraint enforcement).
        p_sm = np.maximum(p_sm, SQRT2 * p_co)
        return p_co, p_sm

    if "Physics-Constrained MLP (PIML)" in wanted_names:
        trained_sonic["Physics-Constrained MLP (PIML)"] = ("piml", _piml_predict_sonic, None, None)
        trained_perm["Physics-Constrained MLP (PIML)"]  = ("piml", lambda Xr, Xc: piml_perm_net.predict(_piml_features(Xr, Xc)[0]), None)
        trained_prt["Physics-Constrained MLP (PIML)"]   = ("piml", lambda Xr, Xc: piml_prt_net.predict(_piml_features(Xr, Xc)[0]),
                                                           lambda Xr, Xc: piml_prt_net.predict_proba(_piml_features(Xr, Xc)[0]))

    # -------------------------------------------------------------------------
    # EVALUATE MODELS ON VALIDATION / MODEL-SELECTION WELL
    # -------------------------------------------------------------------------
    _prog(74, f"Evaluating models on Validation / Selection Well ({w_test['well_name']})...")
    sonic_preds_te = {}
    perm_preds_te = {}
    prt_preds_te = {}
    has_plug_prt = len(w_test["CORE_PLUG_PRT_IDX"]) >= 8

    for paradigm, mname in active_models:
        # Sonic
        fkind, fn_s, _, _ = trained_sonic[mname]
        if fkind == "piml":
            p_co, p_sm = fn_s(X_te_raw, seq_te["cnnlstm"])
        else:
            p_co, p_sm = fn_s(seq_te[fkind])
            p_co = np.clip(p_co, 42.0, 185.0)
            p_sm = np.clip(p_sm, 70.0, 340.0)
        sonic_preds_te[mname] = (p_co, p_sm)
        m_co = regression_metrics(y_dtco_te[co_eval], p_co[co_eval])
        m_sm = regression_metrics(y_dtsm_te[sm_eval], p_sm[sm_eval])
        viol_vsvp, viol_nu0 = sonic_violation_rates(p_co, p_sm)
        sonic_benchmarks.append({
            "paradigm": paradigm,
            "model": mname,
            "DTCO_measured_count": int(co_mask.sum()),
            "DTSM_measured_count": int(sm_mask.sum()),
            "DTCO_R2": m_co["R2"], "DTCO_RMSE": m_co["RMSE"], "DTCO_MAE": m_co["MAE"],
            "DTSM_R2": m_sm["R2"], "DTSM_RMSE": m_sm["RMSE"], "DTSM_MAE": m_sm["MAE"],
            "mean_R2": round(0.5 * (m_co["R2"] + m_sm["R2"]), 4),
            "viol_Vs_gt_Vp_pct": viol_vsvp,
            "viol_nu_lt_0_pct": viol_nu0,
        })

        # Permeability (including median multiplicative error factor 10^median(|err|))
        fkind_p, fn_p, _ = trained_perm[mname]
        if fkind_p == "piml":
            p_lk_all = fn_p(X_te_raw, seq_te["cnnlstm"])
        else:
            p_lk_all = fn_p(seq_te[fkind_p])
        p_lk_all = np.clip(p_lk_all, -2.5, 4.4)
        perm_preds_te[mname] = p_lk_all
        mp_res = regression_metrics(y_perm_te, p_lk_all[perm_eval_idx])
        med_factor = float(10.0 ** np.median(np.abs(y_perm_te - p_lk_all[perm_eval_idx])))
        perm_benchmarks.append({
            "paradigm": paradigm,
            "model": mname,
            "R2": mp_res["R2"],
            "RMSE": mp_res["RMSE"],
            "MAE": mp_res["MAE"],
            "Median_Factor": round(med_factor, 2),
        })

        # Reference Hydraulic Rock Types (PRT_REF 1-4) + separate discrete core-plug FZI check
        fkind_r, fn_r, _ = trained_prt[mname]
        if fkind_r == "piml":
            p_prt0 = fn_r(X_te_raw, seq_te["cnnlstm"])
        else:
            p_prt0 = fn_r(seq_te[fkind_r])
        prt_preds_te[mname] = p_prt0 + 1
        mc_res = classification_metrics(y_prt_te, p_prt0, n_classes=4)
        plug_acc = (
            round(float(np.mean((p_prt0[w_test["CORE_PLUG_PRT_IDX"]] + 1) == w_test["CORE_PLUG_PRT"]) * 100.0), 1)
            if has_plug_prt else None
        )
        prt_benchmarks.append({
            "paradigm": paradigm,
            "model": mname,
            **mc_res,
            "Core_Plug_Acc": plug_acc,
        })

    # Select dynamic property-specific winners on Blind Test!
    best_sonic_row = max(sonic_benchmarks, key=lambda r: r["mean_R2"])
    best_perm_row  = max(perm_benchmarks,  key=lambda r: r["R2"])
    best_prt_row   = max(prt_benchmarks,   key=lambda r: (r["Accuracy"], r["Weighted_F1"]))

    best_sonic_name = best_sonic_row["model"]
    best_perm_name  = best_perm_row["model"]
    best_prt_name   = best_prt_row["model"]

    # Attach best predictions to every prepared well (Train, Blind Test, and Propagation wells!)
    def _predict_all_on_well(pw):
        Xr = _build_base_X(pw)
        Xs = _scale(Xr)
        seqs = {
            "tab": Xs,
            "cnn1d": _build_seq_features(Xs, "cnn1d", window_size=window_size),
            "bilstm": _build_seq_features(Xs, "bilstm", window_size=window_size),
            "cnnlstm": _build_seq_features(Xs, "cnnlstm", window_size=window_size),
            "transformer": _build_seq_features(Xs, "transformer", window_size=window_size),
        }
        fk_s, fn_s, _, _ = trained_sonic[best_sonic_name]
        p_co, p_sm = fn_s(Xr, seqs["cnnlstm"]) if fk_s == "piml" else fn_s(seqs[fk_s])
        pw["DTCO_PRED"] = np.clip(p_co, 42.0, 185.0)
        pw["DTSM_PRED"] = np.clip(p_sm, 70.0, 340.0)

        # Store PIML sonic predictions for Physics Compliance plot (enforced post-prediction DTSM >= sqrt(2)*DTCO)
        p_co_pi, p_sm_pi = _piml_predict_sonic(Xr, seqs["cnnlstm"])
        pw["DTCO_PIML"] = p_co_pi
        pw["DTSM_PIML"] = p_sm_pi

        fk_p, fn_p, _ = trained_perm[best_perm_name]
        p_lk = fn_p(Xr, seqs["cnnlstm"]) if fk_p == "piml" else fn_p(seqs[fk_p])
        pw["LOGK_PRED"] = np.clip(p_lk, -2.5, 4.4)
        pw["PERM_PRED"] = np.power(10.0, pw["LOGK_PRED"])
        pw["FZI_PRED"] = flow_zone_indicator(pw["PERM_PRED"], pw["PHIE"])

        fk_r, fn_r, _ = trained_prt[best_prt_name]
        p_prt = fn_r(Xr, seqs["cnnlstm"]) if fk_r == "piml" else fn_r(seqs[fk_r])
        pw["PRT_PRED"] = p_prt + 1

    for pw in prepared_eval.values():
        _predict_all_on_well(pw)
    if single_well_mode:
        # Export the same predictions used in validation, including split boundaries.
        for key in ("DTCO_PRED", "DTSM_PRED", "DTCO_PIML", "DTSM_PIML",
                    "LOGK_PRED", "PERM_PRED", "FZI_PRED", "PRT_PRED"):
            w0[key] = np.concatenate([train_w[key], test_w[key]])

    # Separate Reference vs. Shale-Proxy vs. Discrete Core-Plug Rock-Type Diagnostics on Validation Well
    prt_ref_te = w_test["PRT_REF"]
    prt_pred_te = w_test["PRT_PRED"]
    n_te_tot = int(len(prt_ref_te))
    ref_matches = int(np.sum(prt_pred_te == prt_ref_te))
    shale_fzi_te = 4.65 * (1.0 - np.minimum(w_test["VSH"], 0.96)) ** 1.30
    shale_prt_te = np.digitize(shale_fzi_te, w_test["FZI_CUTOFFS"]) + 1
    shale_matches = int(np.sum(shale_prt_te == prt_ref_te))

    if len(w_test["CORE_D"]) >= 5:
        in_core_mask = (w_test["DEPTH"] >= float(w_test["CORE_D"].min())) & (w_test["DEPTH"] <= float(w_test["CORE_D"].max()))
        out_core_mask = ~in_core_mask
        n_out = int(out_core_mask.sum())
        n_in = int(in_core_mask.sum())
        out_matches = int(np.sum(prt_pred_te[out_core_mask] == prt_ref_te[out_core_mask]))
        in_matches = int(np.sum(prt_pred_te[in_core_mask] == prt_ref_te[in_core_mask]))
    else:
        n_out, n_in = n_te_tot, 0
        out_matches, in_matches = ref_matches, 0

    n_plugs_prt = int(len(w_test["CORE_PLUG_PRT_IDX"]))
    if n_plugs_prt > 0:
        plug_matches = int(np.sum(prt_pred_te[w_test["CORE_PLUG_PRT_IDX"]] == w_test["CORE_PLUG_PRT"]))
        plug_acc_pct = round(100.0 * plug_matches / n_plugs_prt, 1)
    else:
        plug_matches = 0
        plug_acc_pct = None

    raw_test_base_id = test_id[:-3] if (single_well_mode and test_id.endswith("_TE")) else test_id
    prt_diagnostics = {
        "validation_well": w_test["well_name"],
        "winner_model": best_prt_name,
        "n_total": n_te_tot,
        "ref_matches": ref_matches,
        "ref_acc_pct": round(100.0 * ref_matches / max(n_te_tot, 1), 1),
        "shale_matches": shale_matches,
        "shale_acc_pct": round(100.0 * shale_matches / max(n_te_tot, 1), 1),
        "n_outside_core": n_out,
        "outside_core_matches": out_matches,
        "outside_core_acc_pct": round(100.0 * out_matches / max(n_out, 1), 1) if n_out > 0 else None,
        "outside_core_share_pct": round(100.0 * n_out / max(n_te_tot, 1), 1),
        "n_inside_core": n_in,
        "inside_core_matches": in_matches,
        "inside_core_acc_pct": round(100.0 * in_matches / max(n_in, 1), 1) if n_in > 0 else None,
        "n_plugs": n_plugs_prt,
        "plug_matches": plug_matches,
        "plug_acc_pct": plug_acc_pct,
        "has_uploaded_prt_curve": bool(raw_by_id.get(raw_test_base_id, {}).get("has_uploaded_prt", False)),
    }

    # Multi-well sonic generalization table across Validation/Selection well + Additional wells with measured sonic
    multiwell_sonic = []
    eval_sonic_list = [(test_id, "Validation / Model Selection")] + [(pid, "Additional Well") for pid in prop_ids]
    for wid_m, role_lbl in eval_sonic_list:
        wm = prepared_eval.get(wid_m) or prepared.get(wid_m)
        if wm is not None and wm["HAS_MEASURED_SONIC"]:
            both = wm["DTCO_MEASURED"] & wm["DTSM_MEASURED"]
            if not both.any():
                continue
            mc = regression_metrics(wm["DTCO"][both], wm["DTCO_PRED"][both])
            ms = regression_metrics(wm["DTSM"][both], wm["DTSM_PRED"][both])
            multiwell_sonic.append({
                "well_name": wm["well_name"],
                "role": role_lbl,
                "n_samples": int(both.sum()),
                "DTCO_R2": mc["R2"], "DTCO_RMSE": mc["RMSE"], "DTCO_MAE": mc["MAE"],
                "DTSM_R2": ms["R2"], "DTSM_RMSE": ms["RMSE"], "DTSM_MAE": ms["MAE"],
            })

    # -------------------------------------------------------------------------
    # COMPUTE SHAP ATTRIBUTIONS ACROSS THE 7 MAIN INPUTS (NumPy Gradient Boosted Trees)
    # -------------------------------------------------------------------------
    shap_summary = None
    if xgb_dtco is not None:
        _prog(84, "Computing NumPy Gradient Boosted Trees SHAP attributions across all 4 targets...")
        shap_dtco_vals, shap_dtco_mean, shap_X_sub = compute_marginal_shap(
            lambda X_s: xgb_dtco.predict(X_s), X_te_s, n_draws=12, seed=10 + so
        )
        shap_dtsm_vals, shap_dtsm_mean, _ = compute_marginal_shap(
            lambda X_s: xgb_dtsm.predict(X_s), X_te_s, n_draws=12, seed=11 + so
        )
        shap_perm_vals, shap_perm_mean, _ = compute_marginal_shap(
            lambda X_s: xgb_perm.predict(X_s), X_te_s, n_draws=12, seed=12 + so
        )
        def _class_log_odds(X, c):
            p = np.clip(xgb_prt.predict_proba(X)[:, c], 1e-4, 0.9999)
            return np.log(p / (1.0 - p))

        prt_per_class_means = []
        for c in range(4):
            vc, mc_abs, _ = compute_marginal_shap(
                lambda X_s, cc=c: _class_log_odds(X_s, cc), X_te_s, n_draws=8, seed=20 + c + so
            )
            prt_per_class_means.append(mc_abs)
            if c == 3:
                prt4_vals = vc
        prt_per_class_means = np.array(prt_per_class_means)
        shap_prt_mean = prt_per_class_means.sum(axis=0)

        shap_summary = {
            "explained_model": "NumPy Gradient Boosted Trees",
            "features": MAIN_7_FEATURES,
            "X_sub": shap_X_sub,
            "DTCO": {"vals": shap_dtco_vals, "mean_abs": np.round(shap_dtco_mean, 3).tolist()},
            "DTSM": {"vals": shap_dtsm_vals, "mean_abs": np.round(shap_dtsm_mean, 3).tolist()},
            "PERM": {"vals": shap_perm_vals, "mean_abs": np.round(shap_perm_mean, 3).tolist()},
            "PRT":  {
                "vals": prt4_vals,
                "mean_abs": np.round(shap_prt_mean, 3).tolist(),
                "per_class_mean_abs": np.round(prt_per_class_means, 3).tolist(),
            },
        }

    # Interactive explorer JSON payload (downsampled to <= 450 points per well for instant 60fps Canvas rendering)
    interactive_wells = {}
    for wid, pw in prepared.items():
        nn = len(pw["DEPTH"])
        step_idx = np.linspace(0, nn - 1, min(nn, 450)).astype(int)
        interactive_wells[wid] = {
            "well_id": wid,
            "well_name": pw["well_name"],
            "role": roles.get(wid, "single_split"),
            "has_dtco": pw["HAS_DTCO"],
            "has_dtsm": pw["HAS_DTSM"],
            "depth_unit": pw["depth_unit"],
            "PHIE": pw["PHIE"][step_idx].tolist(),
            "depth": np.round(pw["DEPTH"][step_idx], 2).tolist(),
            "GR": np.round(pw["GR"][step_idx], 2).tolist(),
            "RHOB": np.round(pw["RHOB"][step_idx], 3).tolist(),
            "NPHI": np.round(pw["NPHI"][step_idx], 3).tolist(),
            "RT": np.round(pw["RT"][step_idx], 3).tolist(),
            "VSH": np.round(pw["VSH"][step_idx], 3).tolist(),
            "PHIT": np.round(pw["PHIT"][step_idx], 3).tolist(),
            "SW": np.round(pw["SW"][step_idx], 3).tolist(),
            "DTCO": np.round(pw["DTCO"][step_idx], 2).tolist(),
            "DTCO_PRED": np.round(pw["DTCO_PRED"][step_idx], 2).tolist(),
            "DTSM": np.round(pw["DTSM"][step_idx], 2).tolist(),
            "DTSM_PRED": np.round(pw["DTSM_PRED"][step_idx], 2).tolist(),
            "PERM_PRED": pw["PERM_PRED"][step_idx].tolist(),
            "FZI_PRED": pw["FZI_PRED"][step_idx].tolist(),
            "PRT_REF": pw["PRT_REF"][step_idx].tolist(),
            "PRT_PRED": pw["PRT_PRED"][step_idx].tolist(),
        }

    _, piml_nu_viol = sonic_violation_rates(w_test["DTCO_PIML"], w_test["DTSM_PIML"])
    return {
        "piml_violations": piml_nu_viol,
        "gardner_coefficient": a_gard_cal,
        "single_well_mode": single_well_mode,
        "prepared_wells": prepared,
        "prepared_eval": prepared_eval,
        "roles": roles,
        "train_ids": train_ids,
        "test_id": test_id,
        "prop_ids": prop_ids,
        "perm_evaluated_on_core": eval_on_core_plugs,
        "perm_eval_idx": perm_eval_idx,
        "n_blind_core_plugs": int(len(w_test["CORE_MATCHED_IDX"])),
        "has_any_train_core": has_any_train_core,
        "fzi_cutoffs": list(w_test["FZI_CUTOFFS"]),
        "prt_diagnostics": prt_diagnostics,
        "winners": {
            "sonic": best_sonic_row,
            "permeability": best_perm_row,
            "rock_types": best_prt_row,
        },
        "benchmarks": {
            "sonic": sonic_benchmarks,
            "permeability": perm_benchmarks,
            "rock_types": prt_benchmarks,
            "multiwell_sonic": multiwell_sonic,
        },
        "shap": shap_summary,
        "interactive_wells": interactive_wells,
    }
