"""Numerical regression tests for the actual PetroAI import and calculation paths."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from engine.data_parser import auto_map_columns, parse_uploaded_dataset
from engine import petrophysics_models as models


def make_well(**curves):
    df = pd.DataFrame({"DEPTH": np.arange(21, dtype=float), **curves})
    df["_DEPTH_"] = df["DEPTH"]
    return dict(well_id="W1", well_name="Test", depth_unit="m", df=df,
                curve_map=auto_map_columns(df.columns), zone_top=0, zone_bot=20,
                depth_min=0, depth_max=20, core_df=None)


def evaluate(params=None, **curves):
    return models.prepare_well_petrophysics(make_well(**curves), params=params)


class FormulaAudit(unittest.TestCase):
    def test_shale_endpoints_and_midpoints(self):
        # Rider (2000), PDF p. 87, Eqs. 1–3. P5 and P95 are only 9 API apart.
        for method, mid, high in [("linear", .5, 1.), ("larionov_older", .33, .99),
                                  ("larionov_tertiary", .216215, .995671)]:
            with self.subTest(method=method):
                v = evaluate({"vsh_method": method}, GR=np.linspace(50, 60, 21))["VSH"]
                np.testing.assert_allclose(v[[1, 10, 19]], [0., mid, high], atol=1e-6)

    def test_density_and_neutron(self):
        # Schlumberger Log Interpretation, PDF p. 57 Eq. 5-7b.
        np.testing.assert_allclose(evaluate(RHOB=2.32)["PHIT"], .20)
        np.testing.assert_allclose(evaluate(RHOB=2.32, NPHI=.30)["PHIT"], .25)
        np.testing.assert_allclose(evaluate(RHOB=2.155, NPHI=.10)["PHIT"], math.sqrt(.05))
        np.testing.assert_allclose(evaluate({"rho_ma": 2.4, "rho_f": 2.0}, RHOB=2.32)["PHIT"], .20)

    def test_archie(self):
        # Dandekar Ch. 5, PDF p. 89. Test both sides of the old artificial floors.
        np.testing.assert_allclose(evaluate(PHIT=.20, RT=20.)["SW"], .25)
        np.testing.assert_allclose(evaluate(PHIT=.01, RT=2000.)["SW"], .5)
        np.testing.assert_allclose(evaluate(PHIT=.20, RT=12500.)["SW"], .01)
        np.testing.assert_allclose(evaluate(PHIT=.20, RT=20., SW=0.)["SW"], 0.)

    def test_simandoux_clean_limit(self):
        for n in (2., 2.4, 3.):
            sw = evaluate({"sw_method": "simandoux", "n": n, "rsh": 2.},
                          PHIT=.2, RT=20., VSH=0.)["SW"]
            np.testing.assert_allclose(sw, (1 / 16) ** (1 / n))

    def test_simandoux_conductivity(self):
        # Schlumberger Ch. 8 PDF p. 137 Eq. 8-33 and generalized exponents.
        for m, n, rsh in [(2., 2., 2.), (1.8, 2.5, .03)]:
            vsh = np.linspace(.01, .99, 21)
            sw = evaluate({"sw_method": "simandoux", "rsh": rsh, "m": m, "n": n},
                          PHIE=.16, PHIT=.22, VSH=vsh, RT=20.)["SW"]
            conductivity = .16**m * sw**n / (.05 * (1 - vsh)) + vsh * sw / rsh
            np.testing.assert_allclose(conductivity, .05, atol=1e-12)

    def test_params(self):
        for params in [{"n": 0}, {"a": -1}, {"rw": math.nan}, {"m": -1},
                       {"rho_f": 2.65}, {"rsh": -1}, {"sw_method": "typo"}]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                evaluate(params, PHIT=.2, RT=20.)

    def test_compute_override(self):
        w = make_well(SW=.8, VSH=.9, PHIT=.2, RT=20., GR=np.linspace(20, 120, 21))
        p = models.prepare_well_petrophysics(w, curve_overrides={"SW": "", "VSH": ""})
        np.testing.assert_allclose(p["SW"], .25)
        self.assertAlmostEqual(p["VSH"][10], .33)

    def test_sonic(self):
        # Schlumberger Ch. 5 PDF pp. 51, 53. Local synthetic blend is 50/50.
        p = evaluate(PHIT=.2, VSH=0)
        np.testing.assert_allclose(p["DTCO"], (82.2 + 55.5 / (1 - .2 / .67)) / 2)
        # 3000 m/s, equal sand and shale. Greenberg & Castagna (1992).
        p = evaluate(DTCO=101.6, VSH=.5)
        np.testing.assert_allclose(304800 / p["DTSM"], 1498.06, atol=.01)
        self.assertTrue(np.all(p["DTSM"] >= math.sqrt(2) * p["DTCO"]))

    def test_reference_fzi(self):
        w = make_well(PHIT=.25, PHIE=.2, VSH=.3)
        w["core_df"] = pd.DataFrame(dict(DEPTH=np.arange(21), CORE_K=100., CORE_PHI=.19))
        p = models.prepare_well_petrophysics(w)
        np.testing.assert_allclose(p["PHIT"], .25)
        np.testing.assert_allclose(p["FZI_REF"], .0314 * np.sqrt(p["PERM_REF"] / .2) / .25)
        np.testing.assert_allclose(p["CORE_FZI"], .0314 * math.sqrt(100 / .19) * .81 / .19)

    def test_core_percent_and_missing_porosity(self):
        for external in (True, False):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as tmp:
                logs = pd.DataFrame(dict(DEPTH=np.arange(21), GR=20., PHIT=.2, RT=20.))
                cores = pd.DataFrame(dict(DEPTH=np.arange(21), PERM_CORE=100., PHI_CORE=20.))
                cores.loc[0, "PHI_CORE"] = np.nan
                cores.loc[0, "PERM_CORE"] = .003
                if external:
                    cores.to_csv(Path(tmp) / "W1_core.csv", index=False)
                else:
                    logs = logs.merge(cores, on="DEPTH")
                logs.to_csv(Path(tmp) / "W1.csv", index=False)
                w, = parse_uploaded_dataset([(str(f), f.name) for f in Path(tmp).glob("*.csv")])
                p = models.prepare_well_petrophysics(w)
                self.assertEqual(len(p["CORE_D"]), 21)
                self.assertAlmostEqual(p["CORE_MATCHED_LOGK"][0], math.log10(.003))
                np.testing.assert_allclose(p["CORE_PHI"][1:], .2)
                self.assertTrue(np.isnan(p["CORE_FZI"][0]))
                self.assertTrue(np.isfinite(p["FZI_REF"]).all())

    def test_units_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "units.csv"
            path.write_text("DEPTH,RHOB,DTCO,DTSM,CALI,PHIE,VSH,SW\nft,kg/m3,us/m,us/m,mm,%,%,%\n"
                            + "".join(f"{i},2320,250,500,215.9,2,0,1\n" for i in range(21)))
            w, = parse_uploaded_dataset([(str(path), path.name)])
            p = models.prepare_well_petrophysics(w)
            self.assertEqual(p["depth_unit"], "ft")
            for k, v in dict(RHOB=2.32, DTCO=76.2, DTSM=152.4, CALI=8.5, PHIE=.02, VSH=0., SW=.01).items():
                np.testing.assert_allclose(p[k], v)

    def test_las_metric_curves(self):
        f = next(Path(__file__).parent.joinpath("sample data").rglob("05-07.LAS"))
        w, = parse_uploaded_dataset([(str(f), f.name)])
        p = models.prepare_well_petrophysics(w)
        self.assertEqual(int(p["DTCO_MEASURED"].sum()), 371)
        self.assertAlmostEqual(float(np.median(p["DTCO"][p["DTCO_MEASURED"]])), 88.295, places=3)
        self.assertAlmostEqual(float(np.median(p["RHOB"])), 2.5251, places=4)
        self.assertAlmostEqual(float(np.median(p["DTCO"])), 88.1847, places=4)
        self.assertGreater(np.ptp(p["CALI"]), 1.0)
        self.assertAlmostEqual(float(np.median(p["NPHI"])), .28966, places=4)
        self.assertAlmostEqual(float(np.median(p["PHIT"])), .18325, delta=1e-5)
        self.assertAlmostEqual(float(np.median(p["SW"])), .32696, delta=1e-5)

    def test_fzi_inverse_including_tight_rock(self):
        phi = np.array([.001, .01, .2, .4])
        k = np.array([.0001, .003, 100., 80000.])
        fzi = models.flow_zone_indicator(k, phi)
        np.testing.assert_allclose(models.permeability_from_fzi(fzi, phi), k)
        p = evaluate(PHIT=.001, VSH=.3)
        np.testing.assert_allclose(p["FZI_REF"], 4.65 * .7 ** 1.3)
        # An invalid density point should not become a very high FZI.
        rhob = np.full(21, 2.32)
        rhob[10] = 2.7
        p = evaluate(RHOB=rhob, VSH=.3)
        self.assertAlmostEqual(p["PHIT"][10], .2)

    def test_fraction_outliers(self):
        curve = [.25] * 19 + [1.2, 1.2]
        p = evaluate(SW=curve, VSH=curve, RT=20., PHIT=.2)
        np.testing.assert_allclose(p["SW"], .25)
        np.testing.assert_allclose(p["VSH"], .25)

    def test_short_zone(self):
        w = make_well(PHIT=.2, RT=20.)
        p = models.prepare_well_petrophysics(w, 10, 19)
        np.testing.assert_array_equal(p["DEPTH"], np.arange(10., 20.))
        with self.assertRaises(ValueError):
            models.prepare_well_petrophysics(w, 50, 60)

    def test_pure_shale_and_mapped_sw(self):
        sw = np.full(21, np.nan)
        sw[10] = .6
        p = evaluate({"sw_method": "simandoux"}, SW=sw, PHIT=.15, RT=10., VSH=1.)
        self.assertEqual(p["SW"][0], 1.)
        self.assertEqual(p["SW"][10], .6)

    def test_core_depth_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "A.csv"
            logs.write_text("DEPTH,PHIT,RT\nft,v/v,ohmm\n"
                            + "".join(f"{i},.2,20\n" for i in range(0, 101, 10)))
            core = Path(tmp) / "A_core.csv"
            core.write_text("DEPTH,CORE_K\nm,D\n3.3528,.1\n6.7056,.2\n9.144,.3\n")
            w, = parse_uploaded_dataset([(str(f), f.name) for f in (logs, core)])
            p = models.prepare_well_petrophysics(w)
            np.testing.assert_allclose(p["CORE_D"], [11., 22., 30.])
            np.testing.assert_allclose(p["CORE_K"], [100., 200., 300.])
            np.testing.assert_array_equal(p["CORE_MATCHED_IDX"], [1, 3])

    def test_nonnegative_poisson_constraint(self):
        co = np.array([100., 100., 100., 100.])
        sm = np.array([100 * math.sqrt(2), 120., 90., 180.])
        self.assertEqual(models.sonic_violation_rates(co, sm), (25., 25.))
        # Equal slownesses (Vp == Vs => nu = -inf, K < 0) must be flagged as Vs >= Vp violation.
        self.assertEqual(models.sonic_violation_rates([100.], [100.]), (100., 0.))
        np.testing.assert_allclose(models.greenberg_castagna(3000., np.array([0., 1.])), [1556.60, 1441.72])
        # Low-Vp unconsolidated formations must remain strictly positive and finite in Reuss Hill mean.
        vs_slow = models.greenberg_castagna(np.array([1050., 1127., 1300.]), np.array([0.5, 0.8, 0.5]))
        self.assertTrue(np.all(np.isfinite(vs_slow) & (vs_slow >= 100.)))

    def test_high_porosity_rhg_no_singularity(self):
        # Above phi = 0.37 (up to 0.65), synthetic DTCO must stay bounded <= fluid 189 us/ft without 1 - phi/0.67 blowup.
        p = evaluate(PHIT=np.linspace(0.38, 0.65, 21), VSH=0.0)
        self.assertTrue(np.all(np.isfinite(p["DTCO"]) & (p["DTCO"] > 100.) & (p["DTCO"] <= 189.)))
        self.assertTrue(np.all(np.diff(p["DTCO"]) >= -1e-9))

    def test_sonic_gaps_are_excluded_from_measurement_counts(self):
        co = np.linspace(70., 90., 21)
        sm = 2 * co
        co[4:8] = np.nan
        sm[6:10] = np.nan
        p = evaluate(DTCO=co, DTSM=sm)
        self.assertEqual(p["DTCO_MEASURED"].sum(), 17)
        self.assertEqual((p["DTCO_MEASURED"] & p["DTSM_MEASURED"]).sum(), 15)
        self.assertAlmostEqual(p["DTCO"][5], 75.)

    def test_effective_porosity_used_once(self):
        p = evaluate(PHIE=.10, PHIT=.20, RT=20., VSH=.3)
        np.testing.assert_allclose(p["SW"], .50)
        self.assertFalse(p["PHIE_IS_PROXY"])
        p = evaluate(PHIE=.10, RT=20., VSH=.3)
        np.testing.assert_allclose(p["PHIE"], .10)
        np.testing.assert_allclose(p["SW"], .50)

    def test_rsh_auto_estimate(self):
        p = evaluate({"sw_method": "simandoux"}, VSH=np.linspace(0., 1., 21),
                     PHIE=.2, RT=np.arange(21., 0., -1.))
        self.assertAlmostEqual(p["RSH"], 2.5)

    def test_reported_thresholds_match_class_boundaries(self):
        w = {"FZI_REF": np.array([.2, .7, 1., 1.5, 5.])}
        other = {"FZI_REF": np.zeros(3)}
        cuts = models.assign_fzi_rock_types({"W": w}, ["W"])
        other["FZI_REF"] = np.array(cuts)
        models.assign_fzi_rock_types({"W": w, "B": other}, ["W"])
        np.testing.assert_array_equal(other["PRT_REF"], [2, 3, 4])

    def test_single_well_held_out_leakage_invariance(self):
        # Priority 2 regression test: 100 rows, DTCO=80 on 0..59, NaN on 60..77, 80 vs 140 on held-out 78..99.
        def _run_with_held_out(held_dtco, held_gr, held_rt, model_filter=None):
            n = 100
            dtco = np.full(n, 80.0)
            dtco[60:78] = np.nan
            dtco[78:] = held_dtco
            dtsm = np.where(np.isfinite(dtco), 1.65 * dtco, np.nan)
            gr = np.linspace(25.0, 95.0, n)
            gr[78:] = held_gr
            rt = np.linspace(5.0, 45.0, n)
            rt[78:] = held_rt
            rhob = np.linspace(2.22, 2.48, n)
            nphi = np.linspace(0.26, 0.12, n)
            df = pd.DataFrame({
                "DEPTH": np.arange(n, dtype=float),
                "_DEPTH_": np.arange(n, dtype=float),
                "GR": gr, "RHOB": rhob, "NPHI": nphi, "RT": rt, "DTCO": dtco, "DTSM": dtsm,
            })
            w = {
                "well_id": "W1", "well_name": "LeakageCheck", "norm_key": "LEAKAGECHECK",
                "depth_unit": "m", "df": df, "curve_map": auto_map_columns(df.columns),
                "zone_top": 0.0, "zone_bot": 99.0, "depth_min": 0.0, "depth_max": 99.0, "core_df": None,
            }
            return models.run_full_reservoir_pipeline(
                [w], [{"well_id": "W1", "role": "single_split", "zone_top": 0.0, "zone_bot": 99.0}],
                petrophys_params={"sw_method": "simandoux"},
                model_filter=model_filter,
            )

        r_base = _run_with_held_out(80.0, 60.0, 20.0)
        r_mut = _run_with_held_out(140.0, 240.0, 500.0)
        tr_a = r_base["prepared_eval"]["W1_TR"]
        tr_b = r_mut["prepared_eval"]["W1_TR"]
        # Training DTCO at indices 60..77 must remain 80.0 (never 136.84!) and DTCO_MEASURED is False on 60..77.
        np.testing.assert_array_equal(tr_a["DTCO"], 80.0)
        np.testing.assert_array_equal(tr_b["DTCO"], 80.0)
        self.assertEqual(int(tr_a["DTCO_MEASURED"].sum()), 60)
        for key in ("GR", "VSH", "PHIT", "SW", "PERM_REF", "LOGK_REF", "FZI_REF", "PRT_REF", "DTCO_PIML", "DTSM_PIML"):
            np.testing.assert_array_equal(tr_a[key], tr_b[key])
        self.assertEqual(r_base["fzi_cutoffs"], r_mut["fzi_cutoffs"])
        self.assertEqual(r_base["gardner_coefficient"], r_mut["gardner_coefficient"])

        # Each individual trained model's weights & training predictions must also be bit-for-bit invariant
        for tag in ("gbt", "smooth_win_mlp"):
            mf = [models.MODEL_TAG_MAP[tag]]
            ra = _run_with_held_out(80.0, 60.0, 20.0, model_filter=mf)["prepared_eval"]["W1_TR"]
            rb = _run_with_held_out(140.0, 240.0, 500.0, model_filter=mf)["prepared_eval"]["W1_TR"]
            for key in ("DTCO_PRED", "DTSM_PRED", "PERM_PRED", "FZI_PRED", "PRT_PRED"):
                np.testing.assert_array_equal(ra[key], rb[key])

    def test_conflicting_core_files_never_overwrite_matched_well(self):
        vdir = Path(__file__).parent / "volve_demo"
        las_19a = (str(vdir / "15!9-19a_wire_ai.las"), "15!9-19a_wire_ai.las")
        core_19a = (str(vdir / "Core_data" / "15!9-19a_core.csv"), "15!9-19a_core.csv")
        core_19b = (str(vdir / "Core_data" / "15!9-19_b_t2_core.csv"), "15!9-19_b_t2_core.csv")

        w_ok, = parse_uploaded_dataset([las_19a, core_19a])
        self.assertEqual(w_ok["n_core_plugs"], 557)
        self.assertEqual(w_ok["core_source"], "15!9-19a_core.csv")

        # Adding an unmatched second well's core file must raise ValueError instead of overwriting 557 plugs with 130
        with self.assertRaises(ValueError):
            parse_uploaded_dataset([las_19a, core_19a, core_19b])
        with self.assertRaises(ValueError):
            parse_uploaded_dataset([las_19a, core_19b])

    def test_duplicate_wells_and_identical_logs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "well_copy1.csv"
            p2 = Path(tmp) / "well_copy2.csv"
            rows = "DEPTH,GR,RHOB,NPHI,RT\n" + "".join(f"{d},45.0,2.35,0.20,18.0\n" for d in range(100, 130))
            p1.write_text(rows, encoding="utf-8")
            p2.write_text(rows, encoding="utf-8")
            # Different filenames with identical log records must be rejected at parse time
            with self.assertRaises(ValueError):
                parse_uploaded_dataset([(str(p1), "Alpha.csv"), (str(p2), "Beta.csv")])

        # Pipeline must also reject duplicate normalized well names across train/validation splits
        w1 = make_well(GR=np.linspace(20, 80, 21), RHOB=2.32, NPHI=.20, RT=20.)
        w1["well_id"], w1["well_name"], w1["norm_key"] = "W1", "15/9-19A", "15919A"
        w2 = make_well(GR=np.linspace(30, 90, 21), RHOB=2.35, NPHI=.18, RT=15.)
        w2["well_id"], w2["well_name"], w2["norm_key"] = "W2", "15/9-19A", "15919A"
        with self.assertRaises(ValueError):
            models.run_full_reservoir_pipeline(
                [w1, w2],
                [{"well_id": "W1", "role": "train"}, {"well_id": "W2", "role": "blind_test"}],
            )

    def test_legacy_xls_rejected_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_xls = Path(tmp) / "legacy.xls"
            fake_xls.write_bytes(b"\xd0\xcf\x11\xe0")
            with self.assertRaises(ValueError) as ctx:
                parse_uploaded_dataset([(str(fake_xls), "legacy.xls")])
            self.assertIn(".xlsx", str(ctx.exception))

    def test_si_permeability_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "S1.csv"
            logs.write_text("DEPTH,PHIT,RT\nm,v/v,ohmm\n" + "".join(f"{i},.2,20\n" for i in range(10)), encoding="utf-8")
            core = Path(tmp) / "S1_core.csv"
            core.write_text("DEPTH,CORE_K\nm,um2\n1,0.9869233\n2,1.9738466\n", encoding="utf-8")
            w, = parse_uploaded_dataset([(str(logs), logs.name), (str(core), core.name)])
            p = models.prepare_well_petrophysics(w)
            np.testing.assert_allclose(p["CORE_K"], [1000.0, 2000.0], rtol=1e-6)

    def test_prt_diagnostics_and_cli_model_filter(self):
        import benchmark
        for tag, _, full_name in models.MODEL_SPECS:
            self.assertEqual(benchmark.resolve_model_filter(tag), [full_name])
        w1 = make_well(GR=np.linspace(20, 110, 21), RHOB=np.linspace(2.2, 2.5, 21), NPHI=.2, RT=20.)
        w2 = make_well(GR=np.linspace(25, 115, 21), RHOB=np.linspace(2.22, 2.52, 21), NPHI=.19, RT=18.)
        w2["well_id"], w2["well_name"], w2["norm_key"] = "W2", "ValWell", "VALWELL"
        w2["core_df"] = pd.DataFrame({
            "DEPTH": np.arange(2.0, 18.0, 2.0),
            "CORE_K": np.geomspace(2.0, 400.0, 8),
            "CORE_PHI": np.linspace(0.12, 0.25, 8),
        })
        res = models.run_full_reservoir_pipeline(
            [w1, w2],
            [{"well_id": "W1", "role": "train"}, {"well_id": "W2", "role": "blind_test"}],
            model_filter=[models.MODEL_TAG_MAP["gbt"]],
        )
        self.assertEqual(len(res["benchmarks"]["sonic"]), 1)
        self.assertEqual(res["prt_diagnostics"]["n_plugs"], 8)
        self.assertIn("Median_Factor", res["benchmarks"]["permeability"][0])

    def test_all_bundled_las(self):
        for f in Path(__file__).parent.joinpath("sample data").rglob("*.LAS"):
            with self.subTest(well=f.name):
                w, = parse_uploaded_dataset([(str(f), f.name)])
                p = models.prepare_well_petrophysics(w)
                self.assertGreater(np.ptp(p["RHOB"]), .05)
                np.testing.assert_allclose(p["SW"], np.minimum(np.sqrt(.05/p["RT"])/p["PHIT"], 1))
                np.testing.assert_allclose(p["FZI_REF"], 4.65*(1-np.minimum(p["VSH"], .96))**1.3)

    def test_metrics(self):
        self.assertEqual(models.regression_metrics([1, 1], [1, 2])["R2"], 0.)
        self.assertEqual(models.regression_metrics([1, 1], [1, 1])["R2"], 1.)
        self.assertEqual(models.regression_metrics([0, 1, 2], [1, 1, 2])["R2"], .5)
        self.assertEqual(models.classification_metrics([0, 0], [0, 1])["Macro_F1"], 33.3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
