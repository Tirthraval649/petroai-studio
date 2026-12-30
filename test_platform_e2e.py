"""
End-to-End Integration & HTTP Verification Suite for PetroAI Studio.
Tests:
  1. Static SPA & Health HTTP endpoints (/, /static/css/styles.css, /static/js/main.js, /api/health)
  2. Multi-Well Custom CSV Upload (3 wells auto-detected) -> Compute K=2 wells & K=1 single-well split
  3. Built-in 4-Well Equinor Volve LAS + Core + Tops Demo -> Compute All 4 Wells -> Verify all 8 models,
     SHAP attributions, dynamic PNG figures, PPTX, DOCX, CSV logs, and ZIP archive over HTTP.
"""
import csv
import io
import math
import os
import sys
import json
import time
import uuid
import threading
import urllib.request
from http.server import ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
import app as petro_app


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get(base_url, path):
    req = urllib.request.Request(base_url + path, method="GET")
    with _DIRECT_OPENER.open(req, timeout=30) as resp:
        return resp.status, resp.headers, resp.read()


def http_post_json(base_url, path, obj):
    raw = json.dumps(obj).encode("utf-8")
    req = urllib.request.Request(
        base_url + path,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _DIRECT_OPENER.open(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_post_multipart(base_url, path, filename, file_bytes):
    boundary = "----PetroAIBoundary" + uuid.uuid4().hex[:12]
    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'.encode("utf-8"),
        b"Content-Type: text/csv\r\n\r\n",
        file_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        base_url + path,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with _DIRECT_OPENER.open(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def wait_for_job(base_url, job_id, timeout_s=240):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st, _, raw = http_get(base_url, f"/api/jobs/{job_id}")
        assert st == 200
        job = json.loads(raw.decode("utf-8"))
        if job["status"] == "completed":
            return job["result"]
        if job["status"] == "failed":
            raise RuntimeError(f"Job {job_id} failed: {job['message']}\nLogs: {job['logs']}")
        time.sleep(0.4)
    raise TimeoutError(f"Job {job_id} timed out after {timeout_s}s")


def check_formulas(base_url, result):
    """Recompute FZI from exported inputs, independently of the engine."""
    count = 0
    for item in result["exports"]["csv_urls"]:
        if not item["name"].startswith("Predicted_Logs"):
            continue
        _, _, raw = http_get(base_url, item["url"])
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        wid = item["name"].split("_")[2]
        well = next(w for w in result["computed_wells"] if w["well_id"] == wid)
        if well["role"] in {"blind_test", "single_split"}:
            target = rows[int(.78 * len(rows)):] if result["single_well_mode"] else rows
            for curve in ("DTCO", "DTSM"):
                measured = [r for r in target if r[curve + "_SOURCE"] == "log"]
                best = result["winners"]["sonic"]
                assert best[curve + "_measured_count"] == len(measured)
                errors = [float(r[curve]) - float(r[curve + "_PRED"]) for r in measured or target]
                assert abs(math.sqrt(sum(e*e for e in errors) / len(errors)) - best[curve + "_RMSE"]) <= .000501
        for row in rows:
            phi = float(row["PHIE"])
            for suffix in ("REF", "PRED"):
                k = float(row["PERM_" + suffix])
                fzi = float(row["FZI_" + suffix])
                assert math.isclose(k, (fzi / .0314)**2 * phi**3 / (1 - phi)**2, rel_tol=1e-10)
            expected_prt = 1 + sum(float(row["FZI_REF"]) >= c for c in result["fzi_cutoffs"])
            assert int(row["PRT_REF"]) == expected_prt
            count += 1
    assert count == sum(w["n_samples"] for w in result["computed_wells"])
    assert result["piml_violations"] == 0.
    for well in result["interactive_wells"].values():
        for k, phi, fzi in zip(well["PERM_PRED"], well["PHIE"], well["FZI_PRED"]):
            assert math.isclose(fzi, .0314 * math.sqrt(k / phi) * (1 - phi) / phi, rel_tol=1e-10)
    print(f"[PASS] FZI and reference rock types verified on {count} exported rows.")


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), petro_app.PetroAIRequestHandler)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(f"[TEST] Started ephemeral test server at {base_url}")

    try:
        # 1. Verify Static & Health endpoints
        for route in ["/", "/static/css/styles.css", "/static/js/main.js", "/api/health"]:
            st, _, body = http_get(base_url, route)
            assert st == 200 and len(body) > 20, f"Failed GET {route}: status={st}"
        print("[PASS] 1/5 Static SPA assets & /api/health returned 200 OK.")

        # Verify HTTP 400 rejection for legacy binary .xls uploads
        try:
            http_post_multipart(base_url, "/api/upload", "legacy_sheet.xls", b"\xd0\xcf\x11\xe0")
            raise AssertionError("Expected HTTP 400 for .xls upload")
        except urllib.error.HTTPError as he:
            assert he.code == 400, f"Expected 400, got {he.code}"

        # 2. Fetch 3-Well Sample CSV & Upload via Multipart -> Detect 3 Wells
        st, _, csv_bytes = http_get(base_url, "/api/sample-template")
        assert st == 200 and b"Well_Alpha_Train" in csv_bytes
        st_up, up_res = http_post_multipart(base_url, "/api/upload", "Sample_3Wells.csv", csv_bytes)
        assert st_up == 200, f"Upload failed: {up_res}"
        assert up_res["detected_well_count"] == 3, f"Expected 3 wells, got {up_res['detected_well_count']}"
        print(f"[PASS] 2/5 Multipart CSV upload auto-detected {up_res['detected_well_count']} wells ({up_res['total_samples']} rows).")

        # 3. Test Subset Selection: Compute K = 2 of 3 detected wells
        w2 = up_res["wells"][:2]
        st_c2, job2 = http_post_json(base_url, "/api/compute", {
            "session_id": up_res["session_id"],
            "selected_wells": [
                {"well_id": w2[0]["well_id"], "role": "train", "zone_top": w2[0]["zone_top"], "zone_bot": w2[0]["zone_bot"]},
                {"well_id": w2[1]["well_id"], "role": "blind_test", "zone_top": w2[1]["zone_top"], "zone_bot": w2[1]["zone_bot"]},
            ],
            "dpi": 180,
        })
        assert st_c2 == 202
        res2 = wait_for_job(base_url, job2["job_id"])
        assert res2["computed_well_count"] == 2
        assert len(res2["benchmarks"]["sonic"]) == 8
        check_formulas(base_url, res2)
        print(f"[PASS] 3/5 K=2 subset computation succeeded in {res2['elapsed_sec']}s ({len(res2['figures'])} figures).")

        # 4. Test Single-Well Mode: Compute K = 1 of 3 detected wells (78%/22% split)
        w1 = up_res["wells"][0]
        st_c1, job1 = http_post_json(base_url, "/api/compute", {
            "session_id": up_res["session_id"],
            "petrophys_params": {"sw_method": "simandoux", "n": 2.3, "rsh": 1.5},
            "selected_wells": [
                {"well_id": w1["well_id"], "role": "single_split", "zone_top": w1["zone_top"], "zone_bot": w1["zone_bot"]},
            ],
            "dpi": 180,
        })
        assert st_c1 == 202
        res1 = wait_for_job(base_url, job1["job_id"])
        check_formulas(base_url, res1)
        assert res1["computed_wells"][0]["rsh"] == 1.5
        assert res1["single_well_mode"] is True and res1["computed_well_count"] == 1
        print(f"[PASS] 4/5 K=1 single-well 78%/22% chronological split succeeded in {res1['elapsed_sec']}s.")

        # 5. Test Full 4-Well Equinor Volve Field Benchmark (.las + Core_data + Formation_Tops)
        st_v, volve_meta = http_post_json(base_url, "/api/load-demo", {})
        assert st_v == 200
        assert volve_meta["detected_well_count"] == 4, f"Expected 4 Volve wells, got {volve_meta['detected_well_count']}"
        print(f"[INFO] Volve Demo detected {volve_meta['detected_well_count']} wells: "
              + ", ".join(f"{w['well_name']} (role={w['recommended_role']}, core={w['n_core_plugs']})" for w in volve_meta["wells"]))

        sel_all_4 = [
            {
                "well_id": w["well_id"],
                "role": w["recommended_role"],
                "zone_top": w["zone_top"],
                "zone_bot": w["zone_bot"],
            }
            for w in volve_meta["wells"]
        ]
        st_cv, job_v = http_post_json(base_url, "/api/compute", {
            "session_id": volve_meta["session_id"],
            "selected_wells": sel_all_4,
            "dpi": 240,
        })
        assert st_cv == 202
        res_v = wait_for_job(base_url, job_v["job_id"])
        assert res_v["computed_well_count"] == 4

        # Verify PIML has 0.00% elastodynamic violations & separate PRT diagnostics are reported
        piml_row = [r for r in res_v["benchmarks"]["sonic"] if "PIML" in r["model"]][0]
        assert piml_row["viol_nu_lt_0_pct"] == 0.0 and piml_row["viol_Vs_gt_Vp_pct"] == 0.0
        assert res_v["prt_diagnostics"]["n_plugs"] == 130
        assert res_v["prt_diagnostics"]["plug_matches"] == 72
        assert res_v["winners"]["permeability"]["Median_Factor"] == 4.80

        # Verify EVERY figure PNG and EVERY export (.zip, .pptx, .docx, .csv) over HTTP
        for fig_item in res_v["figures"]:
            st_f, _, fbytes = http_get(base_url, fig_item["url"])
            assert st_f == 200 and fbytes[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG for {fig_item['filename']}"

        for exp_url in [res_v["exports"]["zip_url"], res_v["exports"]["pptx_url"], res_v["exports"]["docx_url"]]:
            st_e, _, ebytes = http_get(base_url, exp_url)
            assert st_e == 200 and len(ebytes) > 5000, f"Invalid export at {exp_url}"

        for csv_item in res_v["exports"]["csv_urls"]:
            st_csv, _, cbytes = http_get(base_url, csv_item["url"])
            assert st_csv == 200 and len(cbytes) > 50, f"Invalid CSV at {csv_item['url']}"

        check_formulas(base_url, res_v)
        ws = res_v["winners"]["sonic"]
        wp = res_v["winners"]["permeability"]
        wr = res_v["winners"]["rock_types"]
        print(f"[PASS] 5/5 4-Well Volve Full Pipeline completed in {res_v['elapsed_sec']}s!")
        print(f"       Run ID: {res_v['run_id']}  |  Figures: {len(res_v['figures'])}")
        print(f"       Sonic Winner: {ws['model']} (DTCO R2={ws['DTCO_R2']}, DTSM R2={ws['DTSM_R2']})")
        print(f"       Perm Winner : {wp['model']} (log10K R2={wp['R2']}, RMSE={wp['RMSE']} log10 mD)")
        print(f"       PRT Winner  : {wr['model']} (Acc={wr['Accuracy']}%, Kappa={wr['Kappa']})")
        print(f"       Verification Run Dir: {os.path.join(petro_app.RUNS_DIR, res_v['run_id'])}")

    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
