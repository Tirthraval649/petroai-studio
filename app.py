"""
PetroAI Studio — Full-Stack Multi-Well Reservoir Characterization Web Server.
Zero external web-framework dependencies (uses Python's ThreadingHTTPServer +
email.parser multipart handling), 100% compatible with Windows Application Control (WDAC).

Usage:
    python app.py [--port 8050]
"""
import os
import sys
import re
import uuid
import json
import time
import shutil
import argparse
import traceback
import threading
import mimetypes
from urllib.parse import urlparse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from email.parser import BytesParser
from email.policy import default as email_default_policy

BASE_APP_DIR   = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR     = os.path.join(BASE_APP_DIR, "static")
RUNS_DIR       = os.path.join(BASE_APP_DIR, "runs")
_BUNDLED_VOLVE = os.path.join(BASE_APP_DIR, "volve_demo")
_LEGACY_VOLVE  = os.path.normpath(os.path.join(BASE_APP_DIR, "..", "New folder", "AI_Project"))
VOLVE_DIR      = _BUNDLED_VOLVE if os.path.isdir(_BUNDLED_VOLVE) else _LEGACY_VOLVE
os.makedirs(RUNS_DIR, exist_ok=True)

sys.path.insert(0, BASE_APP_DIR)
from engine.data_parser import parse_uploaded_dataset, serialize_wells_metadata
from engine.petrophysics_models import greenberg_castagna, permeability_from_fzi, run_full_reservoir_pipeline
from engine.figure_generator import generate_all_figures
from engine.report_exporter import build_all_exports

# In-memory session & job stores (thread-safe via Lock)
STORE_LOCK = threading.Lock()
SESSIONS = {}   # session_id -> {"wells": [...], "dir": "..."}
JOBS = {}       # job_id -> {"status": ..., "progress": ..., "message": ..., "logs": [...], "result": ...}


def parse_multipart_form(headers, body_bytes):
    """Parse multipart/form-data cleanly using stdlib email.parser (Python 3.8-3.14 safe)."""
    ctype = headers.get("Content-Type", "")
    raw_msg = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body_bytes
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    files = []
    fields = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            cd = part.get("Content-Disposition", "")
            if not cd:
                continue
            fn = part.get_filename()
            m_name = re.search(r'name="([^"]+)"', cd)
            field_name = m_name.group(1) if m_name else "file"
            payload = part.get_payload(decode=True) or b""
            if fn:
                safe_fn = os.path.basename(fn.replace("\\", "/"))
                files.append((safe_fn, payload))
            else:
                fields[field_name] = payload.decode("utf-8", errors="replace")
    return fields, files


def generate_sample_template_csv():
    """Generate a realistic 3-well synthetic clastic CSV template for users testing custom CSV uploads."""
    import numpy as np
    rng = np.random.default_rng(2026)
    lines = ["WELL,DEPTH,GR,RHOB,NPHI,RT,RXO,CALI,DTCO,DTSM,PERM_CORE,PHI_CORE"]
    well_specs = [
        ("Well_Alpha_Train", 3100.0, 220, True),
        ("Well_Beta_Blind",  3240.0, 200, True),
        ("Well_Gamma_Uncored", 3380.0, 180, False),
    ]
    for wname, d0, n_pts, has_c in well_specs:
        depths = d0 + np.arange(n_pts) * 0.25
        wave = 0.5 + 0.36 * np.sin(np.linspace(0, 4.2 * np.pi, n_pts)) + 0.12 * np.cos(np.linspace(0, 11 * np.pi, n_pts))
        igr = np.clip(wave + rng.normal(0, 0.04, n_pts), 0.03, 0.94)
        # Larionov (1969) consolidated shale volume (Rider, 2000, Ch. 7, PDF p. 87 Eq. 2)
        vsh = np.clip(0.33 * (np.power(2.0, 2.0 * igr) - 1.0), 0.02, 0.92)
        gr = np.clip(16.0 + 115.0 * igr + rng.normal(0, 2.5, n_pts), 10.0, 160.0)
        phit = np.clip(0.29 - 0.22 * vsh + rng.normal(0, 0.015, n_pts), 0.03, 0.33)
        rhob = np.clip(2.65 - 1.65 * phit + rng.normal(0, 0.015, n_pts), 2.02, 2.68)
        nphi = np.clip(phit + 0.12 * vsh + rng.normal(0, 0.015, n_pts), 0.04, 0.44)
        rt = np.clip(np.power(10.0, 0.2 + 2.2 * (1.0 - vsh) * (phit / 0.28) + rng.normal(0, 0.12, n_pts)), 0.5, 450.0)
        rxo = np.clip(rt * 0.65, 0.4, 280.0)
        # Volumetrically closed Wyllie (1956, Schlumberger Eq. 5-1a) + lithology-weighted Greenberg-Castagna (1992)
        dt_solid = (1.0 - vsh) * 55.5 + vsh * 95.0
        dtco = np.clip((1.0 - phit) * dt_solid + phit * 189.0 + rng.normal(0, 1.4, n_pts), 56.0, 124.0)
        vp_ms = 304800.0 / dtco
        vs_gc = greenberg_castagna(vp_ms, vsh)
        vs_ms = np.clip(vs_gc + rng.normal(0, 40.0, n_pts), 1050.0, vp_ms / np.sqrt(2.0) - 5.0)
        dtsm = np.clip(304800.0 / vs_ms, 96.0, 240.0)
        fzi_g = 4.65 * ((1.0 - vsh) ** 1.30)
        for i in range(n_pts):
            pk_str, pp_str = "", ""
            if has_c and (i % 4 == 0) and (30 <= i <= n_pts - 25):
                # Carman-Kozeny / Amaefule (1993) k = 1014.24 * FZI^2 * phi^3 / (1 - phi)^2 (Dandekar Eq. 4.53)
                pk = float(np.clip(permeability_from_fzi(fzi_g[i], phit[i]) * (10 ** rng.normal(0, 0.12)), 0.05, 6500.0))
                pp = float(np.clip(phit[i] + rng.normal(0, 0.008), 0.03, 0.34))
                pk_str = f"{pk:.3f}"
                pp_str = f"{pp:.4f}"
            lines.append(
                f"{wname},{depths[i]:.2f},{gr[i]:.2f},{rhob[i]:.3f},{nphi[i]:.3f},"
                f"{rt[i]:.3f},{rxo[i]:.3f},8.52,{dtco[i]:.2f},{dtsm[i]:.2f},{pk_str},{pp_str}"
            )
    return "\n".join(lines).encode("utf-8")


def _execute_pipeline_job(job_id, run_id, wells_raw, selected_wells, petrophys_params, dpi):
    run_dir = os.path.join(RUNS_DIR, run_id)
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    def _update_prog(pct, msg):
        with STORE_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["progress"] = int(pct)
                job["message"] = msg
                job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    try:
        t0 = time.time()
        _update_prog(4, "Starting PetroAI property-specific computation engine...")
        pipeline_res = run_full_reservoir_pipeline(
            wells_raw, selected_wells, petrophys_params=petrophys_params, progress_cb=_update_prog
        )

        manifest = generate_all_figures(pipeline_res, fig_dir, dpi=dpi, progress_cb=_update_prog)
        for item in manifest:
            item["url"] = f"/api/runs/{run_id}/figures/{item['filename']}"

        _update_prog(98, "Packaging downloadable PowerPoint (.pptx), Word Report (.docx), CSV logs, and ZIP bundle...")
        exports_info = build_all_exports(pipeline_res, manifest, run_dir)
        elapsed = round(time.time() - t0, 2)

        # Build clean JSON response payload
        wells_summary = []
        for wid, pw in pipeline_res["prepared_wells"].items():
            wells_summary.append({
                "well_id": wid,
                "well_name": pw["well_name"],
                "role": pipeline_res["roles"].get(wid, "single_split"),
                "zone_top": round(pw["zone_top"], 2),
                "zone_bot": round(pw["zone_bot"], 2),
                "depth_unit": pw["depth_unit"],
                "n_samples": int(len(pw["DEPTH"])),
                "n_core_plugs": int(len(pw["CORE_D"])),
                "has_measured_sonic": pw["HAS_MEASURED_SONIC"],
                "has_dtco": pw["HAS_DTCO"],
                "has_dtsm": pw["HAS_DTSM"],
                "phie_is_proxy": pw["PHIE_IS_PROXY"],
                "rsh": pw["RSH"],
            })

        shap_payload = None
        if pipeline_res.get("shap") is not None:
            shap_payload = {
                "explained_model": pipeline_res["shap"].get("explained_model", "NumPy Gradient Boosted Trees"),
                "features": pipeline_res["shap"]["features"],
                "DTCO_mean_abs": pipeline_res["shap"]["DTCO"]["mean_abs"],
                "DTSM_mean_abs": pipeline_res["shap"]["DTSM"]["mean_abs"],
                "PERM_mean_abs": pipeline_res["shap"]["PERM"]["mean_abs"],
                "PRT_mean_abs": pipeline_res["shap"]["PRT"]["mean_abs"],
            }

        result_payload = {
            "run_id": run_id,
            "elapsed_sec": elapsed,
            "single_well_mode": pipeline_res["single_well_mode"],
            "computed_well_count": len(wells_summary),
            "computed_wells": wells_summary,
            "fzi_cutoffs": pipeline_res["fzi_cutoffs"],
            "prt_diagnostics": pipeline_res["prt_diagnostics"],
            "piml_violations": pipeline_res["piml_violations"],
            "gardner_coefficient": pipeline_res["gardner_coefficient"],
            "perm_evaluated_on_core": pipeline_res["perm_evaluated_on_core"],
            "n_blind_core_plugs": pipeline_res["n_blind_core_plugs"],
            "winners": pipeline_res["winners"],
            "benchmarks": pipeline_res["benchmarks"],
            "shap": shap_payload,
            "figures": manifest,
            "exports": {
                "zip_url": f"/api/runs/{run_id}/exports/{exports_info['zip']}",
                "pptx_url": f"/api/runs/{run_id}/exports/{exports_info['pptx']}",
                "docx_url": f"/api/runs/{run_id}/exports/{exports_info['docx']}",
                "csv_urls": [
                    {"name": fn, "url": f"/api/runs/{run_id}/exports/{fn}"}
                    for fn in exports_info["csvs"]
                ],
            },
            "interactive_wells": pipeline_res["interactive_wells"],
        }

        with STORE_LOCK:
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["progress"] = 100
            JOBS[job_id]["message"] = f"Completed all 8 models & {len(manifest)} publication figures in {elapsed:.1f}s!"
            JOBS[job_id]["logs"].append(f"[{time.strftime('%H:%M:%S')}] Pipeline finished cleanly in {elapsed:.1f}s.")
            JOBS[job_id]["result"] = result_payload

    except Exception as exc:
        tb_str = traceback.format_exc()
        print("PIPELINE ERROR:\n", tb_str, flush=True)
        with STORE_LOCK:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["message"] = f"Error: {str(exc)}"
            JOBS[job_id]["logs"].append(f"[ERROR] {str(exc)}")


class PetroAIRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stdout.write(f"[PetroAI] {self.address_string()} - {fmt % args}\n")
        sys.stdout.flush()

    def _send_json(self, status_code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filepath, attachment_name=None):
        if not os.path.isfile(filepath):
            self._send_json(404, {"error": "File not found"})
            return
        ctype, _ = mimetypes.guess_type(filepath)
        ctype = ctype or "application/octet-stream"
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if attachment_name:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment_name}"')
        else:
            self.send_header("Cache-Control", "public, max-age=300")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            return self._send_json(200, {"status": "ok", "service": "PetroAI Studio", "volve_available": os.path.isdir(VOLVE_DIR)})

        if path == "/api/sample-template":
            csv_bytes = generate_sample_template_csv()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Length", str(len(csv_bytes)))
            self.send_header("Content-Disposition", 'attachment; filename="PetroAI_Sample_3Wells_Template.csv"')
            self.end_headers()
            self.wfile.write(csv_bytes)
            return

        m_job = re.match(r"^/api/jobs/([a-zA-Z0-9_\-]+)$", path)
        if m_job:
            jid = m_job.group(1)
            with STORE_LOCK:
                job = JOBS.get(jid)
                if not job:
                    return self._send_json(404, {"error": "Job not found"})
                payload = dict(job)
            return self._send_json(200, payload)

        m_fig = re.match(r"^/api/runs/([a-zA-Z0-9_\-]+)/figures/([a-zA-Z0-9_.\-]+)$", path)
        if m_fig:
            rid, fn = m_fig.group(1), os.path.basename(m_fig.group(2))
            return self._send_file(os.path.join(RUNS_DIR, rid, "figures", fn))

        m_exp = re.match(r"^/api/runs/([a-zA-Z0-9_\-]+)/exports/([a-zA-Z0-9_.\-]+)$", path)
        if m_exp:
            rid, fn = m_exp.group(1), os.path.basename(m_exp.group(2))
            return self._send_file(os.path.join(RUNS_DIR, rid, "exports", fn), attachment_name=fn)

        # Static SPA assets
        if path in ("/", "/index.html"):
            return self._send_file(os.path.join(STATIC_DIR, "index.html"))
        if path.startswith("/static/"):
            rel = path[len("/static/"):].lstrip("/\\")
            full = os.path.normpath(os.path.join(STATIC_DIR, rel))
            if full.startswith(os.path.normpath(STATIC_DIR)):
                return self._send_file(full)

        return self._send_json(404, {"error": f"Unknown route: {path}"})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        clen = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(clen) if clen > 0 else b""

        try:
            if path == "/api/upload":
                _, files = parse_multipart_form(self.headers, body)
                if not files:
                    return self._send_json(400, {"error": "No files received. Please upload .las, .csv, .xlsx, or .txt files."})

                sid = "sess_" + uuid.uuid4().hex[:10]
                up_dir = os.path.join(RUNS_DIR, sid, "uploads")
                os.makedirs(up_dir, exist_ok=True)
                saved_entries = []
                for fname, fbytes in files:
                    dest = os.path.join(up_dir, fname)
                    with open(dest, "wb") as out:
                        out.write(fbytes)
                    saved_entries.append((dest, fname))

                wells = parse_uploaded_dataset(saved_entries)
                if not wells:
                    return self._send_json(400, {
                        "error": "Could not detect valid depth-indexed well curves in the uploaded file(s). Ensure DEPTH and wireline logs (e.g., GR, RHOB, NPHI, RT) are present."
                    })

                with STORE_LOCK:
                    SESSIONS[sid] = {"wells": wells, "dir": os.path.join(RUNS_DIR, sid)}

                meta = serialize_wells_metadata(wells)
                return self._send_json(200, {
                    "session_id": sid,
                    "dataset_label": "Custom Uploaded Dataset",
                    "detected_well_count": len(meta),
                    "total_samples": sum(w["n_samples"] for w in meta),
                    "cored_well_count": sum(1 for w in meta if w["has_core"]),
                    "sonic_well_count": sum(1 for w in meta if w["has_sonic"]),
                    "wells": meta,
                })

            if path == "/api/load-demo":
                if not os.path.isdir(VOLVE_DIR):
                    return self._send_json(404, {"error": "Volve Field directory not found on disk."})

                demo_files = []
                for fn in ["15!9-19a_wire_ai.las", "15!9-19_b_t2_wire_ai.las",
                           "15!9-f-11_a_wire_ai.las", "15!9-f-1_b_wire_ai.las"]:
                    p = os.path.join(VOLVE_DIR, fn)
                    if os.path.isfile(p):
                        demo_files.append((p, fn))
                for fn in ["15!9-19a_core.csv", "15!9-19_b_t2_core.csv"]:
                    p = os.path.join(VOLVE_DIR, "Core_data", fn)
                    if os.path.isfile(p):
                        demo_files.append((p, fn))
                for fn in ["15!9-19a_tops.csv", "15!9-19_b_t2_tops.csv",
                           "15!9-f-11_a_tops.csv", "15!9-f-1_b_tops.csv"]:
                    p = os.path.join(VOLVE_DIR, "Formation_Tops", fn)
                    if os.path.isfile(p):
                        demo_files.append((p, fn))

                wells = parse_uploaded_dataset(demo_files)
                sid = "volve_" + uuid.uuid4().hex[:8]
                os.makedirs(os.path.join(RUNS_DIR, sid), exist_ok=True)
                with STORE_LOCK:
                    SESSIONS[sid] = {"wells": wells, "dir": os.path.join(RUNS_DIR, sid)}

                meta = serialize_wells_metadata(wells)
                return self._send_json(200, {
                    "session_id": sid,
                    "dataset_label": "Equinor Volve Field Benchmark (North Sea, Norway)",
                    "detected_well_count": len(meta),
                    "total_samples": sum(w["n_samples"] for w in meta),
                    "cored_well_count": sum(1 for w in meta if w["has_core"]),
                    "sonic_well_count": sum(1 for w in meta if w["has_sonic"]),
                    "wells": meta,
                })

            if path == "/api/compute":
                req = json.loads(body.decode("utf-8"))
                sid = req.get("session_id")
                with STORE_LOCK:
                    sess = SESSIONS.get(sid)
                if not sess:
                    return self._send_json(404, {"error": "Session expired or not found. Please re-upload your dataset."})

                selected_wells = req.get("selected_wells", [])
                if not selected_wells:
                    return self._send_json(400, {"error": "Please select at least 1 well to compute."})

                petro_params = req.get("petrophys_params", {})
                dpi = min(max(int(req.get("dpi", 260)), 150), 600)

                run_id = "run_" + uuid.uuid4().hex[:10]
                job_id = "job_" + uuid.uuid4().hex[:10]
                with STORE_LOCK:
                    JOBS[job_id] = {
                        "job_id": job_id,
                        "run_id": run_id,
                        "status": "running",
                        "progress": 2,
                        "message": f"Queued computation across {len(selected_wells)} selected well(s)...",
                        "logs": [f"[{time.strftime('%H:%M:%S')}] Accepted job for {len(selected_wells)} well(s)."],
                        "result": None,
                    }

                th = threading.Thread(
                    target=_execute_pipeline_job,
                    args=(job_id, run_id, sess["wells"], selected_wells, petro_params, dpi),
                    daemon=True,
                )
                th.start()
                return self._send_json(202, {"job_id": job_id, "run_id": run_id})

            return self._send_json(404, {"error": f"Unknown POST endpoint: {path}"})

        except ValueError as ve:
            return self._send_json(400, {"error": str(ve)})
        except Exception as e:
            traceback.print_exc()
            return self._send_json(500, {"error": str(e)})


def run_server(host="127.0.0.1", port=8050):
    srv = ThreadingHTTPServer((host, port), PetroAIRequestHandler)
    print("=" * 72, flush=True)
    print(f"  PetroAI Studio — Automated Reservoir Characterization Web Platform", flush=True)
    print(f"  Local URL: http://{host}:{port}", flush=True)
    print("=" * 72, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PetroAI Studio server...", flush=True)
        srv.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PetroAI Studio Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    run_server(args.host, args.port)
