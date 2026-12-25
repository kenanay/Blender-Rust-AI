#!/usr/bin/env python3
"""Local web dashboard server for Blender-Rust-AI."""

import csv
import json
import os
import re
import subprocess
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "output" / "runs"
CLI_BIN = PROJECT_ROOT / "target" / "release" / "physics-ai-cli"
BLENDER_BIN = Path("/Applications/Blender.app/Contents/MacOS/Blender")

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def start_background_job(kind: str, cmd: list[str], env_extra: dict[str, str] | None = None) -> dict:
    job_id = f"{kind}_{uuid.uuid4().hex[:8]}"
    job = {
        "id": job_id,
        "kind": kind,
        "command": " ".join(cmd),
        "status": "running",
        "returncode": None,
        "started_at": time.time(),
        "elapsed_s": 0.0,
        "output": "",
    }
    with JOBS_LOCK:
        JOBS[job_id] = job

    def worker():
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                if len(lines) > 250:
                    lines = lines[-250:]
                with JOBS_LOCK:
                    job["output"] = "".join(lines)
                    job["elapsed_s"] = round(time.time() - job["started_at"], 1)
            rc = proc.wait()
            with JOBS_LOCK:
                job["returncode"] = rc
                job["status"] = "done" if rc == 0 else "failed"
                job["elapsed_s"] = round(time.time() - job["started_at"], 1)
        except Exception as exc:
            with JOBS_LOCK:
                job["status"] = "failed"
                job["output"] += f"\nError: {exc}\n"
                job["elapsed_s"] = round(time.time() - job["started_at"], 1)

    threading.Thread(target=worker, daemon=True).start()
    return job


def prepare_cloned_run(run_name: str, seed: int, architecture: str = "resnet") -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "", run_name) or f"web-run-{int(time.time())}"
    run_dir = RUNS_DIR / safe_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("train.parquet", "validation.parquet", "test.parquet", "normalization_stats.json"):
        dst = run_dir / fn
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(f"../stage7-1-multistep/{fn}")
    base_manifest = json.loads((RUNS_DIR / "stage7-3-k10" / "manifest.json").read_text(encoding="utf-8"))
    base_manifest["experiment_id"] = safe_name
    base_manifest["model_architecture"] = architecture
    base_manifest["status"] = "prepared"
    base_manifest["model_seed"] = int(seed)
    base_manifest["artifacts"] = {
        k: v
        for k, v in base_manifest["artifacts"].items()
        if k in ("normalization_stats", "train_data", "validation_data", "test_data")
    }
    (run_dir / "manifest.json").write_text(json.dumps(base_manifest, indent=2), encoding="utf-8")
    return run_dir


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def summarize_rollout_steps(path: Path) -> dict | None:
    rows = read_csv_rows(path)
    if not rows:
        return None
    steps = []
    for row in rows:
        s = int(float(row["step"]))
        pos = parse_float(row.get("position_rmse"))
        vel = parse_float(row.get("velocity_rmse"))
        if pos is not None and vel is not None:
            steps.append({"step": s, "position_rmse": pos, "velocity_rmse": vel})
    if not steps:
        return None
    first = steps[0]["position_rmse"]
    last = steps[-1]["position_rmse"]
    drift = (last / first) if first and first > 0 else None
    return {
        "steps": steps,
        "step1_rmse": first,
        "final_rmse": last,
        "final_vel_rmse": steps[-1]["velocity_rmse"],
        "drift": drift,
    }


def read_compliance(path: Path) -> dict | None:
    rows = read_csv_rows(path)
    if not rows:
        return None
    row = rows[0]
    return {
        "evaluated_states": int(float(row.get("evaluated_states", 0) or 0)),
        "penetration_count": int(float(row.get("penetration_count", 0) or 0)),
        "max_penetration_depth_m": parse_float(row.get("max_penetration_depth_m")),
        "mean_abs_energy_drift_pct": (
            (parse_float(row.get("mean_absolute_relative_energy_drift")) or 0.0) * 100.0
        ),
    }


def collect_runs() -> list[dict]:
    runs = []
    if not RUNS_DIR.exists():
        return runs

    for entry in sorted(RUNS_DIR.iterdir()):
        if not entry.is_dir() or entry.name.startswith("._"):
            continue
        manifest_path = entry / "manifest.json"
        model_path = entry / "best_model.bin"
        if not manifest_path.exists() or not model_path.exists():
            continue

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        history_rows = read_csv_rows(entry / "training_history.csv")
        history = []
        for row in history_rows:
            ep = row.get("epoch")
            tl = parse_float(row.get("train_loss"))
            vl = parse_float(row.get("val_loss"))
            if ep is not None and tl is not None:
                history.append({"epoch": int(float(ep)), "train_loss": tl, "val_loss": vl})

        r10 = summarize_rollout_steps(entry / "rollout_10_steps.csv")
        r10_h = summarize_rollout_steps(entry / "rollout_hybrid_10_steps.csv")
        r30 = summarize_rollout_steps(entry / "rollout_30_steps.csv")
        r30_h = summarize_rollout_steps(entry / "rollout_hybrid_30_steps.csv")

        runs.append(
            {
                "id": entry.name,
                "experiment_id": manifest.get("experiment_id", entry.name),
                "architecture": manifest.get("model_architecture", "unknown"),
                "status": manifest.get("status", "unknown"),
                "model_seed": manifest.get("model_seed"),
                "model_path": str(model_path.relative_to(PROJECT_ROOT)),
                "has_test_data": (entry / "test.parquet").exists(),
                "epochs": len(history),
                "history": history,
                "rollout_10": r10,
                "rollout_10_hybrid": r10_h,
                "rollout_30": r30,
                "rollout_30_hybrid": r30_h,
                "compliance_10": read_compliance(entry / "rollout_10_physics_compliance.csv"),
                "compliance_10_hybrid": read_compliance(
                    entry / "rollout_hybrid_10_physics_compliance.csv"
                ),
            }
        )
    return runs


def parse_cli_rollout_output(stdout: str) -> dict:
    def find_float(pattern: str) -> float | None:
        m = re.search(pattern, stdout)
        return float(m.group(1)) if m else None

    def find_int(pattern: str) -> int | None:
        m = re.search(pattern, stdout)
        return int(m.group(1)) if m else None

    return {
        "final_position_rmse": find_float(r"Final Position RMSE:\s+([0-9.]+)"),
        "final_velocity_rmse": find_float(r"Final Velocity RMSE:\s+([0-9.]+)"),
        "step1_position_rmse": find_float(r"1-step position RMSE:\s+([0-9.]+)"),
        "drift_factor": find_float(r"Drift factor:\s+([0-9.]+)x"),
        "penetrations": find_int(r"Ground penetrations:\s+(\d+)"),
        "total_states": find_int(r"Ground penetrations:\s+\d+\s*/\s*(\d+)"),
        "energy_drift_pct": find_float(r"Mean \|relative energy drift\|:\s+([0-9.]+)%"),
    }


def run_cli_rollout(models: list[str], steps: int, hybrid: bool) -> dict:
    if not CLI_BIN.exists():
        raise FileNotFoundError(f"CLI binary not found: {CLI_BIN}")
    if not models:
        raise ValueError("Select at least one model.")
    if steps not in (10, 30, 60):
        raise ValueError("Steps must be 10, 30, or 60.")

    resolved = []
    for m in models:
        p = (PROJECT_ROOT / m).resolve()
        if not str(p).startswith(str(RUNS_DIR.resolve())) or not p.exists():
            raise ValueError(f"Invalid model path: {m}")
        resolved.append(str(p.relative_to(PROJECT_ROOT)))

    if len(resolved) == 1:
        cmd = [str(CLI_BIN), "rollout", resolved[0], str(steps)]
    else:
        cmd = [str(CLI_BIN), "rollout-ensemble", str(steps), *resolved]
    if hybrid:
        cmd.append("--hybrid")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "command": " ".join(cmd),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "metrics": parse_cli_rollout_output(proc.stdout),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def send_json(self, payload: dict | list, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = (WEB_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/runs":
            self.send_json({"runs": collect_runs()})
            return

        if self.path.startswith("/api/jobs/"):
            job_id = self.path.split("/api/jobs/", 1)[1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self.send_json({"error": "Job not found"}, status=404)
                return
            self.send_json(job)
            return

        if self.path in ("/trajectories.json", "/runs.json", "/inverse_report.json", "/secondary_report.json", "/multibody_report.json", "/cloth_report.json", "/fluid_report.json"):
            file_path = WEB_DIR / self.path.lstrip("/")
            if file_path.exists():
                body = file_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

        self.send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self.send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=400)
            return

        if self.path == "/api/rollout":
            try:
                models = body.get("models", [])
                steps = int(body.get("steps", 10))
                hybrid = bool(body.get("hybrid", True))
                result = run_cli_rollout(models, steps, hybrid)
                self.send_json(result, status=200 if result["ok"] else 500)
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if self.path == "/api/jobs/generate":
            if not BLENDER_BIN.exists():
                self.send_json({"ok": False, "error": "Blender binary not found"}, status=400)
                return
            run_id = f"web_col_{time.strftime('%Y%m%d_%H%M%S')}"
            data_root = str(PROJECT_ROOT / "data")
            cmd = [
                str(BLENDER_BIN),
                "--background",
                "--python-exit-code",
                "1",
                "--python",
                str(PROJECT_ROOT / "blender" / "generate_collision.py"),
            ]
            job = start_background_job(
                "generate",
                cmd,
                env_extra={"DATA_ROOT": data_root, "RUN_ID": run_id},
            )
            self.send_json({"ok": True, "job": job, "run_id": run_id})
            return

        if self.path == "/api/jobs/train":
            mode = body.get("mode", "temporal")
            seed = int(body.get("seed", 777))
            run_name = body.get("run_name") or f"web-{mode}-seed{seed}-{int(time.time()) % 10000}"
            if mode == "temporal":
                cli_cmd, arch = "train-temporal", "temporal"
            elif mode == "pinn":
                cli_cmd, arch = "train-pinn", "resnet"
            else:
                cli_cmd, arch = "train-k10", "resnet"
            try:
                run_dir = prepare_cloned_run(run_name, seed, architecture=arch)
                job = start_background_job(
                    "train",
                    [str(CLI_BIN), cli_cmd, str(run_dir.relative_to(PROJECT_ROOT))],
                )
                self.send_json({"ok": True, "job": job, "run_dir": str(run_dir.relative_to(PROJECT_ROOT))})
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            return

        self.send_json({"error": "Not found"}, status=404)


def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Blender-Rust-AI Web Studio running at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
