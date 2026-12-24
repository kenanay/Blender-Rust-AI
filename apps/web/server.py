#!/usr/bin/env python3
"""Local web dashboard server for Blender-Rust-AI."""

import csv
import json
import os
import re
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "output" / "runs"
CLI_BIN = PROJECT_ROOT / "target" / "release" / "physics-ai-cli"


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

        if self.path in ("/trajectories.json", "/runs.json"):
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
        if self.path != "/api/rollout":
            self.send_json({"error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            models = body.get("models", [])
            steps = int(body.get("steps", 10))
            hybrid = bool(body.get("hybrid", True))
            result = run_cli_rollout(models, steps, hybrid)
            self.send_json(result, status=200 if result["ok"] else 500)
        except Exception as exc:
            self.send_json({"ok": False, "error": str(exc)}, status=400)


def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Blender-Rust-AI Web Studio running at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
