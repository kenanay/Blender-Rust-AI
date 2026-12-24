#!/usr/bin/env python3
"""Export output/runs/* metrics to apps/web/runs.json for GitHub Pages static hosting."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "apps" / "web"))

from server import collect_runs  # noqa: E402

STAGE8_ENSEMBLE = {
    "models": [
        "output/runs/stage7-4-k10-axis-scales/best_model.bin",
        "output/runs/stage8-k10-seed101/best_model.bin",
        "output/runs/stage8-k10-seed2026/best_model.bin",
    ],
    "results": {
        "10_pure": {
            "final_position_rmse": 0.101047,
            "final_velocity_rmse": 0.317709,
            "step1_position_rmse": 0.029262,
            "drift_factor": 3.45,
            "penetrations": 367,
            "total_states": 10900,
            "energy_drift_pct": 11.458,
        },
        "10_hybrid": {
            "final_position_rmse": 0.079599,
            "final_velocity_rmse": 1.138752,
            "step1_position_rmse": 0.017807,
            "drift_factor": 4.47,
            "penetrations": 0,
            "total_states": 10900,
            "energy_drift_pct": 11.264,
        },
        "30_pure": {
            "final_position_rmse": 0.231779,
            "final_velocity_rmse": 0.703666,
            "step1_position_rmse": 0.032127,
            "drift_factor": 7.21,
            "penetrations": 1266,
            "total_states": 26700,
            "energy_drift_pct": 30.064,
        },
        "30_hybrid": {
            "final_position_rmse": 0.212092,
            "final_velocity_rmse": 1.360764,
            "step1_position_rmse": 0.019283,
            "drift_factor": 11.00,
            "penetrations": 0,
            "total_states": 26700,
            "energy_drift_pct": 29.314,
        },
    },
}


def main() -> None:
    out_path = PROJECT_ROOT / "apps" / "web" / "runs.json"
    payload = {
        "runs": collect_runs(),
        "stage8_ensemble": STAGE8_ENSEMBLE,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {len(payload['runs'])} runs to {out_path}")


if __name__ == "__main__":
    main()
