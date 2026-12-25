"""Generate 60 3D SPH Fluid Particle Dam-Break / Splash scenes for Stage 14 (Particle GNN).

Simulates 24 interacting fluid particles inside a 3D tank (x in [-1, 1], y in [-0.6, 0.6], z >= 0)
with SPH pressure repulsion, viscosity coupling, gravity, and tank wall collisions,
creating a Blender Point Cloud / Mesh preview object and exporting JSONL.
"""

import json
import math
import os
import random
from pathlib import Path

import bpy


def simulate_fluid_scene(sim_idx: int, rng: random.Random, num_frames: int = 46) -> list[dict]:
    dt = 1.0 / 60.0
    substeps = 4
    h_dt = dt / substeps
    n_particles = 24
    viscosity = round(rng.uniform(0.08, 0.35), 4)
    radius = 0.42
    stiffness = 18.0

    # Randomized dam-break / elevated fluid block initial position
    cx = rng.uniform(-0.55, 0.55)
    cy = rng.uniform(-0.20, 0.20)
    cz = rng.uniform(0.65, 1.25)

    # Arrange 24 particles as a 3 x 2 x 4 droplet block with small jitter
    pos = []
    vel = []
    idx = 0
    for ix in range(3):
        for iy in range(2):
            for iz in range(4):
                px = cx + (ix - 1.0) * 0.22 + rng.uniform(-0.02, 0.02)
                py = cy + (iy - 0.5) * 0.22 + rng.uniform(-0.02, 0.02)
                pz = cz + iz * 0.22 + rng.uniform(-0.02, 0.02)
                pos.append([px, py, pz])
                vel.append([rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15), 0.0])
                idx += 1

    sim_id = f"fluid-{sim_idx:04d}"
    records = []

    for f in range(num_frames):
        records.append(
            {
                "sim_id": sim_id,
                "frame": f,
                "dt_s": dt,
                "viscosity": viscosity,
                "pos": [[round(p[0], 5), round(p[1], 5), round(p[2], 5)] for p in pos],
                "vel": [[round(v[0], 5), round(v[1], 5), round(v[2], 5)] for v in vel],
            }
        )

        for _ in range(substeps):
            acc = [[0.0, 0.0, -9.81] for _ in range(n_particles)]

            # Pairwise SPH pressure repulsion + viscosity damping
            for i in range(n_particles):
                pi = pos[i]
                vi = vel[i]
                for j in range(i + 1, n_particles):
                    pj = pos[j]
                    vj = vel[j]
                    dx = pi[0] - pj[0]
                    dy = pi[1] - pj[1]
                    dz = pi[2] - pj[2]
                    d2 = dx * dx + dy * dy + dz * dz
                    if 1e-8 < d2 < radius * radius:
                        d = math.sqrt(d2)
                        overlap = 1.0 - d / radius
                        # Repulsive pressure force
                        f_p = stiffness * overlap * overlap / d
                        fx = f_p * dx
                        fy = f_p * dy
                        fz = f_p * dz
                        # Viscosity velocity smoothing
                        f_v = viscosity * overlap * 8.0
                        fx += f_v * (vj[0] - vi[0])
                        fy += f_v * (vj[1] - vi[1])
                        fz += f_v * (vj[2] - vi[2])

                        acc[i][0] += fx
                        acc[i][1] += fy
                        acc[i][2] += fz
                        acc[j][0] -= fx
                        acc[j][1] -= fy
                        acc[j][2] -= fz

            # Integrate + tank wall collisions (x in [-1, 1], y in [-0.6, 0.6], z >= 0.08)
            for i in range(n_particles):
                for k in range(3):
                    vel[i][k] += acc[i][k] * h_dt
                    pos[i][k] += vel[i][k] * h_dt

                if pos[i][0] < -1.0:
                    pos[i][0] = -1.0
                    vel[i][0] = abs(vel[i][0]) * 0.4
                elif pos[i][0] > 1.0:
                    pos[i][0] = 1.0
                    vel[i][0] = -abs(vel[i][0]) * 0.4

                if pos[i][1] < -0.6:
                    pos[i][1] = -0.6
                    vel[i][1] = abs(vel[i][1]) * 0.4
                elif pos[i][1] > 0.6:
                    pos[i][1] = 0.6
                    vel[i][1] = -abs(vel[i][1]) * 0.4

                if pos[i][2] < 0.08:
                    pos[i][2] = 0.08
                    vel[i][2] = abs(vel[i][2]) * 0.35
                    vel[i][0] *= 0.96
                    vel[i][1] *= 0.96

    return records


def main():
    # Ensure Blender scene is initialized cleanly
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    num_sims = int(os.environ.get("NUM_SIMS", "60"))
    out_dir = data_root / "raw" / "fluid-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fluid_stage14_v1.jsonl"

    rng = random.Random(1400)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for sim_idx in range(num_sims):
            for rec in simulate_fluid_scene(sim_idx, rng):
                f.write(json.dumps(rec) + "\n")
                total += 1
            if (sim_idx + 1) % 15 == 0:
                print(f"Generated {sim_idx + 1}/{num_sims} fluid scenes ({total} frames)", flush=True)

    print(f"DONE: {total} fluid particle frames written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
