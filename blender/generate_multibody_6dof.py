"""Generate 100 Blender 6-DoF Multi-Body rigid-body collision scenes for Stage 12.

Each scene drops 3 interacting cubes (size 0.4m) with varied heights, offsets,
and initial rotations so they collide with both the ground and each other,
producing real 6-DoF translational + rotational dynamics (position, velocity,
canonical unit quaternion, angular velocity).
"""

import json
import math
import os
import random
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def canonical_quat(q: Quaternion) -> Quaternion:
    q = q.normalized()
    if q.w < 0.0:
        q = Quaternion((-q.w, -q.x, -q.y, -q.z))
    return q


def angular_velocity_from_quats(q_prev: Quaternion, q_curr: Quaternion, dt: float) -> list[float]:
    dq = q_curr @ q_prev.conjugated()
    if dq.w < 0.0:
        dq = Quaternion((-dq.w, -dq.x, -dq.y, -dq.z))
    return [float(2.0 * dq.x / dt), float(2.0 * dq.y / dt), float(2.0 * dq.z / dt)]


def simulate_scene(sim_idx: int, rng: random.Random, num_frames: int = 62) -> list[dict]:
    clear_scene()
    scene = bpy.context.scene
    fps = 60
    dt = 1.0 / fps
    scene.render.fps = fps
    scene.frame_start = 0
    scene.frame_end = num_frames - 1
    scene.gravity = (0.0, 0.0, -9.81)

    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.time_scale = 1.0
    scene.rigidbody_world.substeps_per_frame = 10
    scene.rigidbody_world.solver_iterations = 10
    scene.rigidbody_world.point_cache.frame_start = 0
    scene.rigidbody_world.point_cache.frame_end = num_frames - 1

    # Ground plane
    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    bpy.ops.rigidbody.object_add(type="PASSIVE")
    ground.rigid_body.collision_shape = "MESH"
    ground.rigid_body.friction = 0.55
    ground.rigid_body.restitution = 0.45

    # 3 interacting cubes stacked/offset so they collide and tumble
    cubes = []
    base_positions = [
        (rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), rng.uniform(0.55, 0.90)),
        (rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), rng.uniform(1.10, 1.55)),
        (rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(1.70, 2.25)),
    ]
    for i, loc in enumerate(base_positions):
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=loc)
        cube = bpy.context.active_object
        cube.name = f"cube-{i}"
        cube.rotation_euler = Euler(
            (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)),
            "XYZ",
        )
        bpy.ops.rigidbody.object_add(type="ACTIVE")
        cube.rigid_body.collision_shape = "BOX"
        cube.rigid_body.mass = 1.0
        cube.rigid_body.friction = 0.55
        cube.rigid_body.restitution = 0.45
        cubes.append(cube)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    raw_frames = []
    for f in range(num_frames):
        scene.frame_set(f)
        frame_bodies = []
        for cube in cubes:
            ev = cube.evaluated_get(depsgraph)
            loc = ev.matrix_world.translation
            quat = canonical_quat(ev.matrix_world.to_quaternion())
            frame_bodies.append(([float(loc.x), float(loc.y), float(loc.z)], quat))
        raw_frames.append(frame_bodies)

    sim_id = f"mb6-{sim_idx:04d}"
    records = []
    for f in range(1, num_frames):
        bodies = []
        for i in range(3):
            p_prev, q_prev = raw_frames[f - 1][i]
            p_curr, q_curr = raw_frames[f][i]
            vel = [(p_curr[k] - p_prev[k]) / dt for k in range(3)]
            ang_vel = angular_velocity_from_quats(q_prev, q_curr, dt)
            bodies.append(
                {
                    "pos": p_curr,
                    "vel": vel,
                    "quat": [float(q_curr.w), float(q_curr.x), float(q_curr.y), float(q_curr.z)],
                    "ang_vel": ang_vel,
                }
            )
        records.append(
            {
                "sim_id": sim_id,
                "frame": f - 1,
                "dt_s": dt,
                "bodies": bodies,
            }
        )
    return records


def main():
    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    num_sims = int(os.environ.get("NUM_SIMS", "100"))
    out_dir = data_root / "raw" / "multibody6dof-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "multibody6dof_stage12_v1.jsonl"

    rng = random.Random(1200)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for sim_idx in range(num_sims):
            for rec in simulate_scene(sim_idx, rng):
                f.write(json.dumps(rec) + "\n")
                total += 1
            if (sim_idx + 1) % 20 == 0:
                print(f"Generated {sim_idx + 1}/{num_sims} 6-DoF multi-body scenes ({total} frames)", flush=True)

    print(f"DONE: {total} multi-body frames written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
