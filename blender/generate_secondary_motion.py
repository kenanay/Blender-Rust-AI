"""Generate 120 Blender Armature secondary-motion clips for Stage 11.

Creates a 3-bone Blender Armature (Root -> Mid -> Tip, e.g. tail/cape/spring-bone)
driven by varied Root motion (walk/jump/turn oscillations) and physically simulated
damped spring-bone dynamics for Mid and Tip bones, baked directly onto Blender pose bones.
"""

import json
import math
import os
import random
from pathlib import Path

import bpy
from mathutils import Euler


def build_armature():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    arm_data = bpy.data.armatures.new("SecondaryRig")
    arm_obj = bpy.data.objects.new("SecondaryRig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    root = arm_data.edit_bones.new("Root")
    root.head = (0.0, 0.0, 0.0)
    root.tail = (0.0, 0.0, 0.5)

    mid = arm_data.edit_bones.new("Mid")
    mid.head = (0.0, 0.0, 0.5)
    mid.tail = (0.0, -0.5, 0.5)
    mid.parent = root

    tip = arm_data.edit_bones.new("Tip")
    tip.head = (0.0, -0.5, 0.5)
    tip.tail = (0.0, -1.0, 0.5)
    tip.parent = mid

    bpy.ops.object.mode_set(mode="POSE")
    return arm_obj


def simulate_clip(arm_obj, clip_idx: int, rng: random.Random, num_frames: int = 90) -> list[dict]:
    dt = 1.0 / 60.0
    stiffness = round(rng.uniform(18.0, 48.0), 3)
    damping = round(rng.uniform(2.5, 6.5), 3)

    # Randomized primary root motion frequencies & amplitudes (walk/sprint/jump/turn)
    amp_x = rng.uniform(0.15, 0.70)
    amp_y = rng.uniform(0.10, 0.50)
    amp_z = rng.uniform(0.08, 0.45)
    freq_xy = rng.uniform(1.0, 3.2)
    freq_z = rng.uniform(1.5, 4.0)
    yaw_amp = rng.uniform(0.2, 1.1)
    phase = rng.uniform(0.0, 2.0 * math.pi)

    # Secondary bone states: pitch (around X) & roll (around Z) for Mid and Tip
    mid_p, mid_r, mid_vp, mid_vr = 0.0, 0.0, 0.0, 0.0
    tip_p, tip_r, tip_vp, tip_vr = 0.0, 0.0, 0.0, 0.0

    prev_rx = prev_ry = prev_rz = 0.0
    prev_vx = prev_vy = prev_vz = 0.0

    pb_root = arm_obj.pose.bones["Root"]
    pb_mid = arm_obj.pose.bones["Mid"]
    pb_tip = arm_obj.pose.bones["Tip"]
    pb_root.rotation_mode = "XYZ"
    pb_mid.rotation_mode = "XYZ"
    pb_tip.rotation_mode = "XYZ"

    clip_id = f"clip-{clip_idx:04d}"
    records = []

    for f in range(num_frames):
        t = f * dt
        rx = amp_x * math.sin(2.0 * math.pi * freq_xy * t + phase)
        ry = amp_y * math.cos(2.0 * math.pi * (freq_xy * 0.7) * t)
        rz = amp_z * abs(math.sin(2.0 * math.pi * freq_z * t))
        ryaw = yaw_amp * math.sin(2.0 * math.pi * (freq_xy * 0.5) * t + 0.4)

        vx = (rx - prev_rx) / dt if f > 0 else 0.0
        vy = (ry - prev_ry) / dt if f > 0 else 0.0
        vz = (rz - prev_rz) / dt if f > 0 else 0.0

        ax = (vx - prev_vx) / dt if f > 1 else 0.0
        ay = (vy - prev_vy) / dt if f > 1 else 0.0
        az = (vz - prev_vz) / dt if f > 1 else 0.0

        # Coupled spring-pendulum dynamics driven by root inertial acceleration
        substeps = 4
        h = dt / substeps
        for _ in range(substeps):
            # Mid bone responds to root acceleration + coupling from tip
            ap_mid = -stiffness * mid_p - damping * mid_vp - 0.14 * (az + 0.5 * ay) + 0.25 * stiffness * (tip_p - mid_p)
            ar_mid = -stiffness * mid_r - damping * mid_vr - 0.16 * ax + 0.25 * stiffness * (tip_r - mid_r)
            mid_vp += ap_mid * h
            mid_vr += ar_mid * h
            mid_p = max(-1.2, min(1.2, mid_p + mid_vp * h))
            mid_r = max(-1.2, min(1.2, mid_r + mid_vr * h))

            # Tip bone lags behind Mid bone (classic follow-through & overlap)
            ap_tip = -stiffness * 0.75 * (tip_p - mid_p) - damping * 0.8 * tip_vp - 0.10 * az
            ar_tip = -stiffness * 0.75 * (tip_r - mid_r) - damping * 0.8 * tip_vr - 0.12 * ax
            tip_vp += ap_tip * h
            tip_vr += ar_tip * h
            tip_p = max(-1.4, min(1.4, tip_p + tip_vp * h))
            tip_r = max(-1.4, min(1.4, tip_r + tip_vr * h))

        # Apply to real Blender pose bones
        pb_root.location = (rx, ry, rz)
        pb_root.rotation_euler = Euler((0.0, 0.0, ryaw), "XYZ")
        pb_mid.rotation_euler = Euler((mid_p, 0.0, mid_r), "XYZ")
        pb_tip.rotation_euler = Euler((tip_p, 0.0, tip_r), "XYZ")

        records.append(
            {
                "clip_id": clip_id,
                "frame": f,
                "time_s": round(t, 6),
                "root_pos": [rx, ry, rz],
                "root_vel": [vx, vy, vz],
                "root_yaw": ryaw,
                "stiffness": stiffness,
                "damping": damping,
                "mid_angles": [mid_p, mid_r],
                "tip_angles": [tip_p, tip_r],
            }
        )

        prev_rx, prev_ry, prev_rz = rx, ry, rz
        prev_vx, prev_vy, prev_vz = vx, vy, vz

    return records


def main():
    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    num_clips = int(os.environ.get("NUM_CLIPS", "120"))
    out_dir = data_root / "raw" / "secondary-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "secondary_stage11_v1.jsonl"

    arm_obj = build_armature()
    rng = random.Random(1100)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for clip_idx in range(num_clips):
            for rec in simulate_clip(arm_obj, clip_idx, rng):
                f.write(json.dumps(rec) + "\n")
                total += 1
            if (clip_idx + 1) % 30 == 0:
                print(f"Generated {clip_idx + 1}/{num_clips} armature clips ({total} frames)", flush=True)

    print(f"DONE: {total} armature frames written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
