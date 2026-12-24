"""Blender-Rust-AI Viewport Add-on (Blender 4.x / 5.x).

Install via Edit > Preferences > Add-ons > Install from Disk, then open
the 3D Viewport N-panel > "Blender-Rust-AI" tab.
"""

bl_info = {
    "name": "Blender-Rust-AI Physics Studio",
    "author": "Kenan AY",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Blender-Rust-AI",
    "description": "Visualize real ML physics trajectories (Ground Truth vs Stage 7.3 vs Stage 8 Hybrid Ensemble) and run Rust CLI rollouts inside Blender.",
    "category": "Physics",
}

import json
import subprocess
from pathlib import Path
import bpy


def _make_material(name: str, rgba: tuple[float, float, float, float]):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.35
    return mat


def _create_poly_curve(name: str, points: list[list[float]], rgba: tuple[float, float, float, float]):
    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.025
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for i, (x, y, z) in enumerate(points):
        spline.points[i].co = (x, y, z, 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(_make_material(f"{name}_Mat", rgba))
    return obj


class BRAI_Properties(bpy.types.PropertyGroup):
    project_root: bpy.props.StringProperty(
        name="Project Root",
        subtype="DIR_PATH",
        default="/Volumes/KENANAY/Blender-Rust-AI",
    )
    sim_index: bpy.props.IntProperty(
        name="Simulation Index",
        default=0,
        min=0,
        max=5,
    )
    last_cli_summary: bpy.props.StringProperty(
        name="Last CLI Summary",
        default="Hazır. Rollout çalıştırmak için butona basın.",
    )


class BRAI_OT_LoadTrajectories(bpy.types.Operator):
    bl_idname = "brai.load_trajectories"
    bl_label = "Gerçek Yörüngeleri Sahneye Yükle"
    bl_description = "apps/web/trajectories.json dosyasından Ground Truth, Stage 7.3 ve Stage 8 Hybrid eğrilerini 3B sahneye çizer"

    def execute(self, context):
        props = context.scene.brai_props
        root = Path(bpy.path.abspath(props.project_root))
        traj_path = root / "apps" / "web" / "trajectories.json"
        if not traj_path.exists():
            self.report({"ERROR"}, f"trajectories.json bulunamadı: {traj_path}")
            return {"CANCELLED"}

        data = json.loads(traj_path.read_text(encoding="utf-8"))
        trajs = data.get("trajectories", [])
        if not trajs:
            self.report({"ERROR"}, "Yörünge verisi boş")
            return {"CANCELLED"}

        idx = min(props.sim_index, len(trajs) - 1)
        t = trajs[idx]

        # Remove previous BRAI curves
        for obj in list(bpy.data.objects):
            if obj.name.startswith("BRAI_"):
                bpy.data.objects.remove(obj, do_unlink=True)

        _create_poly_curve("BRAI_GroundTruth", t["ground_truth"], (0.22, 0.74, 0.97, 1.0))
        _create_poly_curve("BRAI_Stage8_Hybrid", t["stage8_ensemble_hybrid"], (0.20, 0.83, 0.60, 1.0))
        _create_poly_curve("BRAI_Stage7_3_Baseline", t["stage7_3_baseline"], (0.98, 0.44, 0.52, 1.0))

        props.last_cli_summary = (
            f"{t['simulation_id']} yüklendi | "
            f"Stage 7.3: {t['baseline_rmse_m']:.3f}m → Stage 8 Hybrid: {t['ensemble_hybrid_rmse_m']:.3f}m"
        )
        self.report({"INFO"}, props.last_cli_summary)
        return {"FINISHED"}


class BRAI_OT_RunEnsembleRollout(bpy.types.Operator):
    bl_idname = "brai.run_ensemble_rollout"
    bl_label = "Canlı Stage 8 Ensemble Rollout"
    bl_description = "physics-ai-cli üzerinden 3'lü Stage 8 Hybrid Ensemble 10-step rollout çalıştırır"

    def execute(self, context):
        props = context.scene.brai_props
        root = Path(bpy.path.abspath(props.project_root))
        cli = root / "target" / "release" / "physics-ai-cli"
        if not cli.exists():
            self.report({"ERROR"}, f"CLI bulunamadı: {cli}")
            return {"CANCELLED"}

        cmd = [
            str(cli),
            "rollout-ensemble",
            "10",
            "output/runs/stage7-4-k10-axis-scales/best_model.bin",
            "output/runs/stage8-k10-seed101/best_model.bin",
            "output/runs/stage8-k10-seed2026/best_model.bin",
            "--hybrid",
        ]
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            self.report({"ERROR"}, proc.stderr or "CLI hatası")
            return {"CANCELLED"}

        summary_lines = [
            line.strip()
            for line in proc.stdout.splitlines()
            if any(k in line for k in ("Final Position RMSE", "Drift factor", "Ground penetrations"))
        ]
        props.last_cli_summary = " | ".join(summary_lines) or "Tamamlandı"
        self.report({"INFO"}, props.last_cli_summary)
        return {"FINISHED"}


class BRAI_PT_MainPanel(bpy.types.Panel):
    bl_label = "Blender-Rust-AI"
    bl_idname = "BRAI_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blender-Rust-AI"

    def draw(self, context):
        layout = self.layout
        props = context.scene.brai_props
        layout.prop(props, "project_root")
        layout.prop(props, "sim_index")
        layout.operator("brai.load_trajectories", icon="CURVE_PATH")
        layout.operator("brai.run_ensemble_rollout", icon="PLAY")
        box = layout.box()
        box.label(text="Sonuç:", icon="INFO")
        for chunk in props.last_cli_summary.split(" | "):
            box.label(text=chunk)


CLASSES = (
    BRAI_Properties,
    BRAI_OT_LoadTrajectories,
    BRAI_OT_RunEnsembleRollout,
    BRAI_PT_MainPanel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.brai_props = bpy.props.PointerProperty(type=BRAI_Properties)


def unregister():
    del bpy.types.Scene.brai_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
