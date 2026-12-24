"""Open an interactive Blender rigid-body collision demo scene matching Stage 6-8."""

import bpy


def make_material(name: str, rgba: tuple[float, float, float, float]):
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.35
    return mat


def main():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene = bpy.context.scene
    scene.render.fps = 60
    scene.frame_start = 0
    scene.frame_end = 180
    scene.frame_set(0)

    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.time_scale = 1.0
    scene.rigidbody_world.substeps_per_frame = 10
    scene.rigidbody_world.solver_iterations = 10

    # Ground plane at z = 0
    bpy.ops.mesh.primitive_plane_add(size=16, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    bpy.ops.rigidbody.object_add(type="PASSIVE")
    ground.rigid_body.collision_shape = "MESH"
    ground.rigid_body.friction = 0.5
    ground.rigid_body.restitution = 0.7
    ground.data.materials.append(make_material("GroundMat", (0.12, 0.16, 0.24, 1.0)))

    # 3 collision spheres at different heights/restitutions
    specs = [
        ("Sphere_A_Cyan", (-1.0, 0.0, 3.0), 0.25, 0.75, (0.22, 0.74, 0.97, 1.0)),
        ("Sphere_B_Emerald", (0.0, 0.0, 4.2), 0.25, 0.70, (0.20, 0.83, 0.60, 1.0)),
        ("Sphere_C_Amber", (1.0, 0.0, 2.2), 0.25, 0.60, (0.98, 0.75, 0.14, 1.0)),
    ]
    for name, loc, radius, rest, color in specs:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        bpy.ops.object.shade_smooth()
        bpy.ops.rigidbody.object_add(type="ACTIVE")
        obj.rigid_body.collision_shape = "SPHERE"
        obj.rigid_body.mass = 1.0
        obj.rigid_body.friction = 0.5
        obj.rigid_body.restitution = rest
        obj.data.materials.append(make_material(f"{name}_Mat", color))

    # Camera & light
    bpy.ops.object.light_add(type="SUN", location=(4.0, -4.0, 8.0))
    bpy.context.active_object.data.energy = 3.0

    bpy.ops.object.camera_add(location=(0.0, -7.5, 3.2), rotation=(1.28, 0.0, 0.0))
    scene.camera = bpy.context.active_object

    print("Blender-Rust-AI demo sahnesi hazir! Space tusuna basarak simulasyonu oynatabilirsiniz.")


if __name__ == "__main__":
    main()
