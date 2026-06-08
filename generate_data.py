# BlenderProc requires this to be the very first line
import blenderproc as bproc

import argparse
import os
import numpy as np
import h5py

REALSENSE_FX = 908.0
REALSENSE_FY = 908.0
REALSENSE_CX = 640.0
REALSENSE_CY = 360.0
IMG_W = 1280
IMG_H = 720

# OpenGL (Blender) → OpenCV camera-frame conversion: flip Y and Z.
# Blender camera looks down -Z with +Y up; OpenCV looks down +Z with +Y down.
GL2CV = np.diag([1, -1, -1]).astype(np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n",   type=int, default=1000)
    return p.parse_args()


def clear_lights():
    """Remove every Light from the Blender scene so iterations don't accumulate."""
    import bpy
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    bproc.init()

    # Pure black world background — object lit by explicit lights only.
    import bpy
    bg = bpy.data.worlds["World"].node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0, 0, 0, 1)
    bg.inputs[1].default_value = 0.0

    obj = bproc.loader.load_obj(args.obj)[0]
    obj.set_cp("category_id", 1)
    obj.persist_transformation_into_mesh(location=True, rotation=False, scale=False)

    K_mat = np.array([
        [REALSENSE_FX, 0,            REALSENSE_CX],
        [0,            REALSENSE_FY, REALSENSE_CY],
        [0,            0,            1           ],
    ], dtype=np.float32)
    bproc.camera.set_intrinsics_from_K_matrix(
        K=K_mat, image_width=IMG_W, image_height=IMG_H,
    )

    bproc.renderer.set_max_amount_of_samples(64)
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.enable_segmentation_output(map_by=["category_id"])

    for i in range(args.n):
        # Object pose
        obj.set_location([
            np.random.uniform(-0.05, 0.05),
            np.random.uniform(-0.05, 0.05),
            0.0,
        ])
        obj.set_rotation_euler([
            np.random.uniform(-np.pi, np.pi),
            np.random.uniform(-np.pi, np.pi),
            np.random.uniform(-np.pi, np.pi),
        ])

        # Fresh lights every iteration. Without clearing, Blender accumulates
        # one light per sample and earlier scenes' lights stay in the scene.
        clear_lights()

        # Two random point lights — at least one almost always illuminates
        # the object well, so we don't get all-black renders.
        for _ in range(2):
            light = bproc.types.Light()
            light.set_type("POINT")
            light.set_location([
                np.random.uniform(-0.6, 0.6),
                np.random.uniform(-0.6, 0.6),
                np.random.uniform(0.3, 1.2),
            ])
            light.set_energy(np.random.uniform(150, 400))

        # Camera on a shell looking at origin
        location = bproc.sampler.shell(
            center=[0, 0, 0],
            radius_min=0.20,
            radius_max=0.50,
            elevation_min=20,
            elevation_max=80,
        )
        rotation_matrix = bproc.camera.rotation_from_forward_vec(
            -location, inplane_rot=np.random.uniform(-0.5, 0.5),
        )
        cam2world = bproc.math.build_transformation_mat(location, rotation_matrix)
        bproc.camera.add_camera_pose(cam2world)

        data = bproc.renderer.render()

        colors = np.array(data["colors"][0], dtype=np.uint8)
        depth  = np.array(data["depth"][0],  dtype=np.float32)
        seg    = np.array(data["category_id_segmaps"][0], dtype=np.int32)

        # Object pose in camera frame, OpenCV convention
        obj_pose_world = obj.get_local2world_mat()
        obj_pose_cam_gl = np.linalg.inv(cam2world) @ obj_pose_world
        R_gl = obj_pose_cam_gl[:3, :3]
        t_gl = obj_pose_cam_gl[:3,  3]
        R = (GL2CV @ R_gl).astype(np.float32)
        t = (GL2CV @ t_gl).astype(np.float32)

        fg = int((seg > 0).sum())

        out_path = os.path.join(args.out, f"{i}.hdf5")
        with h5py.File(out_path, "w") as f:
            f.create_dataset("colors",              data=colors)
            f.create_dataset("depth",               data=depth)
            f.create_dataset("category_id_segmaps", data=seg)
            f.create_dataset("R",                   data=R)
            f.create_dataset("t",                   data=t)
            f.create_dataset("K",                   data=K_mat)

        if i % 10 == 0:
            print(f"  [{i}/{args.n}] fg_pix={fg}  t_z={t[2]:.3f}")

        bproc.utility.reset_keyframes()

    print(f"\nDone. {args.n} images saved to {args.out}")


if __name__ == "__main__":
    main()
