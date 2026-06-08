"""
make_meshes.py — Generate placeholder .ply meshes for the EG3212 Euro box
and a LEGO Duplo 2×2 brick.

Writes proper triangle meshes (8 corners + 12 triangles per box) so
BlenderProc can render them as solids and Open3D can sample dense
surface points for the color-code codebook.

Real dimensions (metres):
  Euro box EG3212 — 300×200×120 mm
  LEGO Duplo 2×2  —  32×32×19  mm (stud height excluded)

Usage:
    python make_meshes.py
    → writes models/eurobox.ply and models/duplo_2x2.ply
"""

import os
import numpy as np

os.makedirs("models", exist_ok=True)


def box_mesh(lx, ly, lz):
    """Return (vertices [8,3], faces [12,3]) for a box centred at origin."""
    half = np.array([lx, ly, lz], dtype=np.float32) / 2
    verts = np.array([
        [-half[0], -half[1], -half[2]],   # 0
        [ half[0], -half[1], -half[2]],   # 1
        [ half[0],  half[1], -half[2]],   # 2
        [-half[0],  half[1], -half[2]],   # 3
        [-half[0], -half[1],  half[2]],   # 4
        [ half[0], -half[1],  half[2]],   # 5
        [ half[0],  half[1],  half[2]],   # 6
        [-half[0],  half[1],  half[2]],   # 7
    ], dtype=np.float32)
    # CCW outward-facing triangles
    faces = np.array([
        [0, 2, 1], [0, 3, 2],   # bottom (z = -h)
        [4, 5, 6], [4, 6, 7],   # top    (z = +h)
        [0, 1, 5], [0, 5, 4],   # -y face
        [2, 3, 7], [2, 7, 6],   # +y face
        [0, 4, 7], [0, 7, 3],   # -x face
        [1, 2, 6], [1, 6, 5],   # +x face
    ], dtype=np.int32)
    return verts, faces


def write_ply(path, verts, faces):
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in verts:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")
    print(f"Saved: {path}  ({len(verts)} verts, {len(faces)} tris)")


# Euro box EG3212 — 300×200×120 mm → metres
eb_v, eb_f = box_mesh(0.300, 0.200, 0.120)
write_ply("models/eurobox.ply", eb_v, eb_f)

# LEGO Duplo 2×2 brick — 32×32×19 mm → metres
du_v, du_f = box_mesh(0.032, 0.032, 0.019)
write_ply("models/duplo_2x2.ply", du_v, du_f)

print("\nDone. Replace with proper CAD-derived meshes when available.")
