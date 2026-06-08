"""
demo.py — Live 6D pose estimation demo.

Runs SCCNLite inference on a webcam (or video file) and draws a 3D
bounding box around the detected object in real time.

Usage:
    # Live webcam
    python demo.py --model models/sccn_duplo.pth --mesh models/duplo_2x2.ply

    # Video file
    python demo.py --model models/sccn_duplo.pth --mesh models/eurobox.ply \
                   --video test_clip.mp4

    # Without a trained model (shows pipeline skeleton, useful for demo-before-training)
    python demo.py --mesh models/duplo_2x2.ply --dummy

Controls:
    Q / ESC  — quit
    S        — save current frame
    R        — reset FPS counter
"""

import argparse
import time
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import SCCNLite, build_codebook


# ---------------------------------------------------------------------------
# RealSense D435 intrinsics (override via --fx --fy --cx --cy if needed)
# ---------------------------------------------------------------------------
DEFAULT_K = np.array([
    [908.0,   0.0, 640.0],
    [  0.0, 908.0, 360.0],
    [  0.0,   0.0,   1.0],
], dtype=np.float32)


# ---------------------------------------------------------------------------
# 3D bounding box corners from mesh AABB
# ---------------------------------------------------------------------------

def aabb_corners(verts: np.ndarray) -> np.ndarray:
    """Return the 8 corners of the axis-aligned bounding box (3D)."""
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    corners = np.array([
        [lo[0], lo[1], lo[2]],
        [hi[0], lo[1], lo[2]],
        [hi[0], hi[1], lo[2]],
        [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]],
        [hi[0], lo[1], hi[2]],
        [hi[0], hi[1], hi[2]],
        [lo[0], hi[1], hi[2]],
    ], dtype=np.float32)
    return corners


EDGES = [
    (0,1),(1,2),(2,3),(3,0),   # bottom face
    (4,5),(5,6),(6,7),(7,4),   # top face
    (0,4),(1,5),(2,6),(3,7),   # verticals
]


# ---------------------------------------------------------------------------
# Project 3D points → 2D
# ---------------------------------------------------------------------------

def project(pts3d, R, t, K):
    """pts3d: (N,3) → uvs: (N,2) pixel coords."""
    pts_cam = (R @ pts3d.T).T + t          # (N,3)
    uvw = (K @ pts_cam.T).T                # (N,3)
    z = uvw[:, 2:3].clip(min=1e-6)
    return (uvw[:, :2] / z).astype(int)


# ---------------------------------------------------------------------------
# Draw 3D bounding box on frame
# ---------------------------------------------------------------------------

def draw_bbox_3d(frame, corners_2d, color=(0, 255, 0), thickness=2):
    for i, j in EDGES:
        pt1 = tuple(corners_2d[i])
        pt2 = tuple(corners_2d[j])
        cv2.line(frame, pt1, pt2, color, thickness, cv2.LINE_AA)
    # Highlight top face in a different colour
    for i, j in EDGES[4:8]:
        pt1 = tuple(corners_2d[i])
        pt2 = tuple(corners_2d[j])
        cv2.line(frame, pt1, pt2, (0, 200, 255), thickness, cv2.LINE_AA)


def draw_axes(frame, R, t, K, length=0.05):
    """Draw RGB XYZ axes at the object origin."""
    origin   = np.array([[0, 0, 0]], dtype=np.float32)
    x_axis   = np.array([[length, 0, 0]], dtype=np.float32)
    y_axis   = np.array([[0, length, 0]], dtype=np.float32)
    z_axis   = np.array([[0, 0, length]], dtype=np.float32)

    o  = project(origin, R, t, K)[0]
    xa = project(x_axis, R, t, K)[0]
    ya = project(y_axis, R, t, K)[0]
    za = project(z_axis, R, t, K)[0]

    cv2.arrowedLine(frame, tuple(o), tuple(xa), (0, 0, 255),   2, tipLength=0.3)  # X red
    cv2.arrowedLine(frame, tuple(o), tuple(ya), (0, 255, 0),   2, tipLength=0.3)  # Y green
    cv2.arrowedLine(frame, tuple(o), tuple(za), (255, 100, 0), 2, tipLength=0.3)  # Z blue


# ---------------------------------------------------------------------------
# PnP pose from color-code predictions
# ---------------------------------------------------------------------------

def solve_pnp(code_pred_np, codebook_norm, codebook_3d_metric, K,
              crop_to_image, mask=None):
    """
    code_pred_np       — (H, W, 3) predicted color codes in [0,1]
    codebook_norm      — (N, 3) normalised codebook (matches code space)
    codebook_3d_metric — (N, 3) corresponding mesh-frame 3D points (metres)
    K                  — (3, 3) camera intrinsics for the IMAGE that
                         crop_to_image maps into (NOT the crop).
    crop_to_image      — callable mapping (M, 2) crop pixel coords →
                         (M, 2) image pixel coords compatible with K.
    mask               — (H, W) binary, optional foreground mask.

    Returns R (3,3), t (3,) or None if PnP fails.
    """
    H, W = code_pred_np.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W]
    pts2d_crop = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    codes = code_pred_np.reshape(-1, 3)

    if mask is not None:
        fg = mask.ravel() > 0.5
        pts2d_crop = pts2d_crop[fg]
        codes = codes[fg]

    if len(pts2d_crop) < 6:
        return None, None

    # Subsample for speed.
    step = max(1, len(pts2d_crop) // 500)
    pts2d_crop = pts2d_crop[::step]
    codes_s    = codes[::step]

    # Map crop pixels into the image frame K is in.
    pts2d = crop_to_image(pts2d_crop).astype(np.float32)

    # Nearest-neighbour code → mesh point.
    diff  = codes_s[:, None, :] - codebook_norm[None, :, :]
    dists = (diff ** 2).sum(axis=2)
    idxs  = dists.argmin(axis=1)
    pts3d = codebook_3d_metric[idxs].astype(np.float32)

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d, pts2d, K, None,
        reprojectionError=5.0,
        iterationsCount=100,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 4:
        return None, None

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.ravel()


# ---------------------------------------------------------------------------
# Inference on a single frame
# ---------------------------------------------------------------------------

@torch.inference_mode()
def infer(model, frame_bgr, device, K, codebook_norm, codebook_3d_metric,
          corners_3d, img_size=(480, 640)):
    H, W = img_size
    Hf, Wf = frame_bgr.shape[:2]

    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_rs  = cv2.resize(img_rgb, (W, H))
    img_t   = torch.from_numpy(img_rs).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

    # Stage 1: segmentation
    seg_logits = model.segment(img_t)
    mask = torch.sigmoid(seg_logits).squeeze().cpu().numpy()

    if mask.max() < 0.3:
        return frame_bgr, False

    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return frame_bgr, False

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    scale_x = Wf / W
    scale_y = Hf / H

    pad = 10
    x1c, y1c = max(0, x1-pad), max(0, y1-pad)
    x2c, y2c = min(W-1, x2+pad), min(H-1, y2+pad)

    crop_np = img_rs[y1c:y2c, x1c:x2c]
    if crop_np.size == 0:
        return frame_bgr, False

    crop_h_pix = y2c - y1c
    crop_w_pix = x2c - x1c
    if crop_h_pix <= 0 or crop_w_pix <= 0:
        return frame_bgr, False

    crop_t = torch.from_numpy(crop_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    crop_t = F.interpolate(crop_t, size=(SCCNLite.CROP_SIZE, SCCNLite.CROP_SIZE),
                           mode="bilinear", align_corners=False)

    code_pred = model.predict_codes(crop_t).squeeze(0).permute(1, 2, 0).cpu().numpy()
    crop_mask = (code_pred.sum(axis=2) > 0.05).astype(np.float32)

    # Map crop pixel (u_c, v_c) → original-image pixel coords matching K.
    cs = SCCNLite.CROP_SIZE
    def crop_to_image(pts):
        u_resized = x1c + pts[:, 0] * (crop_w_pix / cs)
        v_resized = y1c + pts[:, 1] * (crop_h_pix / cs)
        u_orig = u_resized * scale_x
        v_orig = v_resized * scale_y
        return np.stack([u_orig, v_orig], axis=1)

    R, t = solve_pnp(code_pred, codebook_norm, codebook_3d_metric, K,
                     crop_to_image, crop_mask)

    vis = frame_bgr.copy()

    if R is not None:
        # K is the original-frame intrinsics, so projections land directly
        # in the original frame.
        corners_2d = project(corners_3d, R, t, K)
        draw_bbox_3d(vis, corners_2d)
        draw_axes(vis, R, t, K)
        cv2.putText(vis, "Pose: OK", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(vis, "PnP failed", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

    # Draw segmentation overlay
    mask_full = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]))
    overlay = vis.copy()
    overlay[mask_full > 0.5] = overlay[mask_full > 0.5] * 0.6 + np.array([0, 60, 0])
    vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

    return vis, R is not None


# ---------------------------------------------------------------------------
# Dummy mode — shows the pipeline with a synthetic pose (no model needed)
# ---------------------------------------------------------------------------

def dummy_infer(frame_bgr, corners_3d, K, t_offset=0):
    """Rotate a synthetic pose over time to demo the overlay."""
    angle = (time.time() + t_offset) * 0.5
    R = np.array([
        [ np.cos(angle), 0, np.sin(angle)],
        [             0, 1,             0],
        [-np.sin(angle), 0, np.cos(angle)],
    ], dtype=np.float32)
    t = np.array([0, 0, 0.3], dtype=np.float32)

    vis = frame_bgr.copy()
    corners_2d = project(corners_3d, R, t, K)
    # Centre in frame
    cx, cy = frame_bgr.shape[1]//2, frame_bgr.shape[0]//2
    corners_2d += np.array([[cx - corners_2d[:,0].mean(),
                              cy - corners_2d[:,1].mean()]], dtype=int)
    draw_bbox_3d(vis, corners_2d, color=(255, 100, 0))
    draw_axes(vis, R, t, K)
    cv2.putText(vis, "DUMMY MODE — no model loaded", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2)
    return vis


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args):
    import open3d as o3d

    # Load mesh; sample dense surface points if it's a real triangle mesh.
    mesh   = o3d.io.read_triangle_mesh(args.mesh)
    if len(mesh.triangles) > 0:
        pcd = mesh.sample_points_uniformly(number_of_points=4096)
        codebook_metric = np.asarray(pcd.points, dtype=np.float32)
        verts_for_aabb  = np.asarray(mesh.vertices)
    else:
        # Legacy point-cloud PLY.
        verts_for_aabb  = np.asarray(mesh.vertices)
        codebook_metric = verts_for_aabb.astype(np.float32)

    corners_3d = aabb_corners(verts_for_aabb)
    norm_verts, rgb_codes, v_lo, v_rng = build_codebook(codebook_metric)
    codebook_norm = norm_verts.astype(np.float32)

    # Camera intrinsics
    K = DEFAULT_K.copy()
    if args.fx: K[0,0] = args.fx
    if args.fy: K[1,1] = args.fy
    if args.cx: K[0,2] = args.cx
    if args.cy: K[1,2] = args.cy

    # Device + model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = None

    if not args.dummy:
        if not args.model or not __import__("os").path.exists(args.model):
            print("[warn] No model checkpoint found — falling back to dummy mode.")
            args.dummy = True
        else:
            model = SCCNLite().to(device)
            ckpt  = torch.load(args.model, map_location=device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            print(f"Loaded model from {args.model} (epoch {ckpt.get('epoch', '?')})")

    # Video source
    src = 0 if not args.video else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open video source: {src}")

    print("\nRunning — press Q or ESC to quit, S to save frame, R to reset FPS.")

    fps_counter, fps_t0, fps = 0, time.time(), 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if args.dummy:
            vis = dummy_infer(frame, corners_3d, K)
        else:
            vis, _ = infer(model, frame, device, K,
                           codebook_norm, codebook_metric, corners_3d)

        # FPS overlay
        fps_counter += 1
        elapsed = time.time() - fps_t0
        if elapsed >= 1.0:
            fps      = fps_counter / elapsed
            fps_counter = 0
            fps_t0   = time.time()

        cv2.putText(vis, f"FPS: {fps:.1f}", (10, vis.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(vis, f"Device: {device}", (10, vis.shape[0] - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("SML 6D Pose Demo", vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            fname = f"frame_{int(time.time())}.png"
            cv2.imwrite(fname, vis)
            print(f"Saved: {fname}")
        elif key == ord("r"):
            fps_counter, fps_t0 = 0, time.time()

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None,   help="Path to trained .pth checkpoint")
    p.add_argument("--mesh",  required=True,  help="Object mesh (.ply)")
    p.add_argument("--video", default=None,   help="Video file (default: webcam)")
    p.add_argument("--dummy", action="store_true",
                   help="Run without a model — shows rotating bbox overlay")
    p.add_argument("--fx",    type=float, default=None)
    p.add_argument("--fy",    type=float, default=None)
    p.add_argument("--cx",    type=float, default=None)
    p.add_argument("--cy",    type=float, default=None)
    run(p.parse_args())