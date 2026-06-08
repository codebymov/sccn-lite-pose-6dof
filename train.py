"""
train.py — Train SCCNLite on BlenderProc HDF5 data.

The dataset projects mesh surface samples into the resized image using
the saved (R, t, K) (OpenCV convention) and z-buffer-splats their
normalized XYZ as RGB color codes. The crop and code-target are taken
at the same seg bbox so they correspond pixel-for-pixel after resizing
to CROP_SIZE.
"""
import argparse
import os
import numpy as np
import cv2
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import h5py

from model import SCCNLite, SegLoss, CodeLoss, build_codebook


def project_and_splat(verts, norm_colors, R, t, K, img_h, img_w):
    """
    Project (N,3) mesh-frame points using OpenCV pose (R, t, K) into an
    image of size (img_h, img_w) and z-buffer-splat their normalized
    XYZ colors. Returns (code_img [H,W,3] float32, mask [H,W] bool).
    """
    pts_cam = (R @ verts.T).T + t                                  # (N,3)
    visible = pts_cam[:, 2] > 1e-4
    if not visible.any():
        return (np.zeros((img_h, img_w, 3), dtype=np.float32),
                np.zeros((img_h, img_w),   dtype=bool))

    pts_cam = pts_cam[visible]
    norm    = norm_colors[visible]

    uvw = (K @ pts_cam.T).T
    uv  = uvw[:, :2] / uvw[:, 2:3]
    u   = np.round(uv[:, 0]).astype(np.int32)
    v   = np.round(uv[:, 1]).astype(np.int32)

    in_img = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u, v   = u[in_img], v[in_img]
    norm   = norm[in_img]
    z      = pts_cam[in_img, 2]

    code_img = np.zeros((img_h, img_w, 3), dtype=np.float32)
    mask     = np.zeros((img_h, img_w),    dtype=bool)
    if len(z) == 0:
        return code_img, mask

    # Sort far-to-near so the nearest depth gets written last per pixel.
    order = np.argsort(-z)
    code_img[v[order], u[order]] = norm[order]
    mask[v[order], u[order]] = True
    return code_img, mask


class PoseDataset(Dataset):
    CROP = SCCNLite.CROP_SIZE

    def __init__(self, data_dir, mesh_pts, img_size=(480, 640),
                 splat_dilate=2):
        """
        mesh_pts — (N,3) sampled surface points of the object mesh, in
                   the mesh's local frame.
        splat_dilate — radius of the dilation kernel applied to the
                       per-pixel splat. 0 disables. Helps densify the
                       sparse target so the L1 loss has more signal.
        """
        self.img_h, self.img_w = img_size
        self.splat_dilate = splat_dilate
        self.verts = np.asarray(mesh_pts, dtype=np.float32)
        # build_codebook returns (norm[0..1], rgb_uint8, lo, range).
        self.norm_verts, self.rgb_codes, self.v_lo, self.v_rng = \
            build_codebook(self.verts)

        self.files = sorted(
            [os.path.join(data_dir, f)
             for f in os.listdir(data_dir)
             if f.endswith('.hdf5') and f.split('.')[0].isdigit()],
            key=lambda p: int(os.path.basename(p).split('.')[0])
        )
        print(f"Dataset: {len(self.files)} files in {data_dir}")
        assert len(self.files) > 0, f"No HDF5 files found in {data_dir}"

    def __len__(self):
        return len(self.files)

    def _empty_crop(self):
        return (torch.zeros(3, self.CROP, self.CROP),
                torch.zeros(3, self.CROP, self.CROP),
                torch.zeros(1, self.CROP, self.CROP))

    def __getitem__(self, idx):
        path = self.files[idx]
        with h5py.File(path, 'r') as f:
            img_np = np.array(f['colors'],              dtype=np.uint8)
            seg_np = np.array(f['category_id_segmaps'], dtype=np.int32)
            R      = np.array(f['R'],                   dtype=np.float32)
            t      = np.array(f['t'],                   dtype=np.float32)
            K      = np.array(f['K'],                   dtype=np.float32)

        H_orig, W_orig = img_np.shape[:2]

        # Resize image and segmentation to model input resolution.
        img = cv2.resize(img_np, (self.img_w, self.img_h))
        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        seg = cv2.resize(seg_np.astype(np.uint8),
                         (self.img_w, self.img_h),
                         interpolation=cv2.INTER_NEAREST)
        mask_full = torch.from_numpy((seg > 0).astype(np.float32)).unsqueeze(0)

        # Scale K to match the resized image so the projection lands on
        # the same pixels as the rendered object.
        sx = self.img_w / W_orig
        sy = self.img_h / H_orig
        K_rs = K.copy()
        K_rs[0, 0] *= sx; K_rs[0, 2] *= sx
        K_rs[1, 1] *= sy; K_rs[1, 2] *= sy

        ys, xs = np.where(seg > 0)
        if len(xs) == 0:
            crop, code_target, code_mask = self._empty_crop()
            return {
                'img':         img_t,
                'mask':        mask_full,
                'crop':        crop,
                'code_target': code_target,
                'code_mask':   code_mask,
                'R':           torch.from_numpy(R),
                't':           torch.from_numpy(t),
                'K':           torch.from_numpy(K_rs),
            }

        pad = 10
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(self.img_w - 1, int(xs.max()) + pad)
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(self.img_h - 1, int(ys.max()) + pad)

        crop_np = img[y1:y2, x1:x2]
        if crop_np.size == 0:
            crop, code_target, code_mask = self._empty_crop()
            return {
                'img':         img_t,
                'mask':        mask_full,
                'crop':        crop,
                'code_target': code_target,
                'code_mask':   code_mask,
                'R':           torch.from_numpy(R),
                't':           torch.from_numpy(t),
                'K':           torch.from_numpy(K_rs),
            }

        crop_rs = cv2.resize(crop_np, (self.CROP, self.CROP))
        crop = torch.from_numpy(crop_rs).permute(2, 0, 1).float() / 255.0

        # Build code target on the resized image, then crop+resize it to
        # match the image crop the model sees.
        code_full, splat_mask = project_and_splat(
            self.verts, self.norm_verts, R, t, K_rs, self.img_h, self.img_w,
        )
        if self.splat_dilate > 0 and splat_mask.any():
            k = 2 * self.splat_dilate + 1
            kernel = np.ones((k, k), np.uint8)
            splat_u8 = splat_mask.astype(np.uint8)
            dilated_mask = cv2.dilate(splat_u8, kernel)
            # Replicate code values into dilated neighbours via per-channel
            # max-distance dilation = same dilation kernel on each channel.
            for c in range(3):
                code_full[..., c] = cv2.dilate(code_full[..., c], kernel)
            splat_mask = dilated_mask.astype(bool)

        # Restrict the code target to the seg mask so we never train on
        # codes that landed on background pixels (e.g. silhouette edge).
        seg_bool = seg > 0
        valid_mask = splat_mask & seg_bool

        code_crop = code_full[y1:y2, x1:x2]
        valid_crop = valid_mask[y1:y2, x1:x2].astype(np.uint8)

        code_crop_rs  = cv2.resize(code_crop,  (self.CROP, self.CROP),
                                   interpolation=cv2.INTER_NEAREST)
        valid_crop_rs = cv2.resize(valid_crop, (self.CROP, self.CROP),
                                   interpolation=cv2.INTER_NEAREST)

        code_target = torch.from_numpy(code_crop_rs).permute(2, 0, 1).float()
        code_mask   = torch.from_numpy(valid_crop_rs.astype(np.float32)).unsqueeze(0)

        return {
            'img':         img_t,
            'mask':        mask_full,
            'crop':        crop,
            'code_target': code_target,
            'code_mask':   code_mask,
            'R':           torch.from_numpy(R),
            't':           torch.from_numpy(t),
            'K':           torch.from_numpy(K_rs),
        }


def _load_mesh_points(mesh_path, n_samples=8192):
    """Load mesh and return (N,3) surface samples. Falls back to mesh
    vertices if there are no triangles (legacy point-cloud PLYs)."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.triangles) > 0:
        pcd = mesh.sample_points_uniformly(number_of_points=n_samples)
        return np.asarray(pcd.points, dtype=np.float32)
    return np.asarray(mesh.vertices, dtype=np.float32)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    verts = _load_mesh_points(args.mesh, n_samples=8192)
    print(f"Mesh surface samples: {verts.shape[0]}")

    dataset = PoseDataset(args.data, verts)
    loader  = DataLoader(dataset, batch_size=args.batch,
                         shuffle=True, num_workers=2, pin_memory=True)

    model     = SCCNLite().to(device)
    seg_loss  = SegLoss()
    code_loss = CodeLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_loss = float('inf')
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else '.',
                exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {'seg': 0.0, 'code': 0.0, 'total': 0.0}
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in pbar:
            img         = batch['img'].to(device)
            mask_gt     = batch['mask'].to(device)
            crop        = batch['crop'].to(device)
            code_target = batch['code_target'].to(device)
            code_mask   = batch['code_mask'].to(device)

            seg_logits, code_pred = model(img, crop)
            l_seg  = seg_loss(seg_logits, mask_gt)
            l_code = code_loss(code_pred, code_target, code_mask)
            loss   = l_seg + l_code

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

            n = pbar.n + 1
            running['seg']   += l_seg.item()
            running['code']  += l_code.item()
            running['total'] += loss.item()
            pbar.set_postfix({k: f"{v/n:.4f}" for k, v in running.items()})

        scheduler.step()
        avg = running['total'] / len(loader)
        if avg < best_loss:
            best_loss = avg
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'loss': best_loss}, args.out)
            print(f"  ✓ checkpoint saved (loss={best_loss:.4f})")

    print(f"Done. Best loss: {best_loss:.4f} → {args.out}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data',   required=True)
    p.add_argument('--mesh',   required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch',  type=int, default=16)
    p.add_argument('--out',    default='models/sccn_duplo.pth')
    train(p.parse_args())
