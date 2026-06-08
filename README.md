# SML 6D Pose Estimation — Prototype

Minimal pipeline: synthetic data generation → model training → live webcam demo.  
Built for the Carologistics / RoboCup Smart Manufacturing League Warehouse Track.

---

## Setup

```bash
git clone <this-repo>
cd sml_pose_demo

# Python deps (recommend a venv or conda env)
pip install -r requirements.txt

# BlenderProc also needs Blender internally — it downloads it automatically:
blenderproc download haven          # HDR backgrounds (~1 GB)
blenderproc download cc_textures    # table surface textures (~500 MB)
```

---

## Step 1 — Generate placeholder meshes

```bash
python make_meshes.py
# → models/eurobox.ply
# → models/duplo_2x2.ply
```

Replace these with proper CAD meshes when available:
- LEGO Duplo: https://www.thingiverse.com/thing:3806878
- Euro box:   model in Blender or export from the SML GitHub assets

---

## Step 2 — Generate synthetic training data

```bash
# LEGO Duplo 2×2 — 5 000 images
blenderproc run generate_data.py \
    --obj  models/duplo_2x2.ply \
    --n    5000 \
    --out  data/train

# Euro box — 2 000 images
blenderproc run generate_data.py \
    --obj  models/eurobox.ply \
    --n    2000 \
    --out  data/train
```

Generation speed: ~1–2 images/sec on a modern GPU.  
5 000 images ≈ 45–90 min.

---

## Step 3 — Train

```bash
python train.py \
    --data   data/train \
    --mesh   models/duplo_2x2.ply \
    --epochs 30 \
    --batch  16 \
    --out    models/sccn_duplo.pth
```

GPU memory: ~4 GB at batch=16.  
Training time: ~2 h on an RTX 4070 / 5060 Ti for 30 epochs.

---

## Step 4 — Live demo

### With trained model (webcam)
```bash
python demo.py \
    --model models/sccn_duplo.pth \
    --mesh  models/duplo_2x2.ply
```

### With trained model (video file)
```bash
python demo.py \
    --model models/sccn_duplo.pth \
    --mesh  models/duplo_2x2.ply \
    --video test.mp4
```

### Without any model (shows rotating bbox overlay — useful before training)
```bash
python demo.py --mesh models/duplo_2x2.ply --dummy
```

**Controls:** `Q` / `ESC` quit · `S` save frame · `R` reset FPS counter

---

## Camera intrinsics

Defaults match the **Intel RealSense D435** at 1280×720.  
Override if using a different camera:

```bash
python demo.py --mesh models/duplo_2x2.ply \
    --fx 615 --fy 615 --cx 320 --cy 240   # e.g. 640×480 webcam
```

---

## Project structure

```
sml_pose_demo/
├── generate_data.py   # BlenderProc synthetic data pipeline
├── model.py           # SCCNLite architecture + loss functions
├── train.py           # Training loop + dataset loader
├── demo.py            # Live webcam / video inference + 3D overlay
├── make_meshes.py     # Generate placeholder .ply meshes
├── requirements.txt
├── models/            # .ply meshes + .pth checkpoints
└── data/
    └── train/         # Generated images + annotations.json
```

---

## Next steps (after demo is working)

1. **Better meshes** — replace box primitives with real Thingiverse/CAD models
2. **Fine-tune on real data** — 50–100 real photos closes the sim-to-real gap fast
3. **ROS node** — wrap `demo.py` inference as a ROS2 node publishing `geometry_msgs/PoseStamped`
4. **Integration** — connect pose TF frame to the visual servoing / grasping stack

---

## References

- SCCN: *Sparse Color-Code Net*, arxiv 2406.02977
- BlenderProc: https://github.com/DLR-RM/BlenderProc
- LEGO Duplo models: https://www.thingiverse.com/thing:3806878
- Carologistics: https://carologistics.org