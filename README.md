# TubeSAM

**Training-Free Geometry-Guided Dense Mask Prompting for Segment Anything Models**

TubeSAM improves thin-structure segmentation with frozen **SAM2** and **SAM3** models. Instead of relying only on bounding-box prompts, it extracts structural evidence from the image, traces a continuous geometric backbone, builds an adaptive-width tube around it, and gives the tube to SAM as a dense mask prompt.

It requires **no model training, fine-tuning, or learned adapters**.

## Framework

![TubeSAM Framework](examples/Slide1.PNG)

1. **Structural energy:** image (and depth/range) evidence that highlights thin structures (`energy.py`, `fusion.py`).
2. **Geometric backbone:** stabilized dynamic programming traces a continuous centerline through the energy map, penalizing abrupt jumps (`backbone.py`, `geometry.py`).
3. **Adaptive-width tube:** the local width around the backbone is estimated from the surrounding energy (`tube.py`).
4. **Dense mask prompt:** the tube is converted into mask logits for SAM2/SAM3 (`prompts.py`).
5. **Frozen SAM:** the box and the dense prompt are passed to SAM; model weights are never changed (`sam_adapter.py`).

## Visualizations

**ACP** (pavement intensity + range)

![ACP Results](examples/ACP.png)

**RGB-D**

![RGB-D Results](examples/RGBD.png)

**Image–PointCloud**

![PointCloud Results](examples/Point.png)

**Crack500**

![Crack500 Results](examples/crack500_box.png)

**Robustness on Crack500:** backbone stabilization and structural-energy behavior

![DP Stabilization](examples/crack500_DP.png)

![Energy Robustness](examples/crack500_energy.png)

## Installation

Requirements: Python 3.10+ and an NVIDIA GPU with CUDA (SAM inference does not run on the CPU).
Install a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first.

```bash
git clone https://github.com/AI2TXST/TubeSAM.git
cd TubeSAM
pip install -e ".[fast]"
```

The optional `fast` extra installs [Numba](https://numba.pydata.org/) to speed up the geometry computation.
Without it (`pip install -e .`) the results are the same, only slower.

Then install a SAM backend following its official instructions: [SAM2](https://github.com/facebookresearch/sam2) or [SAM3](https://github.com/facebookresearch/sam3).
Weights are not distributed with TubeSAM; they are downloaded from Hugging Face on first use:

- **SAM2:** `facebook/sam2-hiera-large`, downloaded automatically.
- **SAM3:** gated checkpoint. Request access on its Hugging Face page and run `huggingface-cli login` first.
  SAM3 also needs its BPE vocabulary file (pass the path as `bpe_path`).

## Quick Start

| Method | Input | Returns (boolean masks, image size) |
|---|---|---|
| `predict_rgb(image, boxes)` | RGB image | one mask (union over all boxes) |
| `predict_public(rgb, depth, boxes)` | RGB + depth/range | `{"tube_i", "tube_r", "fuse2"}` → mask |
| `predict(intensity, range, boxes, modality)` | ACP intensity + range | `{"tube_i", "tube_r", "fuse2"}` → `{class_id: mask}` |
| `predict_both(intensity, range, boxes)` | ACP intensity + range | `{"intensity", "range"}` → the `predict()` result for that SAM input |

`tube_i`, `tube_r` and `fuse2` are the prompts built from the intensity energy, the depth/range energy, and their fusion.

### RGB only (SAM2)

```python
import cv2
from tubesam import TubeSAM

model = TubeSAM(model_name="sam2").load_config().load_model()

image = cv2.imread("image.png")
mask = model.predict_rgb(image, boxes=[(100, 100, 400, 300)])
```

### RGB + depth (SAM3)

```python
model = TubeSAM(model_name="sam3", bpe_path="path/to/merges.txt.gz").load_config().load_model()

rgb = cv2.imread("rgb.png")
depth = cv2.imread("depth.png")
masks = model.predict_public(rgb, depth, boxes=[(100, 100, 400, 300)])
result = masks["fuse2"]
```

### ACP pavement data

```python
intensity = cv2.imread("intensity.png")
range_img = cv2.imread("range.png")
boxes = [(1, (100, 100, 400, 300))]        # (class_id, (x1, y1, x2, y2)) per box

masks = model.predict(intensity, range_img, boxes, modality="intensity")   # or modality="range"
crack_mask = masks["fuse2"][1]

both = model.predict_both(intensity, range_img, boxes)   # both SAM inputs; tubes computed once
```

`class_id` follows the ACP label map. Classes `2` and `5` (sealed cracks) use the sealed-crack energy and a softer prompt.

### Evaluation

```python
from evaluation.metrics import evaluate    # run from the repository root

scores = evaluate(pred_mask, gt_mask, tol=2)    # boolean arrays of the same shape
print(scores["iou"], scores["dice"], scores["boundary_f1"])
```

### Input notes

- Images are `uint8` BGR arrays as returned by `cv2.imread`. Boxes are `(x1, y1, x2, y2)` in image pixels and must be provided; detection is not included.
- RGB and depth/range images must be spatially aligned and the same size. Raw point clouds (PCD) must first be converted into aligned depth/range images.
- `load_config()` reads `configs/default.yaml` (current directory first, then the repository). Pass a path to use other parameters.

## Repository Structure

```text
TubeSAM/
├── tubesam/
│   ├── pipeline.py          # TubeSAM class: energy → backbone → tube → prompt → SAM
│   ├── energy.py            # intensity / range structural energy
│   ├── crack500_energy.py   # alternative energy used for Crack500
│   ├── fusion.py            # intensity + range fusion
│   ├── backbone.py          # stabilized DP backbone
│   ├── geometry.py          # smoothing, gap bridging, continuity
│   ├── tube.py              # adaptive-width tube
│   ├── prompts.py           # tube → dense mask logits
│   ├── sam_adapter.py       # SAM2 / SAM3 loading and inference
│   ├── _fast.py             # faster implementations of the DP, smoothing and width steps (same results)
│   ├── io.py, config.py
├── configs/default.yaml     # energy parameters
├── evaluation/metrics.py    # IoU, Dice, precision, recall, boundary F1
├── tests/                   # checks that the faster code matches the reference code
├── benchmarks/              # geometry timing
└── examples/                # figures
```

## Runtime and Verification

The geometry steps use compiled and vectorized implementations that return exactly the same results as the reference code, which is kept in the same modules. On the ACP protocol (SAM3, RTX A5000) one image takes about 1.2 s with both inputs and all three prompts.

```bash
pip install -e ".[fast,test]"
pytest -q tests                        # faster code == reference code
python benchmarks/bench_geometry.py    # per-stage timing and agreement check
```

Set `TUBESAM_REFERENCE=1` to run the reference code instead.

## Scope

TubeSAM has been developed and evaluated for pavement distress and concrete crack segmentation. Other thin-structure domains are possible future directions but are not validated in this repository.

## License

MIT License, see [LICENSE](LICENSE). SAM2 and SAM3 are external backends subject to their own licenses and access requirements.
