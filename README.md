# TubeSAM

**Training-Free Geometry-Guided Dense Mask Prompting for Segment Anything Models**

TubeSAM is a training-free framework for improving thin-structure segmentation with frozen **SAM2** and **SAM3** models.

Instead of relying exclusively on bounding-box prompts, TubeSAM extracts structural evidence from input images, estimates a continuous geometric backbone, constructs an adaptive-width tube, and converts the resulting geometry into a dense mask prompt.

The framework requires **no model training, fine-tuning, or learned adapters**.

## Framework

![TubeSAM Framework](examples/Slide1.PNG)

*Overview of TubeSAM: structural energy extraction, stabilized dynamic programming, adaptive-width tube construction, dense mask prompting, and segmentation using frozen SAM2/SAM3 models.*

The pipeline consists of five main stages:

1. **Structural Energy Extraction:** Compute image-based evidence that highlights candidate thin structures.
2. **Geometric Backbone Extraction:** Use stabilized dynamic programming (DP) to estimate a continuous path through the structural energy map.
3. **Adaptive-Width Tube Construction:** Estimate the local structure width around the extracted backbone based on image evidence.
4. **Dense Mask Prompt Generation:** Convert the tube geometry into dense mask logits compatible with SAM2 or SAM3.
5. **SAM Segmentation:** Combine bounding-box and dense mask prompts to obtain the final segmentation without modifying model weights.

## Visualizations

The following examples illustrate TubeSAM across different pavement and concrete crack datasets and input modalities.

### ACP Dataset

![ACP Results](examples/ACP.png)

*Qualitative segmentation examples on the ACP pavement distress dataset.*

### RGB-D Dataset

![RGB-D Results](examples/RGBD.png)

*Segmentation examples using aligned RGB and depth information.*

### Image–PointCloud Dataset

![PointCloud Results](examples/Point.png)

*Segmentation examples involving RGB images and point-cloud-derived geometric information.*

### Crack500 Dataset

![Crack500 Results](examples/crack500_box.png)

*Qualitative examples of geometry-guided segmentation on Crack500.*

### Robustness Analysis

**Geometric Backbone Stabilization**

![DP Stabilization](examples/crack500_DP.png)

*Examples illustrating geometric backbone extraction and stabilization.*

**Structural Energy Robustness**

![Energy Robustness](examples/crack500_energy.png)

*Visualization of structural energy behavior and cross-domain robustness considerations.*

## Repository Structure

```text
TubeSAM/
├── tubesam/
│   ├── __init__.py
│   ├── pipeline.py
│   ├── config.py
│   ├── io.py
│   ├── energy.py
│   ├── crack500_energy.py
│   ├── fusion.py
│   ├── backbone.py
│   ├── geometry.py
│   ├── tube.py
│   ├── prompts.py
│   └── sam_adapter.py
│
├── configs/
│   └── default.yaml
│
├── evaluation/
│   └── metrics.py
│
├── examples/
│   └── [visualization images]
│
├── pyproject.toml
├── LICENSE
└── README.md
```

### Core Modules

| File | Description |
|---|---|
| `pipeline.py` | Main TubeSAM interface. Coordinates energy extraction, backbone estimation, tube generation, prompt construction, and segmentation. |
| `config.py` | Loads configuration parameters from YAML files. |
| `io.py` | Provides input and annotation utilities for ACP-style data processing. |
| `energy.py` | Computes structural energy maps from image intensity and range information. |
| `crack500_energy.py` | Implements an alternative structural energy formulation used for Crack500 robustness experiments. |
| `fusion.py` | Combines intensity and range evidence for multimodal geometric prompting. |
| `backbone.py` | Extracts geometric backbones using stabilized dynamic programming. |
| `geometry.py` | Provides geometric processing, smoothing, continuity handling, and orientation utilities. |
| `tube.py` | Constructs adaptive-width tubes around extracted backbones. |
| `prompts.py` | Converts tube geometry into dense mask logits for SAM prompting. |
| `sam_adapter.py` | Provides model loading, image synchronization, and inference interfaces for SAM2 and SAM3. |
| `__init__.py` | Exposes the public `TubeSAM` API. |

### Configuration and Evaluation

| File | Description |
|---|---|
| `configs/default.yaml` | Default parameters for structural energy extraction and related processing. |
| `evaluation/metrics.py` | Segmentation evaluation utilities, including overlap and boundary-based metrics. |
| `pyproject.toml` | Package metadata, dependencies, and installation configuration. |

The implementation separates structural evidence extraction, geometric reasoning, and SAM inference into reusable modules.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/AI2TXST/TubeSAM.git
cd TubeSAM
```

### 2. Install TubeSAM

Python 3.10+ and a CUDA-enabled GPU are recommended.

```bash
pip install -e .
```

### 3. Install a SAM Backend

TubeSAM supports two frozen segmentation backends:

- [SAM2](https://github.com/facebookresearch/sam2)
- [SAM3](https://github.com/facebookresearch/sam3)

Install the selected backend following its official installation instructions.

SAM model weights are not distributed with TubeSAM. Model checkpoints must be obtained separately according to the corresponding model's access and licensing requirements.

For SAM3, the required BPE vocabulary file must also be available.

## Quick Start

TubeSAM provides three main inference interfaces:

| Method | Input | Description |
|---|---|---|
| `predict_rgb()` | RGB image | RGB-only geometry-guided prompting |
| `predict_public()` | RGB + Depth/Range | Multimodal prompting with aligned inputs |
| `predict()` | ACP-style inputs | Class-aware prompting for ACP pavement distress categories |

All three interfaces use geometric prompting with frozen SAM models.

### Example 1: RGB-Only Segmentation with SAM2

```python
import cv2
from tubesam import TubeSAM

# Initialize TubeSAM and load frozen SAM2
model = (
    TubeSAM(model_name="sam2")
    .load_config()
    .load_model()
)

# Read input image
image = cv2.imread("image.png")

# Bounding box: (x1, y1, x2, y2)
boxes = [(100, 100, 400, 300)]

# Run geometry-guided segmentation
mask = model.predict_rgb(
    image,
    boxes=boxes
)
```

In this example:

1. The input image provides structural evidence.
2. The bounding box defines the region of interest.
3. TubeSAM extracts the geometric backbone and constructs an adaptive-width tube.
4. The tube is converted into a dense mask prompt.
5. Frozen SAM2 produces the segmentation result.

No training or parameter optimization is performed during inference.

### Example 2: RGB + Depth Segmentation with SAM3

```python
import cv2
from tubesam import TubeSAM

# Initialize TubeSAM and load frozen SAM3
model = (
    TubeSAM(
        model_name="sam3",
        bpe_path="path/to/merges.txt.gz"
    )
    .load_config()
    .load_model()
)

# Read spatially aligned images
rgb = cv2.imread("rgb.png")
depth = cv2.imread("depth.png")

# Bounding box
boxes = [(100, 100, 400, 300)]

# Run multimodal geometry-guided segmentation
masks = model.predict_public(
    rgb,
    depth,
    boxes=boxes
)

# Access the fused-modality prediction
result = masks["fuse2"]
```

The multimodal pipeline processes intensity and depth/range evidence to construct geometry-guided prompts.

The fusion mechanism operates on structural evidence rather than modifying or retraining the underlying SAM model.

### Example 3: ACP-Style Segmentation

For ACP-style experiments, TubeSAM also provides a class-aware interface:

```python
# ACP-specific class-aware inference
result = model.predict(
    ...
)
```

This interface supports the class-dependent geometric processing used in the ACP experiments. Its inputs should follow the ACP data protocol.

## How TubeSAM Works

### 1. Structural Energy Maps

TubeSAM first converts input image evidence into structural energy maps.

For intensity-based inputs, the energy extraction considers local contrast and structural responses.

For range or depth inputs, geometric evidence is computed from local depth variations and related structural responses.

For multimodal processing, the intensity and range evidence can be combined through the fusion module.

The resulting energy map provides the basis for geometric backbone extraction.

### 2. Stabilized Dynamic Programming

The `backbone.py` module estimates a continuous geometric path through the energy map.

Dynamic programming is used to identify a high-evidence path while penalizing abrupt geometric transitions.

Additional geometric operations help improve path continuity and stability.

This stage produces a backbone describing the approximate centerline of the target structure.

### 3. Adaptive-Width Tube Construction

Instead of using only a fixed-width region around the backbone, TubeSAM estimates local tube width based on the surrounding structural energy.

The `tube.py` module constructs a connected geometric region around the extracted path.

This allows the dense prompt to better represent structures with varying apparent widths.

### 4. Dense Mask Prompting

The `prompts.py` module converts the tube into a dense mask-logit representation.

The dense prompt encodes geometric information that a bounding box alone cannot specify.

TubeSAM supplies both the bounding box and the generated dense prompt to the selected SAM backend.

### 5. Frozen SAM Inference

The `sam_adapter.py` module interfaces with SAM2 or SAM3.

The backbone and tube are computed externally; they do not require changes to SAM network architecture or model weights.

The final mask is generated through the frozen SAM model.

## Input Requirements

**Bounding Boxes**

TubeSAM currently requires externally provided bounding boxes:

```python
boxes = [
    (x1, y1, x2, y2)
]
```

Coordinates must be expressed in input-image pixels.

Bounding-box detection or automatic object localization is not included in the current public interface.

**Multimodal Alignment**

For RGB + Depth/Range inference:

- RGB and depth/range images must be spatially aligned.
- Both modalities must have matching image dimensions.
- Depth/range inputs must be converted into the image representation expected by the pipeline before inference.

**Point-Cloud Input**

The current public interface does not directly process raw PCD files.

Point-cloud data must first be converted into spatially aligned depth/range images using an appropriate preprocessing procedure.

**Execution Directory**

The default configuration is loaded from:

```text
configs/default.yaml
```

Run the provided examples from the repository root so the configuration file can be located.

## Research Scope

TubeSAM has been developed and evaluated for pavement distress and concrete crack segmentation.

The framework is motivated by challenges commonly associated with thin, elongated, and fragmented structures, including limited geometric information in box prompts and difficulties maintaining structural continuity.

Applications beyond pavement and concrete crack imagery are potential future research directions and are not claimed as experimentally validated by this repository.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

SAM2 and SAM3 are external model backends and remain subject to their respective licenses and model-access requirements.
