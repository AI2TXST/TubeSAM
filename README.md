# TubeSAM


**Training-Free Geometry-Guided Dense Mask Prompting for Segment Anything Models**


TubeSAM improves thin-structure segmentation by constructing geometry-guided dense mask prompts for frozen SAM2 and SAM3 models. It requires no training, fine-tuning, or learned adapters.


## Framework


![TubeSAM Framework](examples/Slide1.PNG)


*Overview of the TubeSAM framework, from structural energy extraction and stabilized dynamic programming to adaptive-width tube construction and SAM-based segmentation.*


## Visualizations


**ACP**


![ACP Results](examples/ACP.png)


**RGB-D**


![RGB-D Results](examples/RGBD.png)


**ImageÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“PointCloud**


![PointCloud Results](examples/Point.png)


**Crack500**


![Crack500 Results](examples/crack500_box.png)


**Robustness Analysis**


![DP Stabilization](examples/crack500_DP.png)


![Energy Robustness](examples/crack500_energy.png)


## Installation


Python 3.10+ and a CUDA-enabled GPU are recommended.


```bash

git clone https://github.com/AI2TXST/TubeSAM.git

cd TubeSAM

pip install -e .

```


Install the selected SAM backend separately:


- [SAM2](https://github.com/facebookresearch/sam2)

- [SAM3](https://github.com/facebookresearch/sam3)


SAM model weights are not distributed with TubeSAM. SAM3 requires its BPE vocabulary file.


## Quick Start


### RGB-only


```python

import cv2

from tubesam import TubeSAM


model = TubeSAM(model_name="sam2").load_config().load_model()


image = cv2.imread("image.png")


mask = model.predict_rgb(

    image,

    boxes=[(100, 100, 400, 300)]

)

```


### RGB + Depth


```python

import cv2

from tubesam import TubeSAM


model = TubeSAM(

    model_name="sam3",

    bpe_path="path/to/merges.txt.gz"

).load_config().load_model()


rgb = cv2.imread("rgb.png")

depth = cv2.imread("depth.png")


masks = model.predict_public(

    rgb,

    depth,

    boxes=[(100, 100, 400, 300)]

)


result = masks["fuse2"]

```


Inputs require bounding boxes in `(x1, y1, x2, y2)` pixel coordinates. Multimodal images must be spatially aligned and have matching dimensions. The current public interface accepts preprocessed depth images, not raw point-cloud files.


Run these examples from the repository root so `configs/default.yaml` can be found.


## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
