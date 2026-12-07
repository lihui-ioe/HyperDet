<h1 align="center">HyperDet</h1>

<p align="center"><strong>Cross-Modal Hypergraph Fusion for Enhanced Object Detection in UAV Imagery</strong></p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#datasets">Datasets</a> · <a href="#results-and-weights">Results &amp; weights</a> · <a href="#getting-started">Getting started</a>
</p>

## Overview

HyperDet combines visible and thermal imagery for object detection. The two streams extract P1–P3 features independently, then merge at P3 to form a shared backbone. A parallel branch pools features to stride 16 and refines the paired features with DCFA. Two cross-modal adaptive hypergraph blocks take those features as input. FullPAD then injects their fused output into the P3–P5 detection pyramid.

<p align="center"><img src="figures/framework.png" width="96%" alt="HyperDet architecture with visible and thermal streams, DCFA, two CAH blocks, and a FullPAD detection pyramid"></p>

**HyperDet architecture (Fig. 3).** Reproduced from Li et al., *Journal of King Saud University Computer and Information Sciences*, 38, 183 (2026). [Paper](https://doi.org/10.1007/s44443-026-00595-9) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

| Component | Implementation |
| --- | --- |
| DCFA feature enhancement | [DCFA.py](DCFA.py) |
| Cross-modal adaptive hyperedges and message passing | [CAH.py](CAH.py) |
| FullPAD and YOLOv11-RGBT integration | [hyperdet_layers.py](hyperdet_layers.py) · [Integration patch](yolov11-rgbt.patch) |
| Detector architecture | [HyperDet.yaml](HyperDet.yaml) |

## Datasets

| Dataset | Task |
| --- | --- |
| [DroneVehicle](https://github.com/VisDrone/DroneVehicle) | Aerial vehicle detection |
| [VEDAI](https://downloads.greyc.fr/vedai/) | Aerial vehicle detection, 1024 × 1024 source imagery |
| [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) | Low-light pedestrian detection |
| [RGBT-Tiny](https://github.com/XinyiYing/RGBT-Tiny) | Visible-thermal tiny-object detection |

The released detectors use horizontal boxes. Prepare aligned visible and thermal images with identical relative filenames. Use one YOLO detection label file per image pair, with normalized `class cx cy w h` rows. Use the category order in the [weight manifest](weights/manifest.json) for validation.

```text
dataset/
├── images/
│   ├── visible/{train,val}/
│   └── infrared/{train,val}/
└── labels/
    └── visible/{train,val}/
```

In the dataset YAML, set `path` to the dataset root, `train` to `images/visible/train`, `val` to `images/visible/val`, and `names` to the ordered category list. For a test split, set `test` to its visible image directory with the same thermal and label layout.

## Results and weights

These numbers are the validation metrics stored with the selected checkpoints in the training archive. For each dataset, we selected the available HyperDet-S `best.pt` with the highest stored mAP50 among matching runs. Each download contains the model tensors, scale, and category names. The [manifest](weights/manifest.json) records the selected run, epoch, checksum, and original checkpoint checksum.

| Dataset | Model | Seed | Best epoch | mAP50 (%) | mAP50–95 (%) | Weights |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| DroneVehicle | HyperDet-S | 33 | 230 | 87.46 | 67.08 | [Download](weights/hyperdet-s-dronevehicle.pt?raw=true) |
| VEDAI-1024 | HyperDet-S | 33 | 127 | 81.83 | 52.91 | [Download](weights/hyperdet-s-vedai1024.pt?raw=true) |
| LLVIP | HyperDet-S | 33 | 149 | 96.59 | 66.50 | [Download](weights/hyperdet-s-llvip.pt?raw=true) |
| RGBT-Tiny | HyperDet-S | 33 | 92 | 43.51 | 19.47 | [Download](weights/hyperdet-s-rgbt-tiny.pt?raw=true) |

## Getting started

### 1. Environment

Use Python 3.10 and install PyTorch with a build appropriate to your accelerator. The integration was checked with PyTorch 2.3 and torchvision 0.18.

```bash
git clone https://github.com/lihui-ioe/HyperDet.git
git clone https://github.com/wandahangFY/YOLOv11-RGBT.git
git -C YOLOv11-RGBT checkout 9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7
git -C YOLOv11-RGBT apply ../HyperDet/yolov11-rgbt.patch
python -m pip install -e ./YOLOv11-RGBT
python -m pip install einops==0.8.1 timm==1.0.7 albumentations==2.0.8
cd HyperDet
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. Train

Point `data` at the dataset YAML prepared above. The example trains the S model on GPU 0.

```bash
yolo detect train model=HyperDet.yaml data=/path/to/data.yaml \
  use_simotm=RGBT channels=4 'pairs_rgb_ir=[visible,infrared]' \
  imgsz=640 epochs=200 batch=16 device=0 seed=33
```

### 3. Evaluate or run a forward pass

```bash
python hyperdet.py --weights weights/hyperdet-s-dronevehicle.pt \
  --data /path/to/dronevehicle.yaml --split val --size 640 --device 0

python hyperdet.py --weights weights/hyperdet-s-dronevehicle.pt --size 640
```

For direct PyTorch inference, use `load_hyperdet()` from [hyperdet.py](hyperdet.py). Pass a normalized tensor in `B × 4 × H × W` order with RGB first and thermal last. The second command exercises this path with a synthetic input.

## Acknowledgments

HyperDet integrates with [YOLOv11-RGBT](https://github.com/wandahangFY/YOLOv11-RGBT) and uses the FullPAD gated distribution operation described by [YOLOv13](https://github.com/iMoonLab/YOLOv13). The upstream YOLOv11-RGBT framework is distributed under its own AGPL-3.0 license.

## Cite this work

If you use HyperDet in your research, please cite [the published paper](https://doi.org/10.1007/s44443-026-00595-9).

```bibtex
@article{li2026hyperdet,
  author  = {Li, Hui and Ma, Jianbo and Zhang, Jianlin and Luo, Hui
             and Zuo, Haorui and Wu, Yunhao and Tan, Tong},
  title   = {{HyperDet}: Cross-modal hypergraph fusion for enhanced object detection in {UAV} imagery},
  journal = {Journal of King Saud University Computer and Information Sciences},
  year    = {2026},
  volume  = {38},
  number  = {5},
  eid     = {183},
  doi     = {10.1007/s44443-026-00595-9}
}
```

