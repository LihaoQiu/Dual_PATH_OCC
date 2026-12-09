# DualPathOcc

**DualPathOcc: Resolution-Aware BEV Encoding for Camera-Only 3D Occupancy Perception**

Lihao Qiu, Jian Chen, Ruihao Wang, Ramu Gautam, Mei Yang, and Yingtao Jiang

Accepted in *Electronics*. [arXiv preprint](https://arxiv.org/abs/2609.06370) · [Supplementary Information](supplementary/DualPathOcc_Supplementary_Information.pdf)

DualPathOcc combines a Spatial Enhancer with an SE-augmented, dual-resolution BEV encoder for semantic occupancy prediction from six camera images. The single-frame model reported in the paper achieved **37.37% camera-visible mIoU** on the 6,019-frame Occ3D-nuScenes validation split. The metric averages 17 semantic classes.

![DualPathOcc model and dual-resolution BEV encoder](docs/dualpathocc-architecture.png)

## Setup

The commands below target Linux x86-64 with Python 3.8, a CUDA 11.1 toolkit, a compatible NVIDIA GPU, and a C++ compiler. Use a PyTorch and MMCV build compatible with your GPU and installed CUDA toolkit. The supplementary protocol records the software used for the repeated experiments.

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install 'pip==24.0' wheel ninja
python -m pip install 'torch==1.10.0+cu111' 'torchvision==0.11.0+cu111' \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install -r requirements.txt
python -m pip install 'mmcv-full==1.5.3' \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.10.0/index.html
FORCE_CUDA=1 python -m pip install --no-build-isolation \
  'git+https://github.com/open-mmlab/mmdetection3d.git@c9541b0db89498fdea5cafd05b7b17f7b625b858'
(cd projects && FORCE_CUDA=1 python setup.py build_ext --inplace)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Data and checkpoints

Download [nuScenes v1.0 trainval](https://www.nuscenes.org/nuscenes) and the [Occ3D-nuScenes annotations](https://github.com/Tsinghua-MARS-Lab/Occ3D) from their respective providers. Put the data or symlinks under `data/nuscenes` and run all commands from the repository root.

```text
data/nuscenes/
  samples/
  v1.0-trainval/
  gts/
    scene-XXXX/
      <sample_token>/
        labels.npz
```

Use `labels.npz` with `semantics`, `mask_camera`, and `mask_lidar`. Generate the single-frame indices used by the configuration.

```bash
python tools/create_data_bevdet.py --root-path data/nuscenes
```

The script writes `bevdetv2-nuscenes_infos_train_full.pkl` and `bevdetv2-nuscenes_infos_val_full.pkl`. The paper used 28,130 training frames and 6,019 validation frames.

| Checkpoint | Use |
| --- | --- |
| `ckpts/bevdet-r50-4d-depth-cbgs.pth` | Training initialization from [BEVDet](https://github.com/HuangJunJie2017/BEVDet). |
| `ckpts/37.37.pth` | Evaluation of the reported DualPathOcc model if you have the archived weights. |

The repository provides checkpoint identifiers and evaluation records. The SHA-256 of the historical `37.37.pth` is `438caefa24a4f1d8816c48e2beb783215a71a90512b674ef0e659af758344ec3`.

## Train and evaluate

The [single-frame configuration](projects/configs/dualpathocc/dualpathocc.py) is derived from the archived submission configuration. The default training entry point uses the settings in that file. The repeated ablation protocol and its four-GPU batch settings are documented separately in the supplementary information.

```bash
python tools/train.py projects/configs/dualpathocc/dualpathocc.py --seed 0
python tools/test.py projects/configs/dualpathocc/dualpathocc.py ckpts/37.37.pth --eval mIoU
```

## Verify the paper tables

With Python 3.10 or later, regenerate the training and distance-analysis statistics from the supplied camera-visible confusion matrices.

```bash
python supplementary/verify_results.py
```

See the [supplementary file guide](supplementary/README.md) for 21 configuration-by-seed results, logged training records, checkpoint hashes, software versions, and distance-evaluation provenance.

## Citation and acknowledgments

The public preprint citation is available on [arXiv](https://arxiv.org/abs/2609.06370).

```bibtex
@article{qiu2026dualpathocc,
  title   = {DualPathOcc: Dual-Resolution BEV Encoder for 3D Occupancy Prediction},
  author  = {Qiu, Lihao and Chen, Jian and Wang, Ruihao and Gautam, Ramu and Yang, Mei and Jiang, Yingtao},
  journal = {arXiv preprint arXiv:2609.06370},
  year    = {2026}
}
```

The implementation builds on [FlashOcc](https://github.com/Yzichen/FlashOCC), [BEVDet](https://github.com/HuangJunJie2017/BEVDet), and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d). See the [Apache 2.0 license](LICENSE) and the notices retained in source files.
