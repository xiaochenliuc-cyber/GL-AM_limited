# GL-AM: Interpreting Image Super-Resolution from Global and Local Views

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](requirements.txt)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FBDCAT63179.2024.00033-blue)](https://doi.org/10.1109/BDCAT63179.2024.00033)

Official implementation of **GL-AM** (glocal attribution map), an attribution
method that interprets image super-resolution (SR) neural networks from both a
global view (which features drive the reconstruction globally) and a local view
(which input pixels drive a particular patch in the output).

Paper: *"Interpreting Image Super-Resolution in Artificial Neural Networks
from Global and Local Views"* — IEEE/ACM BDCAT 2024.
[DOI: 10.1109/BDCAT63179.2024.00033](https://doi.org/10.1109/BDCAT63179.2024.00033)

## Repository layout

```
GL-AM_final_git/
├── glocal/
│   ├── Glocal.py                  # entry dispatcher: local_explaination / global_explaination
│   ├── Glocal_main.py             # CLI entrypoint
│   ├── CARN_local_submain.py      # CARN local-view attribution
│   ├── CARN_global_single.py      # CARN building blocks (subgradient)
│   ├── SAN_local_submain.py       # SAN local-view attribution
│   ├── SAN_global_submain.py      # SAN global-view attribution
│   ├── General_local_submain.py   # generic (RCAN/RRDBNet/RNAN) local-view
│   ├── General_global.py          # generic (RCAN/RRDBNet/RNAN) global-view
│   ├── utils_common.py            # shared gradient / aggregation utilities
│   ├── utils_local.py             # local-view clustering helpers
│   ├── new.py / new_center.py / new_utils_global.py   # analysis (kmeans, gmm, distance)
│   ├── glcm_mscn.py / mscn_coef.py / Downsacling_get_glcm.py   # texture feature extraction
│   ├── san_iteration.py / for_san_grad.py                      # SAN-specific grad hooks
│   ├── ModelZoo/                  # 5 SR network definitions (weights NOT in repo; see below)
│   │   ├── CARN/  NN/  utils.py  __init__.py
│   │   └── models/                # place pretrained .pth/.pt here (download links below)
│   ├── SaliencyModel/             # LAM baseline implementation (see NOTICE.md)
│   │   ├── BackProp.py  attributes.py  utils.py
│   └── test_images/               # 7 example LR images (1.png … 7.png)
├── results/                       # default output directory (gitignored)
├── requirements.txt
├── LICENSE
├── NOTICE.md                      # third-party attribution
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

Python 3.9+ recommended. **GPU strongly preferred** — RCAN.pt is 60 MB and
RRDBNet is 67 MB; the larger networks (RCAN, RRDBNet, SAN, RNAN) will be slow
on CPU. EDSR/CARN also run on CPU but the global-view run takes minutes.

## Download pretrained weights

The repository ships **only the network definitions** in `glocal/ModelZoo/`.
You need to download the pretrained weights yourself and drop them into
`glocal/ModelZoo/models/` (filenames below are exactly what the loader expects).

| Model    | Filename (place in `glocal/ModelZoo/models/`) | Source / download |
|----------|------------------------------------------------|-------------------|
| CARN     | `CARN_7400.pth`                                | [CARN-PyTorch release](https://github.com/nmhkahn/CARN-pytorch) |
| RCAN     | `RCAN.pt`                                      | [RCAN-PyTorch release](https://github.com/yulunzhang/RCAN/tree/master/RCAN_TestCode/RCAN_BIX4) |
| RRDBNet  | `RRDBNet_PSNR_SRx4_DF2K_official-150ff491.pth` | [BasicSR release](https://github.com/XPixelGroup/BasicSR/releases/download/v0.0.0/RRDBNet_PSNR_SRx4_DF2K_official-150ff491.pth) |
| RNAN     | `RNAN_SR_F64G10P48BIX4.pt`                     | [RNAN release](https://github.com/yulunzhang/RNAN) |
| SAN      | `SAN_BI4X.pt`                                  | [SAN release](https://github.com/daitao/SAN) |
| EDSR     | `EDSR-64-16_15000.pth` (extra, for reference)  | [EDSR-PyTorch release](https://github.com/sanghyun-son/EDSR-PyTorch) |

After download the directory should look like:

```
glocal/ModelZoo/models/
├── CARN_7400.pth
├── EDSR-64-16_15000.pth
├── RCAN.pt
├── RNAN_SR_F64G10P48BIX4.pt
├── RRDBNet_PSNR_SRx4_DF2K_official-150ff491.pth
└── SAN_BI4X.pt
```

## Quick start

From the `glocal/` directory:

```bash
cd glocal
```

### Global view

```bash
python Glocal_main.py \
    --model_name RCAN@Base \
    --image_path test_images/3.png \
    --IOR global \
    --save_path ../results
```

### Local view (single patch)

```bash
python Glocal_main.py \
    --model_name CARN@Base \
    --image_path test_images/3.png \
    --IOR local \
    --start_w 20 --start_h 20 --window_size 16 \
    --save_path ../results
```

### Supported models

| Model    | Weights file                                       |
|----------|----------------------------------------------------|
| RCAN     | `ModelZoo/models/RCAN.pt`                          |
| CARN     | `ModelZoo/models/CARN_7400.pth`                    |
| RRDBNet  | `ModelZoo/models/RRDBNet_PSNR_SRx4_DF2K_official-150ff491.pth` |
| RNAN     | `ModelZoo/models/RNAN_SR_F64G10P48BIX4.pt`         |
| SAN      | `ModelZoo/models/SAN_BI4X.pt`                      |
| EDSR     | `ModelZoo/models/EDSR-64-16_15000.pth` (extra, for reference) |

All models run at ×4 upsampling factor by default.

### Arguments

| Argument            | Default                          | Description                                       |
|---------------------|----------------------------------|---------------------------------------------------|
| `--image_path`      | `test_images/3.png`              | Input LR image path                               |
| `--model_name`      | `CARN@Base`                      | `MODEL@TRAINING` format (e.g. `RCAN@Base`)        |
| `--IOR`             | `global`                         | `global` or `local`                               |
| `--save_path`       | `../results`                     | Output directory                                  |
| `--start_w`         | `20`                             | Patch x-coord (local only)                        |
| `--start_h`         | `20`                             | Patch y-coord (local only)                        |
| `--window_size`     | `16`                             | Patch side length (local only)                    |
| `--upsampling_factor` | `4`                            | SR upscaling factor                               |

## Reproducing the paper

GL-AM is verified on five SR networks (CARN, RRDBNet, SAN, RNAN, RCAN) on
DIV2K validation + Urban100. The repository ships seven small test images
(`glocal/test_images/1.png … 7.png`) for quick smoke-testing; the full
evaluation set is not redistributed in this repo.

A simple smoke test that runs all 10 combinations (5 models × 2 views) lives
in `glocal/smoke_all_models.py` and exits with a markdown summary of
status + elapsed time + PSNR/SSIM/MSE/DI for each model.

## Citation

```bibtex
@inproceedings{liu2024glam,
  title     = {Interpreting Image Super-Resolution in Artificial Neural Networks
               from Global and Local Views},
  author    = {Liu, Xiaochen and Jacob, Alexander and Song, Wei and Liotta, Antonio},
  booktitle = {Proceedings of IEEE/ACM BDCAT},
  year      = {2024},
  doi       = {10.1109/BDCAT63179.2024.00033}
}
```

## License

This project is released under the [MIT License](LICENSE). It builds on and
includes modified portions of three third-party projects — see
[NOTICE.md](NOTICE.md) for full attributions and licenses:

- **MPNCOV** layer by Jiangtao Xie & Peihua Li (© 2018)
- **EDSR-PyTorch** by Sung-Jin Lim et al. (BSD-3-Clause)
- **LAM_Demo** by Jinjin Gu et al. (MIT) — used only as a saliency infrastructure
  baseline; the GL-AM algorithm itself is original work by the authors of this
  paper.

## Notes

- The default paths inside `ModelZoo/__init__.py` and `Glocal_main.py` are
  **relative**; no edits required when moving the repository.
- `test_images/` ships 7 sample LR patches for quick smoke-testing; the paper's
  full evaluation used DIV2K validation + Urban100.
- Intermediate clustering outputs (kmeans / gmm models) are written under
  `save_path/clustering_model/` if you run `analysis_kmeans*` / `analysis_gmm*`.
- All quantitative numbers in the paper were produced by running
  `Glocal_main.py` on the matching network+image pair — there is no separate
  evaluation harness.
