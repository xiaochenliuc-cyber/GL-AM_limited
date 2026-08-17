# Third-Party Software Notices

This repository contains code derived from or interfacing with the following
third-party projects. All third-party code is used under its original license
and attribution is preserved in the corresponding source files.

## MPNCOV Layer  (`glocal/ModelZoo/NN/MPNCOV/python/MPNCOV.py`)

- Authors: Jiangtao Xie, Peihua Li
- Copyright (C) 2018 Peihua Li and Jiangtao Xie
- Paper: "Towards Faster Training of Global Covariance Pooling Networks in
  Deep Learning" (Jiangtao Xie, Peihua Li, et al.)
- Use: MPNCOV layer for second-order pooling, used inside the SAN model
- License: All rights reserved (non-commercial research use; see file header)

## EDSR-PyTorch  (`glocal/ModelZoo/NN/`)

- Authors: Sung-Jin Lim et al. (AI Hub / EDSR-PyTorch)
- Source: https://github.com/sanghyun-son/EDSR-PyTorch
- Use: Network definitions for RCAN, RRDBNet, EDSR, RDLN, and base
  `Model`/`__init__` plumbing
- License: BSD-3-Clause (see upstream repo)

## LAM_Demo  (`glocal/SaliencyModel/`)

- Authors: Jinjin Gu et al.
- Source: https://github.com/gujjwal/LAM_Demo
- Paper: "Interpreting Super-Resolution Networks with Local Attribution Maps"
  (Gu et al., CVPR 2022)
- Use: Saliency/attribution utilities (`BackProp.py`, `attributes.py`,
  `utils.py`) — GL-AM is a *new* attribution method that builds on the
  LAM_Demo infrastructure but the algorithm itself is original work by
  Xiaochen Liu et al.
- License: MIT (see upstream repo)

## CARN / RCAN / RRDBNet / RNAN / SAN pretrained weights

- `CARN_7400.pth`              — CARN by Ahn et al. (NIR'18)
- `RCAN.pt`                    — RCAN by Zhang et al. (ECCV'18)
- `RRDBNet_PSNR_SRx4_DF2K_official-150ff491.pth` — RRDBNet by Wang et al. (CVPRW'19)
- `RNAN_SR_F64G10P48BIX4.pt`   — RNAN by Zhang et al. (CVPR'19)
- `SAN_BI4X.pt`                — SAN by Dai et al. (CVPR'19)
- `EDSR-64-16_15000.pth`       — EDSR by Lim et al. (CVPRW'17)

These weights are NOT shipped in this repository. See `README.md` for
download links and original usage licenses (all released for academic
research use by their respective authors).
