# PAMA (Neurocomputing 2027)

<div align="center">
  <img src="figures/overview.png" alt="Overview of Periodicity Anchored Masked Attention" width="100%">
</div>

This repository provides the official PyTorch implementation of PAMA: [Periodicity anchored masked attention for long-term time series forecasting](https://www.sciencedirect.com/science/article/abs/pii/S0925231226025907).

## Introduction

Full self-attention gives every query access to the complete history, but it does not explicitly distinguish recent observations, long-range dependencies, and recurring patterns. Purely local attention captures short-term continuity but can miss distant and periodic information.

PAMA addresses this limitation by constructing a causal visible set for each query and combining three temporal priors:

$$
\mathcal{W}(t) = \mathcal{W}_{\mathrm{local}}(t) \cup \mathcal{W}_{\mathrm{dilated}}(t) \cup \mathcal{W}_{\mathrm{periodic}}(t).
$$

- **Local dense window:** recent positions $\{t-i\mid 1\leq i\leq w\}$.
- **Dilated anchors:** exponentially spaced positions $\{t-2^k\mid 1\leq k\leq K\}$.
- **Periodic anchors:** positions aligned with a predefined period $\{t-mP\mid 1\leq m\leq M\}$.

The current position is always retained, while future positions are masked. PAMA can be inserted into existing Transformer-based forecasting models without changing their forecasting heads or training objectives.

## PAMA integrations

| Backbone      | Integration site                                       | Model name           |
| ------------- | ------------------------------------------------------ | -------------------- |
| PatchTST      | Patch-level temporal self-attention                    | `PatchTST_PAMA`      |
| DeformableTST | Stage-wise temporal attention                          | `DeformableTST_PAMA` |
| TimeBridge    | Temporal self-attention in integrated-attention layers | `TimeBridge_PAMA`    |

PAMA uses the token semantics of each backbone. For patch-based models, the period and window parameters are measured in patch-token units; for other backbones, they are measured at the corresponding temporal-attention resolution.

## Quickstart

The experiments were developed with Python 3.11 and PyTorch 2.5.1. A conda environment named `PAMA` can be used as follows:

```bash
git clone https://github.com/hywan9/PAMA.git
cd PAMA

conda create -n PAMA python=3.11 -y
conda activate PAMA
python3 -m pip install -r requirements.txt
```

## Data preparation

Download the preprocessed datasets and place them under the shared `dataset/` directory. A dataset bundle is available from [Google Drive](https://drive.google.com/file/d/1pmXvqWsfUeXWCMz5fqsP8WLKXR5jxY8z/view?usp=drive_link).

## Train and evaluate

All standard long-term forecasting launchers use an input length of 96 and evaluate prediction horizons 96, 192, 336, and 720. From the repository root, the following commands run the ECL experiments with PatchTST:

```bash
cd PatchTST
bash scripts/ECL.sh
```

To run the other backbones, replace `PatchTST` with `DeformableTST` or `TimeBridge`.

## PAMA configuration

The four PAMA parameters are exposed by all three model entry points:

```text
--local_window      Local dense history window size
--dilation_levels   Number of exponential dilation levels
--pama_period       Periodic interval at the attention-token resolution
--period_count      Number of periodic anchors
```

For example, a configuration with `local_window=4`, `dilation_levels=3`, `pama_period=6`, and `period_count=2` connects each query to itself, its recent four positions, offsets 2/4/8, and periodic offsets 6/12, after removing duplicate or out-of-range positions.

## Citation

If you find this repo useful in your research, please consider citing our paper as follows:

```bibtex
@article{WANG2027135192,
  title = {Periodicity anchored masked attention for long-term time series forecasting},
  journal = {Neurocomputing},
  volume = {707},
  pages = {135192},
  year = {2027},
  issn = {0925-2312},
  doi = {10.1016/j.neucom.2026.135192},
  url = {https://www.sciencedirect.com/science/article/pii/S0925231226025907},
  author = {Haoyu Wang and Guoying Wang and Peiyu Tian and Nannan Feng and Lufeng Mo and Xiaomei Yi and Peng Wu},
}
```

## Acknowledgement

This library is constructed based on the following repos:

- [PatchTST](https://github.com/yuqinie98/patchtst)
- [DeformableTST](https://github.com/luodhhh/DeformableTST)
- [TimeBridge](https://github.com/hank0626/timebridge)
