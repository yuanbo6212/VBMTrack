# VBM-Track: Reliable Compositional Evidence Memory for Long-term UAV-view RGB-T Tracking

Official PyTorch implementation of **VBM-Track**, a long-term UAV-view RGB-T tracker designed to control error accumulation in the observation-memory-retrieval loop.

## Highlights

- We formulate long-term UAV-view RGB-T tracking as **closed-loop evidence control**.
- We identify three key failure sources:
  - **Observation contamination**: degraded RGB-T cues corrupt cross-modal interaction.
  - **Memory contamination**: inaccurate predictions are written into long-term memory.
  - **Retrieval contamination**: target-like distractors are retrieved as positive evidence.
- We propose **VBM-Track**, which addresses these issues with:
  - **Reliability-aware RGB-T encoding**
  - **Validity-gated compositional memory**
  - **Asymmetric positive-negative retrieval**

## Framework

VBM-Track controls evidence flow at three stages:

1. **Before interaction**: estimate modality-level and token-level reliability before RGB-T fusion.
2. **Before memory writing**: only confident, reliable, and novel predictions are written into long-term memory.
3. **Before retrieval refinement**: target evidence enhances response maps, while distractor evidence only suppresses false peaks.

## Main Results

VBM-Track achieves strong performance on both UAV-view and standard RGB-T benchmarks.

### UAV-view RGB-T benchmarks

| Dataset | Metric | Result |
|---|---:|---:|
| VTUAV-ST | MSR / MPR | **73.6 / 87.1** |
| VTUAV-LT | MSR / MPR | **60.2 / 68.4** |

### Standard RGB-T benchmarks

| Dataset | Metric | Result |
|---|---:|---:|
| RGBT210 | MSR / MPR | **64.4 / 88.7** |
| RGBT234 | MSR / MPR | **66.9 / 87.3** |
| LasHeR | SR / PR / NPR | **61.7 / 87.1 / 69.2** |

## Repository Structure

```text
CSTrackv3
├── experiments/              # training configs
├── lib/                      # model, train, and test code
├── RGBT_workspace/           # RGB-T benchmark testing scripts
├── tools/                    # analysis and visualization tools
├── tracking/                 # environment / launch helpers
├── eval_rgbt234.py           # RGBT234 evaluation helper
├── eval_vtuav.py             # VTUAV evaluation helper
├── paper_from_latest_paste.tex
└── README.md
```

## Installation

```bash
conda create -n cstrack python=3.8
conda activate cstrack
bash install.sh
```

## Pretrained Backbone

The backbone is initialized with **Fast-iTPN** pretrained weights.

Please download:

- `fast_itpn_base_clipl_e1600.pt`

and place it under:

```text
./resource/pretrained_models/
```

## Data Preparation

Please prepare your datasets under a unified data directory and configure paths in:

- `lib/train/admin/local.py`
- `lib/test/evaluation/local.py`

This project mainly supports:

- **RGB-T benchmarks**: LasHeR, RGBT234, VTUAV
- **RGB / RGB-X auxiliary training datasets**: TrackingNet, GOT-10K, LaSOT, COCO, TNL2K, and related datasets used by the configs

For VTUAV, we recommend organizing the dataset into separate short-term and long-term train/test roots, for example:

```text
VTUAV/
├── processed/
│   ├── train_ST/
│   ├── train_LT/
│   ├── test_ST/
│   └── test_LT/
```

Each sequence should contain aligned RGB / IR frames and annotation files, e.g.:

```text
test_LT_001_bus_025/
├── rgb/
├── ir/
├── rgb.txt
└── ir.txt
```

## Training

### Stage 1: reliability-aware encoder pretraining

```bash
python -m torch.distributed.launch --nproc_per_node 4 lib/train/run_training.py \
  --script cstrack_vbm \
  --config cstrack_vbm_sota_stage1 \
  --save_dir .
```

### Stage 2: full VBM-Track training

Before training, set `MODEL.PRETRAINED_PATH` in:

```text
experiments/cstrack_vbm/cstrack_vbm_sota_full.yaml
```

to the checkpoint produced by stage 1.

Then run:

```bash
python -m torch.distributed.launch --nproc_per_node 4 lib/train/run_training.py \
  --script cstrack_vbm \
  --config cstrack_vbm_sota_full \
  --save_dir .
```

## VTUAV Fine-tuning

### VTUAV-LT

```bash
python -m torch.distributed.launch --nproc_per_node 1 lib/train/run_training.py \
  --script cstrack_vbm \
  --config cstrack_vbm_vtuav_lt_sota_fullfix \
  --save_dir .
```

### VTUAV-ST

```bash
python -m torch.distributed.launch --nproc_per_node 1 lib/train/run_training.py \
  --script cstrack_vbm \
  --config cstrack_vbm_vtuav_st_from_lt_fullfix \
  --save_dir .
```

## Testing

### LasHeR

```bash
python RGBT_workspace/test_rgbt_mgpus.py \
  --script_name cstrack_vbm \
  --yaml_name cstrack_vbm_sota_full \
  --dataset_name LasHeR \
  --ckpt_name /path/to/checkpoint.pth.tar \
  --threads 8 \
  --num_gpus 1
```

### RGBT234

```bash
python RGBT_workspace/test_rgbt_mgpus.py \
  --script_name cstrack_vbm \
  --yaml_name cstrack_vbm_sota_full \
  --dataset_name RGBT234 \
  --ckpt_name /path/to/checkpoint.pth.tar \
  --threads 8 \
  --num_gpus 1
```

### VTUAV-LT

```bash
python RGBT_workspace/test_rgbt_mgpus.py \
  --script_name cstrack_vbm \
  --yaml_name cstrack_vbm_vtuav_lt_sota_fullfix \
  --dataset_name VTUAV_LT \
  --ckpt_name /path/to/checkpoint.pth.tar \
  --threads 8 \
  --num_gpus 1
```

### VTUAV-ST

```bash
python RGBT_workspace/test_rgbt_mgpus.py \
  --script_name cstrack_vbm \
  --yaml_name cstrack_vbm_vtuav_st_from_lt_fullfix \
  --dataset_name VTUAV_ST \
  --ckpt_name /path/to/checkpoint.pth.tar \
  --threads 8 \
  --num_gpus 1
```

## Evaluation

### Evaluate RGBT234

```bash
python eval_rgbt234.py \
  --results_dir /path/to/results \
  --dataset_dir /path/to/RGBT234 \
  --gt_file visible.txt
```

### Evaluate VTUAV

```bash
python eval_vtuav.py \
  --results_dir /path/to/results \
  --dataset_dir /path/to/VTUAV/test_LT \
  --gt_file rgb.txt \
  --save_csv /path/to/output.csv
```

## Efficiency

Current standard-model profiling:

- **Params**: 103.24M
- **FLOPs**: 100.04G
- **Latency**: 56.64 ms
- **FPS**: 17.65
- **Peak CUDA memory**: 429.9 MB

VBM-Track is designed for **robust long-term UAV-view tracking**, so the main trade-off is moderate efficiency cost for significantly better long-horizon stability.

## Visualization and Analysis

This repository also includes tools for:

- reliability-map visualization
- retrieval visualization
- failure-case analysis
- VTUAV time-window stability analysis
- benchmark-specific evaluation scripts

See:

- `tools/`
- `eval_rgbt234.py`
- `eval_vtuav.py`



You can replace this entry with the final paper information after publication.

## Acknowledgement

This project builds on several excellent open-source tracking repositories and pretrained backbones. We thank the authors of CSTrack, AQATrack, Fast-iTPN, and related RGB-T tracking works for making their code and models available.

