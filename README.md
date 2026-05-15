# TADLib: Temporal Action Detection Library

A PyTorch-based library for temporal action detection (TAD) in videos — localizing and classifying action segments along the temporal dimension. Built with support for Transformer, Mamba SSM, and hybrid architectures.

## Supported Models

| Model | Description |
|---|---|
| **ActionFormer** | Transformer-based single-stage action detector |
| **ActionMamba** | Mamba SSM-based single-stage action detector |
| **CSCAN Transformer** | Transformer-based detector for cost-sensitive temporal action detection |
| **CSCAN Mamba2** | Mamba2 SSM-based detector for cost-sensitive TAD |
| **Risk Estimator** | CSCAN variant with an additional risk prediction head |

## Supported Datasets

- **THUMOS14** (I3D features)
- **CSG / PowerGrid** (custom dataset, MAE + YOLO features)

## Installation

### 1. Create Conda Environment

```bash
conda create -n tadlib python=3.9.21 -y
conda activate tadlib
```

### 2. Install PyTorch

```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install Python Dependencies

```bash
pip install numpy==1.26.0 pandas openpyxl matplotlib seaborn scikit-learn scipy imageio pyyaml joblib opencv-python ultralytics einops moviepy
pip install ninja
pip install uvicorn fastapi
```

### 4. Compile Sub-packages

```bash
cd packages

cd causal-conv1d
python setup.py install
cd ..

cd mamba
python setup.py install
cd ..

cd nms_1d_cpu
python setup.py install
cd ..

cd timm
pip install -e .
cd ..
```

For a full dependency list, see `requirements.txt`.

## Data Preparation

### THUMOS14

Place pre-extracted I3D features as `.npy` files under a directory, then point `--feat_dir` in the dataset config to that path.

### CSG / PowerGrid (MAE + YOLO Features)

Extract features from raw videos using the feature extraction pipeline:

```bash
python feature/extract_mae_feature.py \
    --video_input <video_list_file> \
    --mae_type vit_base_patch16_224 \
    --mae_ckpt <mae_weights_path> \
    --yolo_model <yolo_model_path> \
    --feat_dir <output_directory>
```

## Training

Use `torchrun` for both single-GPU and multi-GPU (DDP) training:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --master_addr=127.0.0.1 \
    --master_port=45671 \
    tadlib/train.py \
    --config configs/temp/<model>/<config>.yaml
```

### Available Training Configs

**ActionFormer:**
- `configs/temp/actionformer/actionformer_thumos_i3d.yaml` — THUMOS14 dataset
- `configs/temp/actionformer/actionformer_csg_mae_4x.yaml` — CSG dataset (4× downsampling)

**ActionMamba:**
- `configs/temp/actionmamba/actionmamba_thumos_i3d.yaml` — THUMOS14 dataset
- `configs/temp/actionmamba/actionmamba_csg_mae_4x.yaml` — CSG dataset

**CSCAN Transformer:**
- `configs/temp/cscan/cscan_transformer_4.yaml`
- `configs/temp/cscan/cscan_transformer_2011.yaml`
- `configs/temp/cscan/cscan_transformer_4019.yaml`
- `configs/temp/cscan/cscan_transformer_4720.yaml`

**CSCAN Mamba2:**
- `configs/temp/cscan/cscan_mamba2_4.yaml`
- `configs/temp/cscan/cscan_mamba2_2011.yaml`
- `configs/temp/cscan/cscan_mamba2_4019.yaml`
- `configs/temp/cscan/cscan_mamba2_4019_merge.yaml`

**Risk Estimator:**
- `configs/temp/risk_estimator/risk_estimator_100.yaml`
- `configs/temp/risk_estimator/risk_estimator_4019.yaml`

### Training Features

- **Early stopping**: Automatically stops when mAP declines for 3 consecutive epochs.
- **Model EMA**: Exponential moving average for more stable inference.
- **WeChat notifications**: Optional training completion alerts via Server酱 (configure in `configs/serverchan/`).

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    tadlib/test.py \
    --config configs/temp/<model>/<config>.yaml \
    --ckpt <path_to_checkpoint.pth>
```

Evaluation metrics: mean Average Precision (mAP) at multiple tIoU thresholds (0.3–0.7).

## Streaming Inference

Run real-time temporal action detection on video streams:

```bash
CUDA_VISIBLE_DEVICES=0 python tadlib/stream_infer.py \
    --stream_list <video_path_or_list> \
    --config configs/stream_infer/cfg.yaml
```

The streaming pipeline: YOLO object detection → MAE visual encoding → temporal action detection → results.

## Project Structure

```
TADLib/
├── tadlib/                    # Core library
│   ├── train.py               # Training entry point
│   ├── test.py                # Evaluation entry point
│   ├── stream_infer.py        # Streaming inference
│   ├── core/                  # Training engine, config, experiment manager
│   ├── datasets/              # Dataset loaders (THUMOS14, CSG/PowerGrid)
│   ├── models/                # Backbones, necks, heads, losses, detectors
│   ├── evaluations/           # mAP, recall metrics
│   └── utils/                 # Logging, EMA, visualization, post-processing
├── configs/
│   ├── base/                  # Base model & dataset configs
│   ├── temp/                  # Experiment-specific overrides
│   └── stream_infer/          # Streaming inference configs
├── feature/                   # MAE feature extraction from raw videos
├── run/                       # Convenience launch scripts
├── tools/                     # ACL inference, model format conversion
├── packages/                  # Third-party sub-packages (mamba, causal-conv1d, nms_1d_cpu, timm)
└── requirements.txt           # Full dependency list
```

## Configuration

The config system uses a two-level YAML hierarchy:

1. **Base configs** (`configs/base/`): Define the full model architecture (backbone, neck, head, loss) and dataset pipeline.
2. **Temp configs** (`configs/temp/`): Extend base configs with experiment-specific overrides (work directory, hyperparameters, data paths).

Configs are loaded and merged recursively via `tadlib/core/config.py`.
