# CNN-ColonCancer-Detector

Modular TensorFlow/Keras benchmark for binary colon histopathology classification on the **LC25000** dataset (`colon_aca` vs. `colon_n`), comparing four pretrained ImageNet transfer-learning backbones against two lightweight from-scratch CNN architectures with unified Grad-CAM explainability and a local Gradio diagnostic UI.

## Models Benchmarked

All six models are trained and evaluated on identical deterministic 80/10/10 stratified splits (`224x224` RGB) using `SparseCategoricalCrossentropy`:

| Model Key | Architecture | Preprocessing | Grad-CAM Layer | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `vgg16` | ImageNet VGG16 | `vgg16.preprocess_input` | `block5_conv3` | Frozen base + `GAP -> Dropout(0.5) -> Softmax`; optional Stage-2 fine-tuning |
| `resnet50` | ImageNet ResNet50 | `resnet50.preprocess_input` | `conv5_block3_out` | Frozen base + transfer head; optional Stage-2 fine-tuning |
| `mobilenetv2` | ImageNet MobileNetV2 | `mobilenet_v2.preprocess_input` | `out_relu` | Frozen base + transfer head; optional Stage-2 fine-tuning |
| `efficientnetb0` | ImageNet EfficientNetB0 | `efficientnet.preprocess_input` | `top_activation` | Frozen base + transfer head; optional Stage-2 fine-tuning |
| `custom_cnn` | 3-block Conv-ReLU-Pool (`32->64->128`) + `Dense(64)` | `[0, 1]` rescale | `conv3` | Lightweight scratch baseline (15 epochs) |
| `adv_custom_cnn` | 4-block Conv-BN-ReLU-Pool (`32->64->128->256`) + `Dense(128, L2)` | `[0, 1]` rescale | `conv4` | Scratch architecture with `BatchNorm`, L2 regularization, and `ReduceLROnPlateau` (20 epochs) |

## Repository Structure

- `config.py` — directory layout, binary colon class mappings (`colon_aca` treated as clinical positive class), per-model defaults, deterministic seeding, and GPU memory-growth setup
- `data.py` — dataset discovery (pre-split `train/`+`val/`, raw LC25000 folder, `.zip`, or `kagglehub`), sorted path indexing, cached 80/10/10 splits, and `tf.data` input pipelines
- `models.py` — Keras 3 Functional API builders for all 6 architectures and top-block unfreezing helper (keeping `BatchNormalization` frozen during fine-tuning)
- `train.py` — unified training engine, optional RGB augmentation and Stage-2 fine-tuning, Sensitivity/Specificity/ROC-AUC/PR-AUC/MCC tracking, warmed-up `@tf.function` latency benchmarking, and incremental `results.json` persistence
- `gradcam.py` — NaN-safe Grad-CAM heatmaps and Pillow alpha compositing across all 6 models (test-set grids or single-slide explanation)
- `evaluate.py` — CSV/LaTeX benchmark summary, per-class metrics, combined ROC and Precision-Recall curves, pairwise exact McNemar tests (including `Advanced Custom CNN` vs. `Custom CNN`), 300-DPI comparison figures, and misclassification logs
- `app.py` — local Gradio web app for side-by-side multi-model inference, live Grad-CAM overlays, and an adjustable confidence guardrail slider
- `run.py` — single CLI entry point chaining all pipeline stages

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows (PowerShell / CMD)
.venv\Scripts\activate

# Linux / macOS / WSL2
source .venv/bin/activate
