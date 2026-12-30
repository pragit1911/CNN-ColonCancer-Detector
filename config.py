import json
import os
from pathlib import Path
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "lc25000"
SPLITS_DIR = DATA_DIR / "splits"

OUT_DIR = ROOT / "outputs"
CKPT_DIR = OUT_DIR / "checkpoints"
PLOT_DIR = OUT_DIR / "plots"
TABLE_DIR = OUT_DIR / "tables"
GRADCAM_DIR = OUT_DIR / "gradcam"
PREDS_DIR = OUT_DIR / "predictions"

RESULTS_JSON = OUT_DIR / "results.json"
ENV_INFO_PATH = OUT_DIR / "env_info.json"

DATASET_SLUG = "andrewmvd/lung-and-colon-cancer-histopathological-images"
CLASS_NAMES = ("colon_aca", "colon_n")
DISPLAY_NAMES = ("Colon ACA", "Normal Colon")
FULL_CLASS_NAMES = (
    "Colon Adenocarcinoma (Malignant)",
    "Normal Colon Tissue (Benign)",
)
NUM_CLASSES = len(CLASS_NAMES)
POSITIVE_CLASS_IDX = 0  # colon_aca (malignant) treated as clinical positive class

IMG_SIZE = (224, 224)
INPUT_SHAPE = (*IMG_SIZE, 3)

SEED = 42
TEST_VAL_RATIO = 0.20  # 80% train, 10% val, 10% test
BATCH_SIZE = 32
SHUFFLE_BUFFER = 4096

LR_FACTOR = 0.5
LR_PATIENCE = 2
MIN_LR = 1e-6
L2_REG = 1e-3
FINE_TUNE_LR = 1e-5
FINE_TUNE_EPOCHS = 5
DEFAULT_CONFIDENCE_THRESHOLD = 0.80

MODEL_KEYS = (
    "vgg16",
    "resnet50",
    "mobilenetv2",
    "efficientnetb0",
    "custom_cnn",
    "adv_custom_cnn",
)
TRANSFER_KEYS = ("vgg16", "resnet50", "mobilenetv2", "efficientnetb0")

MODEL_LABELS = {
    "vgg16": "VGG16",
    "resnet50": "ResNet50",
    "mobilenetv2": "MobileNetV2",
    "efficientnetb0": "EfficientNetB0",
    "custom_cnn": "Custom CNN",
    "adv_custom_cnn": "Advanced Custom CNN",
}

MODEL_DEFAULTS = {
    "vgg16": {
        "epochs": 10,
        "lr": 1e-3,
        "patience": 3,
        "reduce_lr": False,
        "preprocess": "vgg16",
        "gradcam_layer": "block5_conv3",
    },
    "resnet50": {
        "epochs": 10,
        "lr": 1e-3,
        "patience": 3,
        "reduce_lr": False,
        "preprocess": "resnet50",
        "gradcam_layer": "conv5_block3_out",
    },
    "mobilenetv2": {
        "epochs": 10,
        "lr": 1e-3,
        "patience": 3,
        "reduce_lr": False,
        "preprocess": "mobilenetv2",
        "gradcam_layer": "out_relu",
    },
    "efficientnetb0": {
        "epochs": 10,
        "lr": 1e-3,
        "patience": 3,
        "reduce_lr": False,
        "preprocess": "efficientnetb0",
        "gradcam_layer": "top_activation",
    },
    "custom_cnn": {
        "epochs": 15,
        "lr": 1e-3,
        "patience": 5,
        "reduce_lr": False,
        "preprocess": "rescale",
        "gradcam_layer": "conv3",
    },
    "adv_custom_cnn": {
        "epochs": 20,
        "lr": 1e-3,
        "patience": 6,
        "reduce_lr": True,
        "preprocess": "rescale",
        "gradcam_layer": "conv4",
    },
}


def ckpt_path_for(model_key):
    return CKPT_DIR / f"best_colon_{model_key}.keras"


def pred_path_for(model_key):
    return PREDS_DIR / f"{model_key}_test_preds.npz"


def history_path_for(model_key):
    return TABLE_DIR / f"{model_key}_history.csv"


def ensure_dirs():
    for path in (
        DATA_DIR,
        RAW_DIR,
        SPLITS_DIR,
        OUT_DIR,
        CKPT_DIR,
        PLOT_DIR,
        TABLE_DIR,
        GRADCAM_DIR,
        PREDS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_tf(device=None):
    if device == "cpu":
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            pass
        return "CPU"

    gpus = tf.config.list_physical_devices("GPU")
    if device == "gpu" and not gpus:
        raise RuntimeError("GPU requested, but TensorFlow detected no available GPU.")

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    return gpus[0].name if gpus else "CPU"


def export_hyperparams():
    return {
        "seed": SEED,
        "img_size": list(IMG_SIZE),
        "batch_size": BATCH_SIZE,
        "test_val_ratio": TEST_VAL_RATIO,
        "classes": list(CLASS_NAMES),
        "l2_reg": L2_REG,
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "models": MODEL_DEFAULTS,
    }


def save_env_info(device_label=None):
    ensure_dirs()
    gpus = tf.config.list_physical_devices("GPU")
    info = {
        "tensorflow_version": tf.__version__,
        "gpu_count": len(gpus),
        "device": device_label or (gpus[0].name if gpus else "CPU"),
        "config": export_hyperparams(),
    }
    with open(ENV_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info
