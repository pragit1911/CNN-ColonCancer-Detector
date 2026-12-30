import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

from dotenv import load_dotenv
import kagglehub
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.efficientnet import (
    preprocess_input as efficientnet_preprocess,
)
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenetv2_preprocess,
)
from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet50_preprocess,
)
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess

import config as cfg

IMAGE_EXTS = {".jpeg", ".jpg", ".png"}
META_PATH = cfg.SPLITS_DIR / "meta.json"

PREPROCESS_FNS = {
    "vgg16": vgg16_preprocess,
    "resnet50": resnet50_preprocess,
    "mobilenetv2": mobilenetv2_preprocess,
    "efficientnetb0": efficientnet_preprocess,
}


@dataclass
class SplitBundle:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def _split_paths():
    return {name: cfg.SPLITS_DIR / f"{name}.csv" for name in ("train", "val", "test")}


def _is_cached():
    paths = _split_paths()
    return META_PATH.is_file() and all(p.is_file() for p in paths.values())


def _extract_zip(zip_path, dest_dir=cfg.RAW_DIR):
    src = Path(zip_path)
    if not src.is_file():
        raise FileNotFoundError(f"Archive not found: {src}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {src} -> {dest_dir}...")
    with zipfile.ZipFile(src, "r") as zf:
        zf.extractall(dest_dir)
    return dest_dir


def _resolve_dataset_root(data_dir=None, zip_path=None):
    if data_dir:
        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {root}")
        return root

    if zip_path:
        return _extract_zip(zip_path, cfg.RAW_DIR)

    if cfg.RAW_DIR.is_dir() and any(cfg.RAW_DIR.rglob(cfg.CLASS_NAMES[0])):
        return cfg.RAW_DIR

    load_dotenv(cfg.ROOT / ".env")
    return Path(kagglehub.dataset_download(cfg.DATASET_SLUG))


def _has_all_classes(parent_dir):
    return all((parent_dir / cls_name).is_dir() for cls_name in cfg.CLASS_NAMES)


def _find_presplit_dirs(search_root):
    # Check root directly, then any nested folder containing train/ and val/
    candidates = [search_root] + sorted(p for p in search_root.rglob("*") if p.is_dir())
    for base in candidates:
        train_dir = base / "train"
        val_dir = base / "val"
        if (
            train_dir.is_dir()
            and val_dir.is_dir()
            and _has_all_classes(train_dir)
            and _has_all_classes(val_dir)
        ):
            return train_dir, val_dir
    return None


def _find_class_dir(search_root, class_name):
    direct = search_root / class_name
    if direct.is_dir():
        return direct
    matches = sorted(p for p in search_root.rglob(class_name) if p.is_dir())
    if not matches:
        raise FileNotFoundError(
            f"Could not locate class directory '{class_name}' under {search_root}"
        )
    return matches[0]


def _collect_from_parent(parent_dir):
    rows = []
    for label, class_name in enumerate(cfg.CLASS_NAMES):
        class_dir = parent_dir / class_name
        files = sorted(
            p.resolve()
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not files:
            raise RuntimeError(f"No images found inside {class_dir}")
        for fpath in files:
            rows.append({"path": str(fpath), "label": label, "class_name": class_name})
    return pd.DataFrame(rows)


def _collect_unsplit(search_root):
    rows = []
    for label, class_name in enumerate(cfg.CLASS_NAMES):
        class_dir = _find_class_dir(search_root, class_name)
        files = sorted(
            p.resolve()
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not files:
            raise RuntimeError(f"No images found inside {class_dir}")
        for fpath in files:
            rows.append({"path": str(fpath), "label": label, "class_name": class_name})
    return pd.DataFrame(rows)


def _split_stats_row(split_name, df):
    row = {"Split": split_name, "Total": len(df)}
    for idx, display_name in enumerate(cfg.DISPLAY_NAMES):
        row[display_name] = int((df["label"] == idx).sum())
    return row


def prepare_splits(data_dir=None, zip_path=None, refresh=False, seed=cfg.SEED):
    cfg.ensure_dirs()
    if _is_cached() and not refresh:
        with open(META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    dataset_root = _resolve_dataset_root(data_dir=data_dir, zip_path=zip_path)
    presplit = _find_presplit_dirs(dataset_root)

    if presplit is not None:
        train_dir, val_dir = presplit
        train_df = _collect_from_parent(train_dir)
        val_test_df = _collect_from_parent(val_dir)
        val_df, test_df = train_test_split(
            val_test_df,
            test_size=0.50,
            stratify=val_test_df["label"],
            random_state=seed,
        )
        full_df = pd.concat([train_df, val_test_df], ignore_index=True)
        split_mode = "pre_split_train_val"
    else:
        full_df = _collect_unsplit(dataset_root)
        train_df, val_test_df = train_test_split(
            full_df,
            test_size=cfg.TEST_VAL_RATIO,
            stratify=full_df["label"],
            random_state=seed,
        )
        val_df, test_df = train_test_split(
            val_test_df,
            test_size=0.50,
            stratify=val_test_df["label"],
            random_state=seed,
        )
        split_mode = "stratified_80_10_10"

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    tr_set = set(train_df["path"])
    va_set = set(val_df["path"])
    te_set = set(test_df["path"])
    if (tr_set & va_set) or (tr_set & te_set) or (va_set & te_set):
        raise RuntimeError("Cross-split file overlap detected.")

    paths = _split_paths()
    train_df.to_csv(paths["train"], index=False, encoding="utf-8")
    val_df.to_csv(paths["val"], index=False, encoding="utf-8")
    test_df.to_csv(paths["test"], index=False, encoding="utf-8")

    stats_df = pd.DataFrame(
        [
            _split_stats_row("Full Colon Subset", full_df),
            _split_stats_row("Train (80%)", train_df),
            _split_stats_row("Val (10%)", val_df),
            _split_stats_row("Test (10%)", test_df),
        ]
    )
    stats_df.to_csv(cfg.TABLE_DIR / "dataset_stats.csv", index=False)

    meta = {
        "dataset_root": str(dataset_root),
        "split_mode": split_mode,
        "seed": seed,
        "total_images": len(full_df),
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "classes": list(cfg.CLASS_NAMES),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_splits(data_dir=None, zip_path=None, refresh=False, seed=cfg.SEED):
    if refresh or not _is_cached():
        prepare_splits(data_dir=data_dir, zip_path=zip_path, refresh=refresh, seed=seed)

    paths = _split_paths()
    bundle = SplitBundle(
        train=pd.read_csv(paths["train"], encoding="utf-8"),
        val=pd.read_csv(paths["val"], encoding="utf-8"),
        test=pd.read_csv(paths["test"], encoding="utf-8"),
    )

    first_path = Path(bundle.train["path"].iloc[0])
    if not first_path.is_file():
        raise FileNotFoundError(
            f"Cached image path no longer exists ({first_path}). "
            "Re-run 'python run.py data --refresh' with your current dataset location."
        )
    return bundle


def apply_preprocess(images, mode):
    images = tf.cast(images, tf.float32)
    if mode == "rescale":
        return images / 255.0
    if mode in PREPROCESS_FNS:
        return PREPROCESS_FNS[mode](images)
    raise ValueError(f"Unsupported preprocessing mode: {mode!r}")


def preprocess_numpy(img_batch, mode):
    arr = np.asarray(img_batch, dtype=np.float32)
    if mode == "rescale":
        return arr / 255.0
    if mode in PREPROCESS_FNS:
        return PREPROCESS_FNS[mode](arr.copy())
    raise ValueError(f"Unsupported preprocessing mode: {mode!r}")


def _make_augmenter(seed=cfg.SEED):
    return models.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.10, seed=seed + 1),
            layers.RandomZoom(0.10, seed=seed + 2),
        ],
        name="train_augmentation",
    )


def _decode_rgb(file_path, label):
    raw = tf.io.read_file(file_path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, cfg.IMG_SIZE)
    return image, tf.cast(label, tf.int32)


def build_datasets(
    model_key,
    bundle,
    batch_size=cfg.BATCH_SIZE,
    seed=cfg.SEED,
    augment=False,
):
    mode = cfg.MODEL_DEFAULTS[model_key]["preprocess"]
    augmenter = _make_augmenter(seed=seed) if augment else None

    def train_transform(x, y):
        if augmenter is not None:
            # Apply geometric transforms in RGB [0, 255] before backbone normalization
            x = augmenter(x, training=True)
        return apply_preprocess(x, mode), y

    def eval_transform(x, y):
        return apply_preprocess(x, mode), y

    def _from_df(df):
        return tf.data.Dataset.from_tensor_slices(
            (df["path"].to_numpy(), df["label"].to_numpy(dtype=np.int32))
        )

    train_ds = (
        _from_df(bundle.train)
        .shuffle(
            buffer_size=min(cfg.SHUFFLE_BUFFER, len(bundle.train)),
            seed=seed,
            reshuffle_each_iteration=True,
        )
        .map(_decode_rgb, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .map(train_transform, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        _from_df(bundle.val)
        .map(_decode_rgb, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .map(eval_transform, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_ds = (
        _from_df(bundle.test)
        .map(_decode_rgb, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .map(eval_transform, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare LC25000 colon histopathology splits."
    )
    parser.add_argument("--data-dir", default=None, help="Path to extracted dataset folder")
    parser.add_argument("--zip", dest="zip_path", default=None, help="Path to archive.zip")
    parser.add_argument("--refresh", action="store_true", help="Rebuild cached split CSVs")
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    args = parser.parse_args()

    meta = prepare_splits(
        data_dir=args.data_dir,
        zip_path=args.zip_path,
        refresh=args.refresh,
        seed=args.seed,
    )
    print(f"Dataset root : {meta['dataset_root']}")
    print(f"Split mode   : {meta['split_mode']}")
    print(f"Total images : {meta['total_images']:,}\n")
    print(pd.read_csv(cfg.TABLE_DIR / "dataset_stats.csv").to_string(index=False))
