import argparse
import gc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

import config as cfg
from data import load_splits, preprocess_numpy
from models import load_saved_model


def load_rgb_image(image_path, size=cfg.IMG_SIZE):
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if size is not None:
            rgb = rgb.resize((size[1], size[0]), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def build_grad_model(model, layer_name):
    target_layer = model.get_layer(layer_name)
    return keras.models.Model(
        inputs=model.input,
        outputs=[target_layer.output, model.output],
    )


def make_gradcam_heatmap(
    img_preprocessed,
    model=None,
    layer_name=None,
    pred_index=None,
    grad_model=None,
):
    if grad_model is None:
        if model is None or layer_name is None:
            raise ValueError("Provide either grad_model or both model and layer_name.")
        grad_model = build_grad_model(model, layer_name)

    img_tensor = tf.convert_to_tensor(img_preprocessed, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_tensor, training=False)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]).numpy())
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_out)
    if grads is None:
        raise RuntimeError(
            f"Could not compute Grad-CAM gradients for layer '{layer_name}'."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_out[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0.0)

    # Guard against NaNs if all positive feature activations are zero
    max_val = float(tf.math.reduce_max(heatmap).numpy())
    if max_val > 0.0:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    probs = preds[0].numpy().astype(np.float64)
    return heatmap.numpy().astype(np.float32), int(pred_index), probs


def overlay_gradcam(rgb_uint8, heatmap, alpha=0.45, cmap_name="jet"):
    h, w = rgb_uint8.shape[:2]
    heat_u8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    cmap = matplotlib.colormaps[cmap_name]
    colored = (cmap(heat_u8)[..., :3] * 255.0).astype(np.uint8)

    heat_resized = np.asarray(
        Image.fromarray(colored).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * heat_resized
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def explain_image(model_key, image_path, alpha=0.45, out_path=None):
    cfg.ensure_dirs()
    ckpt_path = cfg.ckpt_path_for(model_key)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found for {model_key}: {ckpt_path}. Run training first."
        )

    spec = cfg.MODEL_DEFAULTS[model_key]
    model = load_saved_model(ckpt_path)
    grad_model = build_grad_model(model, spec["gradcam_layer"])

    rgb = load_rgb_image(image_path, size=cfg.IMG_SIZE)
    batch = preprocess_numpy(rgb[np.newaxis, ...], spec["preprocess"])
    heatmap, pred_idx, probs = make_gradcam_heatmap(batch, grad_model=grad_model)
    overlay = overlay_gradcam(rgb, heatmap, alpha=alpha)

    pred_label = cfg.DISPLAY_NAMES[pred_idx]
    conf = probs[pred_idx] * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    axes[0].imshow(rgb)
    axes[0].set_title("Original H&E Slide", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(
        f"{cfg.MODEL_LABELS[model_key]} Grad-CAM\nPred: {pred_label} ({conf:.2f}%)",
        fontsize=11,
    )
    axes[1].axis("off")

    dest = (
        Path(out_path)
        if out_path
        else (cfg.GRADCAM_DIR / f"single_{model_key}_{Path(image_path).stem}.png")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, dpi=300)
    plt.close(fig)

    del model, grad_model
    keras.backend.clear_session()
    gc.collect()
    return dest, pred_label, conf


def generate_gradcam_grid(
    model_key,
    bundle,
    samples_per_class=2,
    alpha=0.45,
    seed=cfg.SEED,
):
    ckpt_path = cfg.ckpt_path_for(model_key)
    if not ckpt_path.is_file():
        print(f"Skipping {model_key}: checkpoint not found at {ckpt_path}")
        return None

    spec = cfg.MODEL_DEFAULTS[model_key]
    model = load_saved_model(ckpt_path)
    grad_model = build_grad_model(model, spec["gradcam_layer"])

    test_df = bundle.test
    rows = []
    for cls_idx in range(cfg.NUM_CLASSES):
        subset = test_df[test_df["label"] == cls_idx]
        n_pick = min(samples_per_class, len(subset))
        sampled = subset.sample(n=n_pick, random_state=seed + cls_idx)
        for _, rec in sampled.iterrows():
            rows.append((rec["path"], int(rec["label"])))

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(9.5, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (img_path, true_idx) in enumerate(rows):
        rgb = load_rgb_image(img_path, size=cfg.IMG_SIZE)
        batch = preprocess_numpy(rgb[np.newaxis, ...], spec["preprocess"])
        heatmap, pred_idx, probs = make_gradcam_heatmap(batch, grad_model=grad_model)
        overlay = overlay_gradcam(rgb, heatmap, alpha=alpha)

        true_name = cfg.DISPLAY_NAMES[true_idx]
        pred_name = cfg.DISPLAY_NAMES[pred_idx]
        conf = probs[pred_idx] * 100.0
        status = "Correct" if pred_idx == true_idx else "Misclassified"

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(
            f"Original | True: {true_name}\n({Path(img_path).name})", fontsize=9
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(overlay)
        axes[row_idx, 1].set_title(
            f"Grad-CAM ({spec['gradcam_layer']}) | Pred: {pred_name} ({conf:.1f}%) [{status}]",
            fontsize=9,
        )
        axes[row_idx, 1].axis("off")

    fig.suptitle(
        f"{cfg.MODEL_LABELS[model_key]} — Test Set Grad-CAM Explanations",
        fontsize=13,
        fontweight="bold",
        y=1.002,
    )
    out_path = cfg.GRADCAM_DIR / f"gradcam_{model_key}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    del model, grad_model
    keras.backend.clear_session()
    gc.collect()
    return out_path


def run_gradcam(
    model_keys=None,
    image_path=None,
    data_dir=None,
    zip_path=None,
    samples_per_class=2,
    alpha=0.45,
    seed=cfg.SEED,
    device=None,
):
    cfg.ensure_dirs()
    cfg.configure_tf(device)
    targets = list(model_keys) if model_keys else list(cfg.MODEL_KEYS)

    if image_path:
        for key in targets:
            dest, pred_label, conf = explain_image(key, image_path, alpha=alpha)
            print(
                f"[{cfg.MODEL_LABELS[key]:20s}] Pred: {pred_label} ({conf:.2f}%) -> {dest}"
            )
        return

    bundle = load_splits(data_dir=data_dir, zip_path=zip_path, seed=seed)
    for key in targets:
        out_path = generate_gradcam_grid(
            model_key=key,
            bundle=bundle,
            samples_per_class=samples_per_class,
            alpha=alpha,
            seed=seed,
        )
        if out_path:
            print(f"Saved Grad-CAM grid -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM heatmaps for LC25000 colon slides or a custom image."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(cfg.MODEL_KEYS),
        default=None,
        help="Subset of models to explain (default: all trained models)",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional single image path; if omitted, builds a test-set grid per model",
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--zip", dest="zip_path", default=None)
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--device", default=None, choices=["cpu", "gpu"])
    args = parser.parse_args()

    run_gradcam(
        model_keys=args.models,
        image_path=args.image,
        data_dir=args.data_dir,
        zip_path=args.zip_path,
        samples_per_class=args.samples_per_class,
        alpha=args.alpha,
        seed=args.seed,
        device=args.device,
    )
