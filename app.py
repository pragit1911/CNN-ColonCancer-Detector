import argparse
from pathlib import Path
import time

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

import config as cfg
from data import preprocess_numpy
from gradcam import build_grad_model, make_gradcam_heatmap, overlay_gradcam
from models import load_saved_model

EMPTY_TABLE_COLS = [
    "Model",
    "Prediction",
    "Colon ACA (%)",
    "Normal Colon (%)",
    "Latency (ms)",
]


class ColonPredictor:
    def __init__(self, device=None):
        self.device_label = cfg.configure_tf(device)
        self.models = {}
        self.grad_models = {}
        self.available_keys = []

        for key in cfg.MODEL_KEYS:
            ckpt = cfg.ckpt_path_for(key)
            if not ckpt.is_file():
                continue
            model = load_saved_model(ckpt)
            layer_name = cfg.MODEL_DEFAULTS[key]["gradcam_layer"]
            self.models[key] = model
            self.grad_models[key] = build_grad_model(model, layer_name)
            self.available_keys.append(key)

        if not self.available_keys:
            raise FileNotFoundError(
                f"No trained checkpoints found in {cfg.CKPT_DIR}. "
                "Run 'python run.py train' first."
            )

        self.label_to_key = {
            cfg.MODEL_LABELS[k]: k for k in self.available_keys
        }
        self._warmup()

    def _warmup(self):
        dummy = tf.zeros((1, *cfg.INPUT_SHAPE), dtype=tf.float32)
        for key in self.available_keys:
            _ = self.models[key](dummy, training=False)

    def default_model_label(self):
        if "adv_custom_cnn" in self.available_keys:
            return cfg.MODEL_LABELS["adv_custom_cnn"]
        return cfg.MODEL_LABELS[self.available_keys[-1]]

    def predict_slide(
        self,
        pil_image,
        primary_label,
        alpha=0.45,
        conf_threshold=cfg.DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        if pil_image is None:
            empty_df = pd.DataFrame(columns=EMPTY_TABLE_COLS)
            return (
                "Upload an H&E colon histopathology image to run inference.",
                {name: 0.0 for name in cfg.FULL_CLASS_NAMES},
                None,
                empty_df,
                "",
            )

        orig_w, orig_h = pil_image.size
        rgb_resized = pil_image.convert("RGB").resize(
            (cfg.IMG_SIZE[1], cfg.IMG_SIZE[0]), Image.Resampling.BILINEAR
        )
        rgb_u8 = np.asarray(rgb_resized, dtype=np.uint8)
        raw_batch = rgb_u8[np.newaxis, ...]

        primary_key = self.label_to_key.get(primary_label, self.available_keys[0])
        rows = []
        primary_probs = None
        primary_batch = None

        for key in self.available_keys:
            spec = cfg.MODEL_DEFAULTS[key]
            batch = preprocess_numpy(raw_batch, spec["preprocess"])
            tensor_in = tf.convert_to_tensor(batch, dtype=tf.float32)

            t0 = time.perf_counter()
            probs = self.models[key](tensor_in, training=False).numpy()[0]
            ms = (time.perf_counter() - t0) * 1000.0

            pred_idx = int(np.argmax(probs))
            rows.append(
                {
                    "Model": cfg.MODEL_LABELS[key],
                    "Prediction": cfg.DISPLAY_NAMES[pred_idx],
                    "Colon ACA (%)": round(float(probs[0]) * 100.0, 2),
                    "Normal Colon (%)": round(float(probs[1]) * 100.0, 2),
                    "Latency (ms)": round(ms, 1),
                }
            )
            if key == primary_key:
                primary_probs = probs
                primary_batch = batch

        top_idx = int(np.argmax(primary_probs))
        top_conf = float(primary_probs[top_idx])
        thresh = float(conf_threshold)

        if thresh > 0.0 and top_conf < thresh:
            verdict = (
                f"Low Confidence / Possibly Invalid Image "
                f"({top_conf * 100.0:.2f}% < {thresh * 100.0:.0f}% threshold)"
            )
        else:
            verdict = (
                f"Result: {cfg.FULL_CLASS_NAMES[top_idx]} "
                f"({top_conf * 100.0:.2f}%)"
            )

        primary_scores = {
            cfg.FULL_CLASS_NAMES[i]: float(primary_probs[i])
            for i in range(cfg.NUM_CLASSES)
        }

        heatmap, _, _ = make_gradcam_heatmap(
            primary_batch, grad_model=self.grad_models[primary_key]
        )
        overlay = overlay_gradcam(rgb_u8, heatmap, alpha=float(alpha))

        grad_layer = cfg.MODEL_DEFAULTS[primary_key]["gradcam_layer"]
        status = (
            f"Input: {orig_w}x{orig_h} -> {cfg.IMG_SIZE[0]}x{cfg.IMG_SIZE[1]} | "
            f"Primary: {cfg.MODEL_LABELS[primary_key]} (Grad-CAM: {grad_layer}) | "
            f"Threshold: {thresh:.2f} | Device: {self.device_label}"
        )
        return verdict, primary_scores, Image.fromarray(overlay), pd.DataFrame(rows), status


def _load_test_examples(default_label):
    test_csv = cfg.SPLITS_DIR / "test.csv"
    if not test_csv.is_file():
        return []

    df = pd.read_csv(test_csv, encoding="utf-8")
    examples = []
    for cls_idx in range(cfg.NUM_CLASSES):
        subset = df[df["label"] == cls_idx]
        if subset.empty:
            continue
        sample_path = Path(subset["path"].iloc[0])
        if sample_path.is_file():
            examples.append(
                [str(sample_path), default_label, 0.45, cfg.DEFAULT_CONFIDENCE_THRESHOLD]
            )
    return examples


def build_ui(predictor):
    choices = [cfg.MODEL_LABELS[k] for k in predictor.available_keys]
    default_label = predictor.default_model_label()
    examples = _load_test_examples(default_label)

    def handle_predict(img, model_label, alpha, conf_threshold):
        try:
            return predictor.predict_slide(img, model_label, alpha, conf_threshold)
        except Exception as exc:
            empty_df = pd.DataFrame(columns=EMPTY_TABLE_COLS)
            return (
                f"Error: {exc}",
                {name: 0.0 for name in cfg.FULL_CLASS_NAMES},
                None,
                empty_df,
                "",
            )

    def handle_clear():
        return (
            None,
            "",
            {name: 0.0 for name in cfg.FULL_CLASS_NAMES},
            None,
            pd.DataFrame(columns=EMPTY_TABLE_COLS),
            "",
        )

    subtitle = (
        f"Loaded models: {', '.join(choices)} | "
        f"Input: {cfg.IMG_SIZE[0]}x{cfg.IMG_SIZE[1]} RGB | "
        f"Device: `{predictor.device_label}`"
    )

    with gr.Blocks(title="CNN-ColonCancer-Detector") as demo:
        gr.Markdown(
            f"## Colon Histopathology Classifier & Grad-CAM Inspector (LC25000)\n{subtitle}"
        )

        with gr.Row():
            with gr.Column(scale=2):
                img_in = gr.Image(type="pil", label="Upload Colon H&E Slide Image")
                model_dd = gr.Dropdown(
                    choices=choices,
                    value=default_label,
                    label="Primary Model (for Verdict & Grad-CAM)",
                )
                alpha_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.85,
                    value=0.45,
                    step=0.05,
                    label="Grad-CAM Overlay Alpha",
                )
                thresh_slider = gr.Slider(
                    minimum=0.00,
                    maximum=0.95,
                    value=cfg.DEFAULT_CONFIDENCE_THRESHOLD,
                    step=0.05,
                    label="Confidence Guardrail Threshold (0.00 = disabled)",
                )
                with gr.Row():
                    run_btn = gr.Button("Analyze Slide", variant="primary")
                    clear_btn = gr.Button("Clear")

            with gr.Column(scale=3):
                verdict_out = gr.Textbox(label="Diagnosis Verdict", interactive=False)
                with gr.Row():
                    label_out = gr.Label(
                        num_top_classes=cfg.NUM_CLASSES,
                        label="Primary Model Confidence",
                    )
                    cam_out = gr.Image(type="pil", label="Grad-CAM Attention Overlay")
                status_out = gr.Textbox(label="Run Info", interactive=False)
                table_out = gr.Dataframe(
                    label="All-Model Comparison", interactive=False
                )

        run_btn.click(
            fn=handle_predict,
            inputs=[img_in, model_dd, alpha_slider, thresh_slider],
            outputs=[verdict_out, label_out, cam_out, table_out, status_out],
        )
        clear_btn.click(
            fn=handle_clear,
            inputs=None,
            outputs=[img_in, verdict_out, label_out, cam_out, table_out, status_out],
        )

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[img_in, model_dd, alpha_slider, thresh_slider],
                label="Held-Out Test Samples (Colon ACA | Normal Colon)",
            )

    return demo


def main():
    parser = argparse.ArgumentParser(
        description="Launch the Gradio web UI for colon histopathology inference and Grad-CAM."
    )
    parser.add_argument("--device", default=None, choices=["cpu", "gpu"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    predictor = ColonPredictor(device=args.device)
    demo = build_ui(predictor)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
