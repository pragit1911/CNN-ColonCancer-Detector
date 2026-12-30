import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
import tensorflow as tf
from tensorflow import keras

import config as cfg
from data import build_datasets, load_splits
from models import build_model, count_parameters, load_saved_model, unfreeze_top_block


def compute_metrics(y_true, y_pred, y_prob, loss_val):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    pos_idx = cfg.POSITIVE_CLASS_IDX
    y_true_pos = (y_true == pos_idx).astype(int)
    y_pred_pos = (y_pred == pos_idx).astype(int)
    y_prob_pos = y_prob[:, pos_idx]

    tp = int(np.sum((y_true_pos == 1) & (y_pred_pos == 1)))
    fn = int(np.sum((y_true_pos == 1) & (y_pred_pos == 0)))
    tn = int(np.sum((y_true_pos == 0) & (y_pred_pos == 0)))
    fp = int(np.sum((y_true_pos == 0) & (y_pred_pos == 1)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    _, _, f1_cls, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(cfg.NUM_CLASSES)),
        average=None,
        zero_division=0,
    )
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    if len(np.unique(y_true_pos)) == 2:
        roc_auc = float(roc_auc_score(y_true_pos, y_prob_pos))
        pr_auc = float(average_precision_score(y_true_pos, y_prob_pos))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    return {
        "Loss": float(loss_val),
        "Accuracy": acc,
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
        "Macro_Precision": float(mp),
        "Macro_Recall": float(mr),
        "Macro_F1": float(mf1),
        "Weighted_F1": float(wf1),
        "ACA_F1": float(f1_cls[0]),
        "Normal_F1": float(f1_cls[1]),
        "MCC": mcc,
        "Kappa": kappa,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
    }


def _collect_predictions(model, dataset):
    y_true, y_probs = [], []
    for images, labels in dataset:
        preds = model(images, training=False).numpy()
        y_probs.append(preds)
        y_true.append(labels.numpy().astype(int))
    y_true = np.concatenate(y_true)
    y_probs = np.concatenate(y_probs, axis=0)
    y_pred = np.argmax(y_probs, axis=1)
    return y_true, y_pred, y_probs


def measure_inference_speed(model, test_ds, n_single_runs=50):
    @tf.function
    def _forward(x):
        return model(x, training=False)

    sample_batch, _ = next(iter(test_ds))
    single_img = sample_batch[:1]

    # Warm up graph tracing before timing single-image latency
    for _ in range(5):
        _ = _forward(single_img).numpy()

    t0 = time.perf_counter()
    for _ in range(n_single_runs):
        _ = _forward(single_img).numpy()
    latency_ms = ((time.perf_counter() - t0) / n_single_runs) * 1000.0

    # Measure batched throughput across the full test split
    _ = _forward(sample_batch).numpy()
    n_samples = 0
    t_batch = time.perf_counter()
    for images, _ in test_ds:
        _ = _forward(images).numpy()
        n_samples += int(images.shape[0])
    throughput_sps = n_samples / max(time.perf_counter() - t_batch, 1e-6)

    return round(latency_ms, 2), round(throughput_sps, 1)


def _merge_histories(h1, h2=None):
    rows = []
    n1 = len(h1.get("loss", []))
    for i in range(n1):
        rows.append(
            {
                "Epoch": i + 1,
                "Stage": "train",
                "Train_Loss": float(h1["loss"][i]),
                "Val_Loss": float(h1["val_loss"][i]),
                "Train_Acc": float(h1["accuracy"][i]),
                "Val_Acc": float(h1["val_accuracy"][i]),
            }
        )

    if h2:
        n2 = len(h2.get("loss", []))
        for j in range(n2):
            rows.append(
                {
                    "Epoch": n1 + j + 1,
                    "Stage": "fine_tune",
                    "Train_Loss": float(h2["loss"][j]),
                    "Val_Loss": float(h2["val_loss"][j]),
                    "Train_Acc": float(h2["accuracy"][j]),
                    "Val_Acc": float(h2["val_accuracy"][j]),
                }
            )
    return rows


def _make_callbacks(
    ckpt_path,
    patience,
    use_reduce_lr,
    initial_best_loss=None,
):
    cbs = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            initial_value_threshold=initial_best_loss,
            verbose=1,
        ),
    ]
    if use_reduce_lr:
        cbs.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=cfg.LR_FACTOR,
                patience=cfg.LR_PATIENCE,
                min_lr=cfg.MIN_LR,
                verbose=1,
            )
        )
    return cbs


def train_single_model(
    model_key,
    bundle,
    epochs_override=None,
    batch_size=cfg.BATCH_SIZE,
    seed=cfg.SEED,
    augment=False,
    fine_tune=False,
    fine_tune_epochs=cfg.FINE_TUNE_EPOCHS,
):
    spec = cfg.MODEL_DEFAULTS[model_key]
    label = cfg.MODEL_LABELS[model_key]
    epochs = epochs_override if epochs_override is not None else spec["epochs"]
    ckpt_path = cfg.ckpt_path_for(model_key)

    cfg.seed_everything(seed)
    train_ds, val_ds, test_ds = build_datasets(
        model_key,
        bundle,
        batch_size=batch_size,
        seed=seed,
        augment=augment,
    )

    print(f"\n{'=' * 65}")
    print(
        f"Training {label} ({model_key}) | epochs={epochs}, "
        f"lr={spec['lr']}, augment={augment}"
    )
    print(f"{'=' * 65}")

    model = build_model(model_key)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=spec["lr"]),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    total_params, trainable_params, non_trainable_params = count_parameters(model)
    print(
        f"Parameters -> Total: {total_params:,} | "
        f"Trainable: {trainable_params:,} | Frozen: {non_trainable_params:,}"
    )

    t0 = time.perf_counter()
    h1 = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=_make_callbacks(ckpt_path, spec["patience"], spec["reduce_lr"]),
        verbose=1,
    )

    h2_dict = None
    best_stage1_loss = float(min(h1.history["val_loss"]))
    if fine_tune and model_key in cfg.TRANSFER_KEYS:
        unfrozen = unfreeze_top_block(model, model_key)
        print(
            f"\nFine-tuning {label}: unfroze {unfrozen} top conv layers "
            f"(lr={cfg.FINE_TUNE_LR}, epochs={fine_tune_epochs})"
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg.FINE_TUNE_LR),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        total_params, trainable_params, non_trainable_params = count_parameters(model)
        ft_cbs = _make_callbacks(
            ckpt_path,
            patience=3,
            use_reduce_lr=True,
            initial_best_loss=best_stage1_loss,
        )
        h2 = model.fit(
            train_ds,
            epochs=fine_tune_epochs,
            validation_data=val_ds,
            callbacks=ft_cbs,
            verbose=1,
        )
        h2_dict = h2.history

    train_time_s = time.perf_counter() - t0
    history_rows = _merge_histories(h1.history, h2_dict)
    pd.DataFrame(history_rows).to_csv(cfg.history_path_for(model_key), index=False)

    best_row = min(history_rows, key=lambda r: r["Val_Loss"])

    if ckpt_path.is_file():
        best_model = load_saved_model(ckpt_path)
    else:
        best_model = model

    test_loss, _ = best_model.evaluate(test_ds, verbose=0)
    y_true, y_pred, y_prob = _collect_predictions(best_model, test_ds)
    metrics = compute_metrics(y_true, y_pred, y_prob, loss_val=test_loss)
    latency_ms, infer_sps = measure_inference_speed(best_model, test_ds)

    np.savez_compressed(
        cfg.pred_path_for(model_key),
        y_true=y_true.astype(np.int64),
        y_pred=y_pred.astype(np.int64),
        y_prob=y_prob.astype(np.float64),
    )

    ckpt_mb = round(ckpt_path.stat().st_size / (1024**2), 2) if ckpt_path.is_file() else 0.0
    summary = {
        "Key": model_key,
        "Model": label,
        "Total_Params": total_params,
        "Trainable_Params": trainable_params,
        "Ckpt_MB": ckpt_mb,
        "Best_Epoch": int(best_row["Epoch"]),
        "Best_Val_Loss": round(float(best_row["Val_Loss"]), 4),
        "Best_Val_Acc": round(float(best_row["Val_Acc"]), 4),
        "Train_Time_s": round(train_time_s, 1),
        "Latency_ms": latency_ms,
        "Infer_SPS": infer_sps,
        "Augmented": bool(augment),
        "Fine_Tuned": bool(fine_tune and model_key in cfg.TRANSFER_KEYS),
        **metrics,
    }

    print(
        f"--> [{label} | Best Ep {summary['Best_Epoch']}] "
        f"Test Loss: {metrics['Loss']:.4f} | Acc: {metrics['Accuracy'] * 100:.2f}% | "
        f"Sens: {metrics['Sensitivity'] * 100:.2f}% | Spec: {metrics['Specificity'] * 100:.2f}% | "
        f"Macro-F1: {metrics['Macro_F1']:.4f} | AUC: {metrics['ROC_AUC']:.4f} | "
        f"Latency: {latency_ms:.2f} ms/img | Time: {train_time_s / 60:.1f} min"
    )

    del model, best_model
    keras.backend.clear_session()
    gc.collect()
    return summary, history_rows


def _load_existing_results():
    if cfg.RESULTS_JSON.is_file():
        with open(cfg.RESULTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"models": {}, "histories": {}}


def run_training(
    model_keys=None,
    data_dir=None,
    zip_path=None,
    epochs=None,
    batch_size=cfg.BATCH_SIZE,
    seed=cfg.SEED,
    device=None,
    augment=False,
    fine_tune=False,
    fine_tune_epochs=cfg.FINE_TUNE_EPOCHS,
):
    cfg.ensure_dirs()
    device_label = cfg.configure_tf(device)
    env_info = cfg.save_env_info(device_label)
    print(
        f"TensorFlow {env_info['tensorflow_version']} | Device: {env_info['device']} | "
        f"Seed: {seed}"
    )

    bundle = load_splits(data_dir=data_dir, zip_path=zip_path, seed=seed)
    targets = list(model_keys) if model_keys else list(cfg.MODEL_KEYS)

    payload = _load_existing_results()
    payload["seed"] = seed
    payload.setdefault("models", {})
    payload.setdefault("histories", {})

    for key in targets:
        if key not in cfg.MODEL_KEYS:
            raise ValueError(f"Unknown model key {key!r}; choose from {cfg.MODEL_KEYS}")
        summary, history_rows = train_single_model(
            model_key=key,
            bundle=bundle,
            epochs_override=epochs,
            batch_size=batch_size,
            seed=seed,
            augment=augment,
            fine_tune=fine_tune,
            fine_tune_epochs=fine_tune_epochs,
        )
        payload["models"][key] = summary
        payload["histories"][key] = history_rows

        # Save after each model so partial runs survive disconnects
        with open(cfg.RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    ordered = [payload["models"][k] for k in cfg.MODEL_KEYS if k in payload["models"]]
    cols = [
        "Model",
        "Total_Params",
        "Best_Epoch",
        "Loss",
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "ROC_AUC",
        "Latency_ms",
    ]
    print("\nCompleted Benchmark Summary:")
    print(pd.DataFrame(ordered)[cols].to_string(index=False))
    print(f"\nSaved benchmark state -> {cfg.RESULTS_JSON}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train all 6 colon histopathology models on LC25000."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(cfg.MODEL_KEYS),
        default=None,
        help="Subset of models to train (default: all 6)",
    )
    parser.add_argument("--data-dir", default=None, help="Path to extracted dataset folder")
    parser.add_argument("--zip", dest="zip_path", default=None, help="Path to archive.zip")
    parser.add_argument("--epochs", type=int, default=None, help="Override Stage-1 epochs")
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--device", default=None, choices=["cpu", "gpu"])
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable random flip/rotation/zoom augmentation during training",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Run a Stage-2 top-block fine-tuning pass on transfer backbones",
    )
    parser.add_argument("--fine-tune-epochs", type=int, default=cfg.FINE_TUNE_EPOCHS)
    args = parser.parse_args()

    run_training(
        model_keys=args.models,
        data_dir=args.data_dir,
        zip_path=args.zip_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        augment=args.augment,
        fine_tune=args.fine_tune,
        fine_tune_epochs=args.fine_tune_epochs,
    )
