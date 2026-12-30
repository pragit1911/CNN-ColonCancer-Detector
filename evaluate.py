import argparse
import json
import math
from pathlib import Path
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)

import config as cfg
from data import load_splits

SUMMARY_COLS = [
    "Model",
    "Total_Params",
    "Trainable_Params",
    "Ckpt_MB",
    "Best_Epoch",
    "Train_Time_s",
    "Latency_ms",
    "Infer_SPS",
    "Loss",
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_F1",
    "ACA_F1",
    "Normal_F1",
    "MCC",
    "Kappa",
    "ROC_AUC",
    "PR_AUC",
]

SUMMARY_LATEX_MAP = {
    "Model": "Model",
    "Params_M": "Params (M)",
    "Latency_ms": "Latency (ms)",
    "Loss": "Loss",
    "Accuracy": "Acc",
    "Sensitivity": "Sens",
    "Specificity": "Spec",
    "Macro_F1": "Macro-F1",
    "MCC": "MCC",
    "ROC_AUC": "ROC-AUC",
}

MCNEMAR_LATEX_MAP = {
    "Model_A": "Model A",
    "Model_B": "Model B",
    "A_Right_B_Wrong": "A Right / B Wrong",
    "A_Wrong_B_Right": "A Wrong / B Right",
    "p_value": "p-value",
    "Significant_0.05": "p < 0.05",
    "Significant_0.001": "p < 0.001",
}

MODEL_COLORS = {
    "vgg16": "#1f77b4",
    "resnet50": "#ff7f0e",
    "mobilenetv2": "#2ca02c",
    "efficientnetb0": "#d62728",
    "custom_cnn": "#17becf",
    "adv_custom_cnn": "#9467bd",
}


def _setup_plot_style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def _write_latex(df, col_map, path, float_fmt="%.4f"):
    out = df[list(col_map.keys())].rename(columns=col_map)
    tex = out.to_latex(index=False, float_format=float_fmt, escape=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)


def _load_predictions(model_keys):
    preds = {}
    for key in model_keys:
        path = cfg.pred_path_for(key)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing saved test predictions for '{key}': {path}"
            )
        with np.load(path) as data:
            preds[key] = {
                "y_true": data["y_true"].astype(int),
                "y_pred": data["y_pred"].astype(int),
                "y_prob": data["y_prob"].astype(np.float64),
            }
    return preds


def _build_per_class_table(model_keys, preds):
    rows = []
    for key in model_keys:
        pack = preds[key]
        p, r, f1, sup = precision_recall_fscore_support(
            pack["y_true"],
            pack["y_pred"],
            labels=list(range(cfg.NUM_CLASSES)),
            average=None,
            zero_division=0,
        )
        for cls_idx, cls_name in enumerate(cfg.DISPLAY_NAMES):
            rows.append(
                {
                    "Model": cfg.MODEL_LABELS[key],
                    "Class": cls_name,
                    "Precision": float(p[cls_idx]),
                    "Recall": float(r[cls_idx]),
                    "F1": float(f1[cls_idx]),
                    "Support": int(sup[cls_idx]),
                }
            )
    return pd.DataFrame(rows)


def _compute_mcnemar(summary_df, preds):
    # Rank by highest Macro-F1, breaking near-100% ties by lowest test cross-entropy loss
    ranked_keys = summary_df.sort_values(
        ["Macro_F1", "Loss"], ascending=[False, True]
    )["Key"].tolist()
    best_key = ranked_keys[0]

    if len(ranked_keys) < 2:
        return best_key, pd.DataFrame()

    pairs = [(best_key, other) for other in ranked_keys[1:]]
    ablation_pair = ("adv_custom_cnn", "custom_cnn")
    if (
        ablation_pair[0] in preds
        and ablation_pair[1] in preds
        and ablation_pair not in pairs
        and (ablation_pair[1], ablation_pair[0]) not in pairs
    ):
        pairs.append(ablation_pair)

    rows = []
    for k1, k2 in pairs:
        y1 = preds[k1]["y_true"]
        y2 = preds[k2]["y_true"]
        if not np.array_equal(y1, y2):
            raise RuntimeError(
                f"Test label alignment mismatch between {k1} and {k2}."
            )

        c1 = preds[k1]["y_pred"] == y1
        c2 = preds[k2]["y_pred"] == y1
        b = int(np.sum(c1 & ~c2))
        c = int(np.sum(~c1 & c2))
        pval = (
            float(binomtest(b, b + c, p=0.5, alternative="two-sided").pvalue)
            if (b + c) > 0
            else 1.0
        )
        rows.append(
            {
                "Model_A": cfg.MODEL_LABELS[k1],
                "Model_B": cfg.MODEL_LABELS[k2],
                "A_Right_B_Wrong": b,
                "A_Wrong_B_Right": c,
                "p_value": pval,
                "Significant_0.05": pval < 0.05,
                "Significant_0.001": pval < 0.001,
            }
        )
    return best_key, pd.DataFrame(rows)


def _plot_learning_curves(model_keys, histories):
    present = [k for k in model_keys if histories.get(k)]
    if not present:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for key in present:
        hdf = pd.DataFrame(histories[key])
        label = cfg.MODEL_LABELS[key]
        color = MODEL_COLORS.get(key)
        axes[0, 0].plot(
            hdf["Epoch"], hdf["Train_Acc"] * 100.0, marker="o", color=color, label=label
        )
        axes[0, 1].plot(
            hdf["Epoch"], hdf["Val_Acc"] * 100.0, marker="s", color=color, label=label
        )
        axes[1, 0].plot(
            hdf["Epoch"], hdf["Train_Loss"], marker="o", color=color, label=label
        )
        axes[1, 1].plot(
            hdf["Epoch"], hdf["Val_Loss"], marker="s", color=color, label=label
        )

    panels = [
        ("Training Accuracy", "Accuracy (%)"),
        ("Validation Accuracy", "Accuracy (%)"),
        ("Training Loss", "Loss"),
        ("Validation Loss", "Loss"),
    ]
    for ax, (title, ylabel) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / "fig1_learning_curves.png", dpi=300)
    plt.close(fig)


def _plot_confusion_matrices(model_keys, preds):
    n_models = len(model_keys)
    ncols = 3 if n_models >= 5 else min(2, n_models)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    cmaps = {
        "vgg16": "Blues",
        "resnet50": "Oranges",
        "mobilenetv2": "Greens",
        "efficientnetb0": "Reds",
        "custom_cnn": "GnBu",
        "adv_custom_cnn": "Purples",
    }

    for ax, key in zip(axes_flat, model_keys):
        pack = preds[key]
        cm = confusion_matrix(
            pack["y_true"], pack["y_pred"], labels=list(range(cfg.NUM_CLASSES))
        )
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = cm / row_sums * 100.0
        annot = np.array(
            [
                [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(cfg.NUM_CLASSES)]
                for i in range(cfg.NUM_CLASSES)
            ]
        )
        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap=cmaps.get(key, "Blues"),
            cbar=False,
            vmin=0,
            vmax=100,
            xticklabels=cfg.DISPLAY_NAMES,
            yticklabels=cfg.DISPLAY_NAMES,
            linewidths=0.6,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(cfg.MODEL_LABELS[key], fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes_flat[n_models:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / "fig2_confusion_matrices.png", dpi=300)
    plt.close(fig)


def _plot_roc_pr_curves(model_keys, preds):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    pos_idx = cfg.POSITIVE_CLASS_IDX
    pos_name = cfg.DISPLAY_NAMES[pos_idx]

    for key in model_keys:
        pack = preds[key]
        y_true_pos = (pack["y_true"] == pos_idx).astype(int)
        y_prob_pos = pack["y_prob"][:, pos_idx]
        if len(np.unique(y_true_pos)) < 2:
            continue

        color = MODEL_COLORS.get(key)
        label = cfg.MODEL_LABELS[key]

        fpr, tpr, _ = roc_curve(y_true_pos, y_prob_pos)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(
            fpr, tpr, color=color, lw=2.0, label=f"{label} (AUC={roc_auc:.4f})"
        )

        prec, rec, _ = precision_recall_curve(y_true_pos, y_prob_pos)
        ap = average_precision_score(y_true_pos, y_prob_pos)
        axes[1].plot(
            rec, prec, color=color, lw=2.0, label=f"{label} (AP={ap:.4f})"
        )

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    axes[0].set_xlim([-0.01, 1.0])
    axes[0].set_ylim([0.0, 1.03])
    axes[0].set_title(f"ROC Curve — Positive Class: {pos_name}")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].set_xlim([0.0, 1.01])
    axes[1].set_ylim([0.0, 1.03])
    axes[1].set_title(f"Precision-Recall Curve — Positive Class: {pos_name}")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / "fig3_roc_pr_curves.png", dpi=300)
    plt.close(fig)


def _plot_benchmark_comparison(summary_df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    colors = [MODEL_COLORS.get(k, "#4c72b0") for k in summary_df["Key"]]
    labels = summary_df["Model"].tolist()

    # 1. Test Accuracy (%)
    acc_pct = summary_df["Accuracy"].to_numpy() * 100.0
    y_min = max(0.0, math.floor(float(acc_pct.min()) - 2.0))
    y_max = min(100.8, float(acc_pct.max()) + 1.2)
    acc_off = max(0.15, (y_max - y_min) * 0.02)

    bars = axes[0, 0].bar(labels, acc_pct, color=colors, width=0.58)
    axes[0, 0].set_ylim(y_min, y_max)
    axes[0, 0].set_ylabel("Test Accuracy (%)")
    axes[0, 0].set_title("Final Test Accuracy Comparison")
    axes[0, 0].tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, acc_pct):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            val + acc_off,
            f"{val:.2f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # 2. Test Cross-Entropy Loss
    losses = summary_df["Loss"].to_numpy()
    loss_off = max(float(losses.max()) * 0.025, 0.001)
    bars = axes[0, 1].bar(labels, losses, color=colors, width=0.58)
    axes[0, 1].set_ylim(0.0, float(losses.max()) * 1.18 + 1e-4)
    axes[0, 1].set_ylabel("Cross-Entropy Loss")
    axes[0, 1].set_title("Final Test Loss Comparison (Lower is Better)")
    axes[0, 1].tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, losses):
        axes[0, 1].text(
            bar.get_x() + bar.get_width() / 2,
            val + loss_off,
            f"{val:.4f}",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # 3. Model Complexity (Total Parameters in Millions)
    params_m = summary_df["Total_Params"].to_numpy() / 1e6
    param_off = max(float(params_m.max()) * 0.025, 0.1)
    bars = axes[1, 0].bar(labels, params_m, color=colors, width=0.58)
    axes[1, 0].set_ylim(0.0, float(params_m.max()) * 1.18 + 0.1)
    axes[1, 0].set_ylabel("Total Parameters (Millions)")
    axes[1, 0].set_title("Model Complexity (Parameter Count)")
    axes[1, 0].tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, params_m):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2,
            val + param_off,
            f"{val:.2f}M",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # 4. Macro-F1 vs. Single-Image Latency (marker size scaled by parameters)
    f1_pct = summary_df["Macro_F1"].to_numpy() * 100.0
    latencies = summary_df["Latency_ms"].to_numpy()
    sizes = np.clip(params_m * 18.0 + 70.0, 80.0, 650.0)

    axes[1, 1].scatter(
        latencies,
        f1_pct,
        s=sizes,
        c=colors,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.8,
    )
    for idx, row in summary_df.reset_index(drop=True).iterrows():
        axes[1, 1].annotate(
            f"{row['Model']}\n({params_m[idx]:.2f}M)",
            (latencies[idx], f1_pct[idx]),
            textcoords="offset points",
            xytext=(8, -6),
            fontsize=8,
        )
    axes[1, 1].set_xlabel("Single-Image Latency (ms)")
    axes[1, 1].set_ylabel("Test Macro-F1 (%)")
    axes[1, 1].set_title("Accuracy vs. Inference Latency & Model Size")

    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / "fig4_benchmark_comparison.png", dpi=300)
    plt.close(fig)


def _export_error_analysis(best_key, preds, data_dir=None, zip_path=None):
    bundle = load_splits(data_dir=data_dir, zip_path=zip_path)
    test_df = bundle.test
    pack = preds[best_key]

    if not np.array_equal(test_df["label"].to_numpy(dtype=int), pack["y_true"]):
        raise RuntimeError(
            "Cached test split labels do not match saved predictions. "
            "Re-run training if splits were regenerated."
        )

    err_df = pd.DataFrame(
        {
            "test_idx": test_df.index,
            "filename": test_df["path"].map(lambda p: Path(p).name),
            "true_label": [cfg.DISPLAY_NAMES[i] for i in pack["y_true"]],
            "pred_label": [cfg.DISPLAY_NAMES[i] for i in pack["y_pred"]],
            "confidence": np.round(np.max(pack["y_prob"], axis=1), 5),
            "prob_colon_aca": np.round(pack["y_prob"][:, 0], 5),
            "prob_colon_normal": np.round(pack["y_prob"][:, 1], 5),
        }
    )

    mistakes = (
        err_df[pack["y_true"] != pack["y_pred"]]
        .sort_values("confidence", ascending=False)
        .reset_index(drop=True)
    )
    mistakes.to_csv(cfg.TABLE_DIR / "error_analysis_best_model.csv", index=False)
    return mistakes, len(test_df)


def package_artifacts(out_zip=None):
    zip_dest = Path(out_zip) if out_zip else (cfg.OUT_DIR / "benchmark_artifacts.zip")
    skip_dirs = {cfg.CKPT_DIR.resolve(), cfg.PREDS_DIR.resolve()}
    skip_exts = {".keras", ".h5", ".npz", ".zip"}

    with zipfile.ZipFile(zip_dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(cfg.OUT_DIR.rglob("*")):
            if not file_path.is_file():
                continue
            if any(parent in skip_dirs for parent in file_path.resolve().parents):
                continue
            if file_path.suffix.lower() in skip_exts:
                continue
            zf.write(file_path, arcname=file_path.relative_to(cfg.OUT_DIR))
    return zip_dest


def run_evaluation(
    results_path=cfg.RESULTS_JSON,
    data_dir=None,
    zip_path=None,
    make_zip=False,
):
    cfg.ensure_dirs()
    _setup_plot_style()

    res_path = Path(results_path)
    if not res_path.is_file():
        raise FileNotFoundError(
            f"Results file not found: {res_path}. Run 'python run.py train' first."
        )

    with open(res_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    models_map = payload.get("models", {})
    model_keys = [k for k in cfg.MODEL_KEYS if k in models_map]
    if not model_keys:
        raise RuntimeError("No trained model records found in results.json.")

    # 1. Master benchmark table (CSV + LaTeX)
    summary_rows = [models_map[k] for k in model_keys]
    summary_df = pd.DataFrame(summary_rows)
    summary_df["Params_M"] = summary_df["Total_Params"] / 1e6

    summary_df[SUMMARY_COLS].to_csv(cfg.TABLE_DIR / "benchmark_summary.csv", index=False)
    _write_latex(
        summary_df,
        SUMMARY_LATEX_MAP,
        cfg.TABLE_DIR / "benchmark_summary.tex",
        float_fmt="%.4f",
    )

    # 2. Per-class classification metrics
    preds = _load_predictions(model_keys)
    per_class_df = _build_per_class_table(model_keys, preds)
    per_class_df.to_csv(cfg.TABLE_DIR / "per_class_metrics.csv", index=False)

    # 3. Pairwise exact McNemar significance tests
    best_key, mcnemar_df = _compute_mcnemar(summary_df, preds)
    if not mcnemar_df.empty:
        mcnemar_df.to_csv(cfg.TABLE_DIR / "mcnemar_significance.csv", index=False)
        _write_latex(
            mcnemar_df,
            MCNEMAR_LATEX_MAP,
            cfg.TABLE_DIR / "mcnemar_significance.tex",
            float_fmt="%.6f",
        )

    # 4. Comparison figures (300 DPI)
    _plot_learning_curves(model_keys, payload.get("histories", {}))
    _plot_confusion_matrices(model_keys, preds)
    _plot_roc_pr_curves(model_keys, preds)
    _plot_benchmark_comparison(summary_df)

    # 5. Error analysis log for the winning model
    mistakes, total_test = _export_error_analysis(
        best_key, preds, data_dir=data_dir, zip_path=zip_path
    )

    print("Benchmark Summary:")
    display_cols = [
        "Model",
        "Params_M",
        "Best_Epoch",
        "Loss",
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "ROC_AUC",
        "Latency_ms",
    ]
    print(summary_df[display_cols].to_string(index=False))

    print(f"\nBest Model: {cfg.MODEL_LABELS[best_key]}")
    print(
        f"Test Misclassifications: {len(mistakes)} / {total_test} "
        f"({len(mistakes) / max(total_test, 1) * 100.0:.2f}%)"
    )

    if not mcnemar_df.empty:
        print("\nPairwise Exact McNemar Significance Tests:")
        print(mcnemar_df.to_string(index=False))

    if not mistakes.empty:
        print("\nTop 5 Highest-Confidence Misclassifications:")
        print(
            mistakes[["filename", "true_label", "pred_label", "confidence"]]
            .head(5)
            .to_string(index=False)
        )

    if make_zip:
        out_zip = package_artifacts()
        size_mb = out_zip.stat().st_size / (1024**2)
        print(f"\nPackaged benchmark artifacts -> {out_zip} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export benchmark tables, McNemar tests, 300-DPI plots, and error analysis."
    )
    parser.add_argument("--results", default=str(cfg.RESULTS_JSON))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--zip", dest="zip_path", default=None)
    parser.add_argument(
        "--bundle",
        action="store_true",
        help="Package tables, plots, and Grad-CAM images into outputs/benchmark_artifacts.zip",
    )
    args = parser.parse_args()

    run_evaluation(
        results_path=args.results,
        data_dir=args.data_dir,
        zip_path=args.zip_path,
        make_zip=args.bundle,
    )
