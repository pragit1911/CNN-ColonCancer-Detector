import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "data": "data.py",
    "check": "models.py",
    "train": "train.py",
    "gradcam": "gradcam.py",
    "eval": "evaluate.py",
    "app": "app.py",
}


def run_step(step, extra_args=None):
    cmd = [sys.executable, str(ROOT / SCRIPTS[step])]
    if extra_args:
        cmd.extend(extra_args)
    subprocess.run(cmd, check=True)


def run_all(extra_args):
    parser = argparse.ArgumentParser(
        prog="python run.py all",
        description="Run split prep, training, Grad-CAM generation, and benchmark reporting.",
    )
    parser.add_argument("--data-dir", default=None, help="Path to extracted LC25000 folder")
    parser.add_argument("--zip", dest="zip_path", default=None, help="Path to LC25000 archive.zip")
    parser.add_argument("--device", default=None, choices=["cpu", "gpu"])
    parser.add_argument("--seed", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--refresh", action="store_true", help="Rebuild cached split CSVs")
    parser.add_argument(
        "--bundle",
        action="store_true",
        help="Package tables, plots, and Grad-CAM images into outputs/benchmark_artifacts.zip",
    )
    known, train_extra = parser.parse_known_args(extra_args)

    data_args = []
    train_args = list(train_extra)
    gradcam_args = []
    eval_args = []

    if known.data_dir:
        for bucket in (data_args, train_args, gradcam_args, eval_args):
            bucket.extend(["--data-dir", known.data_dir])
    if known.zip_path:
        for bucket in (data_args, train_args, gradcam_args, eval_args):
            bucket.extend(["--zip", known.zip_path])
    if known.device:
        for bucket in (train_args, gradcam_args):
            bucket.extend(["--device", known.device])
    if known.seed:
        for bucket in (data_args, train_args, gradcam_args):
            bucket.extend(["--seed", known.seed])
    if known.models:
        for bucket in (train_args, gradcam_args):
            bucket.extend(["--models", *known.models])
    if known.refresh:
        data_args.append("--refresh")
    if known.bundle:
        eval_args.append("--bundle")

    run_step("data", data_args)
    run_step("train", train_args)
    run_step("gradcam", gradcam_args)
    run_step("eval", eval_args)


def print_usage():
    print("Usage: python run.py <command> [script flags]")
    print("  data     Extract/download LC25000 and cache 80/10/10 stratified colon splits")
    print("  check    Verify forward pass, parameter counts, and Grad-CAM target layers")
    print("  train    Train VGG16, ResNet50, MobileNetV2, EfficientNetB0, and Custom CNNs")
    print("  gradcam  Generate 300-DPI Grad-CAM grids or explain a single colon slide")
    print("  eval     Export CSV/LaTeX tables, McNemar tests, ROC/PR plots, and error logs")
    print("  app      Launch the Gradio web UI for multi-model inference + Grad-CAM")
    print("  all      Run data -> train -> gradcam -> eval sequentially")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print_usage()
        sys.exit(0 if len(sys.argv) >= 2 else 1)

    target = sys.argv[1]
    if target not in (*SCRIPTS, "all"):
        print(f"Unknown command: {target}\n", file=sys.stderr)
        print_usage()
        sys.exit(1)

    extra = sys.argv[2:]
    try:
        if target == "all":
            run_all(extra)
        else:
            run_step(target, extra)
    except KeyboardInterrupt:
        sys.exit(0)
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
