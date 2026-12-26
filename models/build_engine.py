#!/usr/bin/env python3
"""
EdgeStream TensorRT Engine Builder
===================================
Compiles YOLO models or custom ONNX models into hardware-optimized NVIDIA TensorRT
execution plans (.engine) compiled specifically for your local GPU architecture.

Usage Examples:
  # 1. Interactive prompt (no arguments):
  python3 models/build_engine.py

  # 2. Command-line specification:
  python3 models/build_engine.py --model yolov8n --precision fp16
  python3 models/build_engine.py --model yolov8s --precision fp16 --imgsz 640
  python3 models/build_engine.py --onnx models/yolov8s.onnx --precision fp16
"""

import os
import sys
import argparse
from pathlib import Path

try:
    import tensorrt as trt
except ImportError:
    print("[ERROR] TensorRT Python package not found.")
    print(
        "Ensure you have activated your virtual environment (e.g., 'dl312') with TensorRT installed."
    )
    sys.exit(1)


def get_models_dir() -> Path:
    """Returns the absolute path to the project's models/ directory."""
    current_script = Path(__file__).resolve()
    return current_script.parent


def export_to_onnx(
    model_spec: str, precision: str, imgsz: int, output_dir: Path
) -> Path:
    """
    Exports a PyTorch / Ultralytics model specification to an ONNX graph.
    If the file is already an ONNX model, returns the path directly.
    """
    candidate_path = Path(model_spec)
    if candidate_path.suffix.lower() == ".onnx" and candidate_path.exists():
        return candidate_path

    # Check if ONNX already exists in output_dir
    precision_suffix = "_f16" if precision == "fp16" else ""
    expected_onnx = output_dir / f"{candidate_path.stem}{precision_suffix}.onnx"
    if expected_onnx.exists():
        print(f"[INFO] Found existing ONNX graph: {expected_onnx}")
        return expected_onnx

    std_onnx = output_dir / f"{candidate_path.stem}.onnx"
    if std_onnx.exists():
        print(f"[INFO] Found existing ONNX graph: {std_onnx}")
        return std_onnx

    print(
        f"[INFO] Exporting '{model_spec}' to ONNX format (precision={precision}, imgsz={imgsz})..."
    )
    is_rtdetr = "rtdetr" in Path(model_spec).stem.lower()
    try:
        if is_rtdetr:
            from ultralytics import RTDETR

            model_cls = RTDETR
        else:
            from ultralytics import YOLO

            model_cls = YOLO
    except ImportError:
        print(
            "[ERROR] 'ultralytics' package is required to export PyTorch weights to ONNX."
        )
        print(
            "Please install via 'pip install ultralytics' or supply an existing .onnx file directly."
        )
        sys.exit(1)

    # Resolve .pt weight file path
    pt_path = (
        candidate_path
        if candidate_path.suffix.lower() == ".pt"
        else output_dir / f"{model_spec}.pt"
    )
    if not pt_path.exists():
        pt_path = Path(f"{model_spec}.pt")

    model = model_cls(str(pt_path) if pt_path.exists() else model_spec)
    is_half = precision == "fp16"

    exported_file = model.export(
        format="onnx", imgsz=imgsz, half=is_half, dynamic=False, opset=17
    )

    exported_path = Path(exported_file)
    target_path = output_dir / exported_path.name
    if exported_path.resolve() != target_path.resolve():
        import shutil

        shutil.move(str(exported_path), str(target_path))
        return target_path

    return exported_path


def build_tensorrt_engine(
    onnx_path: Path, engine_path: Path, workspace_gb: int = 2
) -> bool:
    """
    Compiles an ONNX model into a serialized TensorRT engine plan.
    """
    if not onnx_path.exists():
        print(f"[ERROR] ONNX file not found at: {onnx_path}")
        return False

    print(f"\n[INFO] Compiling TensorRT Engine for your local GPU architecture...")
    print(
        f"[INFO] Source ONNX:     {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.1f} MB)"
    )
    print(f"[INFO] Target Engine:   {engine_path}")
    print(f"[INFO] Workspace Limit: {workspace_gb} GB")
    print(f"[INFO] Profiling GPU kernel tactics (takes ~30-60 seconds)...")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("[ERROR] Failed to parse ONNX graph:")
            for i in range(parser.num_errors):
                print(f"  - {parser.get_error(i)}")
            return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("[ERROR] Failed to build serialized TensorRT engine.")
        return False

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    size_mb = serialized_engine.nbytes / (1024 * 1024)
    print(f"\n[SUCCESS] TensorRT Engine successfully compiled and serialized!")
    print(f"[SUCCESS] Destination: {engine_path} ({size_mb:.1f} MB)")
    return True


def interactive_prompt() -> tuple[str, str, int, int]:
    """Prompts the user interactively for model specifications."""
    print("EdgeStream TensorRT Model Engine Builder")
    print("Configure your target model specifications:\n")

    model = input(
        "  Model name or path (e.g., yolov8n, yolov8s, rtdetr-l, path/to/model.onnx) [yolov8n]: "
    ).strip()
    if not model:
        model = "yolov8n"

    precision = input("  Precision (fp16, fp32) [fp16]: ").strip().lower()
    if precision not in ("fp16", "fp32"):
        precision = "fp16"

    imgsz_str = input("  Input tensor resolution (square width/height) [640]: ").strip()
    imgsz = int(imgsz_str) if imgsz_str.isdigit() else 640

    ws_str = input("  GPU workspace limit in GB [2]: ").strip()
    workspace = int(ws_str) if ws_str.isdigit() else 2

    return model, precision, imgsz, workspace


def main():
    parser = argparse.ArgumentParser(
        description="EdgeStream TensorRT Engine Compiler: Builds hardware-accelerated .engine plans from model specs."
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="Model specification: model name (e.g. yolov8n, yolov8s) or path to .pt / .onnx file.",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Direct path to an existing ONNX model file.",
    )
    parser.add_argument(
        "-p",
        "--precision",
        type=str,
        choices=["fp16", "fp32"],
        default="fp16",
        help="Inference precision (default: fp16).",
    )
    parser.add_argument(
        "-s",
        "--imgsz",
        type=int,
        default=640,
        help="Square input dimension for the model tensor (default: 640).",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=int,
        default=2,
        help="Maximum GPU workspace memory limit in gigabytes (default: 2).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Output directory where .engine plans will be stored (defaults to models/).",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive prompt mode.",
    )

    args = parser.parse_args()
    models_dir = (
        Path(args.output_dir).resolve() if args.output_dir else get_models_dir()
    )

    # Determine execution mode: CLI arguments or interactive prompts
    if args.interactive or (args.model is None and args.onnx is None):
        if sys.stdin.isatty() or args.interactive:
            model_spec, precision, imgsz, workspace = interactive_prompt()
            onnx_path = None
        else:
            # Non-interactive fallback default
            model_spec = "yolov8n"
            precision = args.precision
            imgsz = args.imgsz
            workspace = args.workspace
            onnx_path = None
    else:
        model_spec = args.model
        onnx_path = Path(args.onnx) if args.onnx else None
        precision = args.precision
        imgsz = args.imgsz
        workspace = args.workspace

    # Resolve ONNX graph
    if onnx_path and onnx_path.exists():
        resolved_onnx = onnx_path
        stem = resolved_onnx.stem
    else:
        resolved_onnx = export_to_onnx(model_spec, precision, imgsz, models_dir)
        stem = Path(model_spec).stem

    # Deduce engine output path
    engine_name = f"{stem}_{precision}.engine"
    engine_path = models_dir / engine_name

    # Build TensorRT engine
    success = build_tensorrt_engine(resolved_onnx, engine_path, workspace)
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
