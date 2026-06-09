#!/usr/bin/env python3
"""
run_moe.py - Load Qwen-3.6-35B-A3B with MoE sparsity using BeeLLama backend on Tesla P40 (CUDA1).
Prints current settings and verifies VRAM consumption without running inference.
"""

import os
import json
import sys
import subprocess
from pathlib import Path

def get_vram_usage():
    """Return VRAM used in MiB for GPU 0 (Tesla P40 after CUDA_VISIBLE_DEVICES=1)."""
    try:
        # Use nvidia-smi to get memory used
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            # nvidia-smi returns one line per GPU; we set CUDA_VISIBLE_DEVICES=1 so the
            # first (and only) GPU in the visible list is the physical GPU 1 (P40).
            vram_mib = int(result.stdout.strip())
            return vram_mib
        else:
            print(f"Warning: nvidia-smi failed: {result.stderr}", file=sys.stderr)
    except Exception as e:
        print(f"Warning: could not query VRAM: {e}", file=sys.stderr)
    return None

def main():
    # --- Load configuration ---
    config_path = Path(__file__).parent / "quant_config.json"
    if not config_path.is_file():
        print(f"Error: Configuration file not found: {config_path}", file=sys.stderr)
        sys.exit(1)
    with open(config_path, "r") as f:
        config = json.load(f)

    quant_cfg = config.get("quantization", {})
    moe_cfg = config.get("moe", {})

    # --- Environment setup for Tesla P40 (CUDA1) ---
    # Make sure the backend sees only the second GPU (index 1 in system, index 0 after masking)
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    # Optional: limit GPU memory usage (not required for just loading)
    # os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    # --- Model path (relative or from env) ---
    model_env = os.environ.get("MODEL_PATH")
    if model_env:
        model_path = Path(model_env)
    else:
        # Default relative location; adjust if needed
        model_path = Path(__file__).parent / "models" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"

    if not model_path.is_file():
        print(f"Error: Model file not found: {model_path}", file=sys.stderr)
        print("Set MODEL_PATH environment variable or place the GGUF model under ./models/", file=sys.stderr)
        sys.exit(1)

    # --- Import llama.cpp bindings ---
    try:
        from llama_cpp import Llama
    except ImportError as e:
        print(f"Error: llama_cpp Python bindings not installed: {e}", file=sys.stderr)
        print("Install with: pip3 install --user --break-system-packages llama-cpp-python", file=sys.stderr)
        sys.exit(1)

    # --- Print current settings ---
    print("=== Luce Spark: MoE-sparse Model Loader ===")
    print(f"Configuration file: {config_path}")
    print(json.dumps(config, indent=2))
    print(f"Model path: {model_path}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Quantization: {quant_cfg}")
    print(f"MoE settings: {moe_cfg}")
    print()

    # --- Measure VRAM before loading ---
    vram_before = get_vram_usage()
    if vram_before is not None:
        print(f"VRAM before loading model: {vram_before} MiB")
    else:
        print("VRAM before loading model: unknown")

    # --- Load model ---
    # Parameters:
    #   n_ctx: context length from config (default 131072 if not specified)
    #   n_batch: batch size for prompt processing (keep low to reduce VRAM)
    #   n_threads: number of CPU threads (use system count)
    #   n_gpu_layers: number of layers to offload to GPU.
    #       For a 35B MoE model we cannot fit all layers in 16GB; we rely on sparsity.
    #       We'll offload a reasonable number (e.g., 28) and keep the rest on CPU.
    #       The exact number is experimental; we choose a value that fits.
    #   n_parallel: number of parallel sequences (set to 1 for simplicity).
    #   verbose: disable excessive logging.
    n_ctx = 131072  # could read from config if present
    n_batch = 8
    try:
        import os
        n_threads = min(os.cpu_count() or 4, 8)
    except Exception:
        n_threads = 4

    # Heuristic: offload half the layers (assuming ~80 layers total for 35B)
    # Adjust based on empirical VRAM; we start with 20.
    n_gpu_layers = 20

    print(f"Loading model with n_ctx={n_ctx}, n_batch={n_batch}, n_threads={n_threads}, n_gpu_layers={n_gpu_layers}...")
    try:
        model = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            n_parallel=1,
            verbose=False,
            # MoE-specific parameters (if supported by the backend)
            # Note: llama_cpp may expose MoE via extra args; we pass as kwargs if known.
            # For now we rely on the model's internal MoE and the sparsity is handled by the backend.
        )
    except Exception as e:
        print(f"Error during model loading: {e}", file=sys.stderr)
        sys.exit(1)

    # --- Measure VRAM after loading ---
    vram_after = get_vram_usage()
    if vram_after is not None:
        print(f"VRAM after loading model: {vram_after} MiB")
        if vram_before is not None:
            print(f"VRAM allocated by model: {vram_after - vram_before} MiB")
    else:
        print("VRAM after loading model: unknown")

    # --- Success ---
    print("\nModel loaded successfully. No inference performed.")
    # Clean up is not necessary; script ends.

if __name__ == "__main__":
    main()