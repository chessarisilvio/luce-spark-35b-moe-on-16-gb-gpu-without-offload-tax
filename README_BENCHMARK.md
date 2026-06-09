# Luce Spark: Manual Benchmark Guide for Free GPU

This document provides step‑by‑step instructions to benchmark the MoE‑sparse Qwen‑3.6‑35B‑A3B model on a free GPU (e.g., Tesla P40) using the BeeLLama backend. The benchmark measures throughput (tokens/second) and VRAM consumption for different batch sizes.

## Prerequisites

- The model file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` must be available. Place it in the `models/` directory relative to this project, or set the `MODEL_PATH` environment variable to its absolute location.
- Python 3.12+ with the following packages installed (user‑scope):
  ```bash
  python3 -m pip install --user --break-system-packages llama-cpp-python psutil tqdm
  ```
- The BeeLLama backend (`llama-server` compiled for Pascal sm_61) must be in your `PATH` or you can use the Python bindings as shown in `run_moe.py`.
- `nvidia-smi` must be available to monitor VRAM.

## Environment Setup

Before running the benchmark, configure the environment to target the free GPU (Tesla P40). In this project, CUDA device 1 corresponds to the P40.

```bash
export CUDA_VISIBLE_DEVICES=1   # expose only the P40 as GPU 0
export MODEL_PATH="$(pwd)/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"  # adjust if model is elsewhere
```

## Benchmark Script

A simple benchmark script is not yet included in the repository. You can use the following ad‑hoc Python script to measure throughput and VRAM for a given batch size. Save it as `benchmark_moe.py` in the project root.

```python
#!/usr/bin/env python3
"""
benchmark_moe.py - Measure throughput and VRAM for MoE‑sparse model.
Usage:
    python3 benchmark_moe.py --batch-size 1 --length 128
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from llama_cpp import Llama


def get_vram_usage():
    """Return VRAM used in MiB for the exposed GPU (CUDA_VISIBLE_DEVICES)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description="Benchmark MoE‑sparse model")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for prompt processing")
    parser.add_argument("--length", type=int, default=128, help="Prompt length (number of tokens)")
    parser.add_argument("--ctx", type=int, default=131072, help="Context size")
    args = parser.parse_args()

    # Load configuration (optional)
    config_path = Path(__file__).parent / "quant_config.json"
    config = {}
    if config_path.is_file():
        with open(config_path, "r") as f:
            config = json.load(f)

    # Model path
    model_env = os.environ.get("MODEL_PATH")
    if model_env:
        model_path = Path(model_env)
    else:
        model_path = Path(__file__).parent / "models" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"

    if not model_path.is_file():
        sys.exit(f"Model not found: {model_path}")

    # Environment for P40
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    # Load model
    print(f"Loading model from {model_path}...")
    start_load = time.time()
    llm = Llama(
        model_path=str(model_path),
        n_ctx=args.ctx,
        n_batch=args.batch_size,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=-1,  # offload all layers to GPU
        verbose=False,
    )
    load_time = time.time() - start_load
    print(f"Model loaded in {load_time:.2f}s")

    # Measure VRAM after load
    vram_after_load = get_vram_usage()
    print(f"VRAM after model load: {vram_after_load} MiB")

    # Prepare a dummy prompt (random tokens)
    import random
    prompt_tokens = [random.randint(0, llm.n_vocab() - 1) for _ in range(args.length)]

    # Benchmark generation
    print(f"Running benchmark with batch size {args.batch_size}, length {args.length}...")
    vram_before = get_vram_usage()
    start = time.time()
    # Generate a single token to measure prompt processing + first token
    _ = llm.generate(prompt_tokens, top_k=1, temp=0.0)
    elapsed = time.time() - start
    vram_after = get_vram_usage()

    tokens_per_sec = args.length / elapsed if elapsed > 0 else 0
    print(f"Elapsed time: {elapsed:.3f}s")
    print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")
    print(f"VRAM before generation: {vram_before} MiB")
    print(f"VRAM after generation: {vram_after} MiB")
    print(f"VRAM delta: {(vram_after or 0) - (vram_before or 0)} MiB")

    # Clean up
    del llm


if __name__ == "__main__":
    main()
```

Make the script executable:

```bash
chmod +x benchmark_moe.py
```

## Running the Benchmark

Execute the script with different batch sizes to observe VRAM usage and throughput. Example:

```bash
# Batch size 1
python3 benchmark_moe.py --batch-size 1 --length 256

# Batch size 4
python3 benchmark_moe.py --batch-size 4 --length 256

# Batch size 8
python3 benchmark_moe.py --batch-size 8 --length 256
```

You can also vary the prompt length (`--length`) to see how context size affects performance.

## Interpreting Results

- **Throughput (tokens/sec)**: Higher values indicate better performance. Expect throughput to decrease as batch size increases due to greater VRAM pressure and possible kernel launch overhead.
- **VRAM usage**: Monitor the VRAM delta reported by the script. The goal of Luce Spark is to keep VRAM consumption below ~14 GiB on a 16 GB GPU. If VRAM exceeds the GPU capacity, you will see OOM errors or slowdowns due to swapping.
- **Load time**: Primarily affected by disk I/O and model initialization; not a performance metric for steady‑state inference.
- **VRAM after load vs. after generation**: The difference shows the activation memory needed for the current batch. For MoE‑sparse models, this should grow sub‑linearly with batch size because only a fraction of experts are active per token.

## Tips for Accurate Measurement

1. **Warm‑up run**: Perform a single inference pass before timing to load kernels and caches.
2. **Close other GPU applications**: Ensure no other processes are using the P40 (check with `nvidia-smi`).
3. **Persist environment**: Keep `CUDA_VISIBLE_DEVICES=1` set throughout the benchmark session.
4. **Repeat measurements**: Run each configuration at least three times and take the median to mitigate variability.
5. **Monitor temperature**: High temperatures can trigger throttling. Use `nvidia-smi --query-gpu=temperature.gpu --format=csv` to check.

## Extending the Benchmark

- To measure sustained throughput over multiple generations, modify the script to call `llm.generate` in a loop and average the time per token.
- To test different sparsity settings, adjust the `tau` and `K` values in `quant_config.json` and reload the model.
- For multi‑GPU comparisons, unset `CUDA_VISIBLE_DEVICES` or set it to expose additional GPUs.

## Safety Notes

- The benchmark script does **not** save or transmit any data; it only reads the local model file and writes temporary Python objects.
- If you encounter an out‑of‑memory (OOM) error, reduce the batch size or length and rerun.
- Ensure you have sufficient swap space if you plan to test near‑capacity VRAM usage, though performance will degrade significantly.

## Troubleshooting

- **`llama_cpp` not installed**: Install with `python3 -m pip install --user --break-system-packages llama-cpp-python`.
- **Model not found**: Verify `MODEL_PATH` points to a valid `.gguf` file or place the model in `./models/`.
- **`nvidia-smi` permission issues**: Ensure your user is in the `video` group or run with appropriate privileges.
- **BeeLLama backend mismatch**: If you prefer using the `llama-server` binary, adjust the script to launch it as a subprocess and measure via its HTTP API.

--- 

*Benchmark results are highly dependent on the specific hardware, driver version, and runtime conditions. Use these numbers as a reference for relative comparisons rather than absolute performance guarantees.*