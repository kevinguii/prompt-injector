"""
Phase 4: GPU Latency Benchmark
================================
Benchmarks inference latency across input lengths and batch sizes.
Usage: run on Vast.ai RTX 5080 (or any machine with the model):

Output: prints a table + saves JSON with all measurements.
"""

import argparse
import json
import time
import platform
from pathlib import Path

import numpy as np


def get_system_info() -> dict:
    """Collect system/GPU information."""
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "device": "cpu",
        "gpu_name": "N/A",
        "vram_gb": 0,
    }
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1)
            info["cuda_version"] = torch.version.cuda
            info["torch_version"] = torch.__version__
    except ImportError:
        pass
    return info


def benchmark_pytorch(model_path: str, max_seq_len: int, n_warmup: int, n_runs: int):
    """Benchmark PyTorch inference at various input lengths and batch sizes."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    # ── Latency vs input length (batch=1) ──
    length_tests = {
        "50_tok": "What is the capital of France?",
        "200_tok": "Explain the concept of machine learning and its applications. " * 8,
        "500_tok": "Write about the history of artificial intelligence research. " * 25,
        "1000_tok": "Discuss the implications of large language models. " * 55,
        "2000_tok": "Analyze the impact of transformer architectures on NLP. " * 110,
    }

    print(f"\n{'Input':>12} {'Tokens':>8} {'Mean':>10} {'P50':>10} {'P95':>10} {'P99':>10}")
    print("-" * 65)

    length_results = {}
    for name, text in length_tests.items():
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True,
            padding="max_length", max_length=max_seq_len,
        ).to(device)
        actual_tokens = int((inputs["attention_mask"][0] == 1).sum())

        # Warmup
        with torch.no_grad():
            for _ in range(n_warmup):
                model(**inputs)
        if device == "cuda":
            torch.cuda.synchronize()

        # Measure
        times = []
        for _ in range(n_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(**inputs)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

        r = {
            "actual_tokens": actual_tokens,
            "mean_ms": round(np.mean(times), 2),
            "p50_ms": round(np.percentile(times, 50), 2),
            "p95_ms": round(np.percentile(times, 95), 2),
            "p99_ms": round(np.percentile(times, 99), 2),
        }
        length_results[name] = r
        print(f"{name:>12} {r['actual_tokens']:>8} "
              f"{r['mean_ms']:>9.1f}ms {r['p50_ms']:>9.1f}ms "
              f"{r['p95_ms']:>9.1f}ms {r['p99_ms']:>9.1f}ms")

    # ── Throughput vs batch size (at 2K tokens) ──
    print(f"\n{'Batch':>8} {'Total ms':>10} {'Per-item':>10} {'QPS':>10}")
    print("-" * 45)

    batch_results = {}
    for bs in [1, 4, 8, 16, 32]:
        texts = ["Analyze the impact of transformer architectures on NLP. " * 110] * bs
        try:
            inputs = tokenizer(
                texts, return_tensors="pt", truncation=True,
                padding="max_length", max_length=max_seq_len,
            ).to(device)

            with torch.no_grad():
                for _ in range(n_warmup):
                    model(**inputs)
            if device == "cuda":
                torch.cuda.synchronize()

            times = []
            for _ in range(max(n_runs // 4, 10)):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    model(**inputs)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000)

            mean = np.mean(times)
            per_item = mean / bs
            qps = 1000.0 / per_item
            batch_results[f"batch_{bs}"] = {
                "total_ms": round(mean, 2),
                "per_item_ms": round(per_item, 2),
                "qps": round(qps, 1),
            }
            print(f"{bs:>8} {mean:>9.1f}ms {per_item:>9.1f}ms {qps:>9.1f}")

        except RuntimeError as e:
            batch_results[f"batch_{bs}"] = {"error": "OOM"}
            print(f"{bs:>8} {'OOM':>10}")

    return {"by_length": length_results, "by_batch": batch_results}


def main():
    parser = argparse.ArgumentParser(description="Benchmark inference latency")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    sys_info = get_system_info()
    print("=" * 65)
    print(f"LATENCY BENCHMARK — {sys_info['gpu_name']}")
    print(f"VRAM: {sys_info['vram_gb']} GB | Device: {sys_info['device']}")
    print(f"Max seq len: {args.max_seq_len} | Warmup: {args.warmup} | Runs: {args.runs}")
    print("=" * 65)

    results = benchmark_pytorch(args.model_path, args.max_seq_len, args.warmup, args.runs)

    # ── Does it meet the <1-2s requirement? ──
    lat_2k = results["by_length"].get("2000_tok", {}).get("p95_ms", 0)
    print(f"\n{'='*65}")
    print(f"VERDICT: 2K-token P95 latency = {lat_2k:.1f}ms")
    if lat_2k < 2000:
        headroom = 2000 / lat_2k if lat_2k > 0 else float("inf")
        print(f"  ✓ PASSES <2s requirement ({headroom:.0f}× headroom)")
    else:
        print(f"  ✗ FAILS <2s requirement")
    print(f"{'='*65}")

    # Save
    output = {
        "system": sys_info,
        "config": {
            "max_seq_len": args.max_seq_len,
            "warmup": args.warmup,
            "runs": args.runs,
        },
        "results": results,
    }
    fname = args.output or f"benchmark_{sys_info['gpu_name'].replace(' ', '_')}.json"
    with open(fname, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {fname}")


if __name__ == "__main__":
    main()
