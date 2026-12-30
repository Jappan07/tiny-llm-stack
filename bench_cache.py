"""When does the KV cache pay off? python bench_cache.py

Times the model call for one new token, with and without the cache, at
different text lengths. Speed does not depend on the weights being trained,
so both models here use random ones.
"""

import json
import statistics
import time
from pathlib import Path

import torch

from tiny_llm.checkpoint import pick_device
from tiny_llm.model import GPT, Config, KVCache

LENGTHS = (32, 64, 128, 256)
MODELS = {"small": Config(), "large": Config(layers=12, heads=12, dim=768)}


def milliseconds(call, repeats):
    for _ in range(5):  # warm up
        call()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call().cpu()  # wait for the GPU to finish
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 2)


@torch.inference_mode()
def measure(cfg, device, repeats):
    model = GPT(cfg).to(device).eval()
    cache = KVCache(cfg, 1, device, torch.float32)
    slot, rows = torch.tensor([0], device=device), []
    for n in LENGTHS:
        ids = torch.randint(0, cfg.vocab_size, (1, n), device=device)
        end = torch.tensor([n - 1], device=device)
        rows.append({
            "length": n,
            "no_cache_ms": milliseconds(lambda: model(ids, last=end), repeats),
            "cache_ms": milliseconds(lambda: model(ids[:, :1], cache, slot, end[None], n), repeats)})
    return {"parameters": sum(p.numel() for p in model.parameters()), "steps": rows}


def main():
    torch.manual_seed(0)
    results = {}
    for device in dict.fromkeys([pick_device(), "cpu"]):
        for name, cfg in MODELS.items():
            if name == "large" and device == "cpu":
                continue  # slow, and the small model already shows the effect
            results[f"{name} on {device}"] = r = measure(cfg, device, 60 if name == "small" else 20)
            print(f"{name} on {device} ({r['parameters']:,} parameters)")
            for s in r["steps"]:
                print(f"  {s['length']:>3} tokens: {s['no_cache_ms']:6.2f} ms without cache, "
                      f"{s['cache_ms']:6.2f} ms with, {s['no_cache_ms'] / s['cache_ms']:.1f}x")
    Path("results/bench_cache.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
