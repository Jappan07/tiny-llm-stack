"""Measure speed, latency and size: python bench.py

Every setup gets the same requests: prompts of 16 to 96 tokens taken from files
the model never saw, asking for 16 to 128 tokens each. End of text is ignored,
so every setup produces exactly the same number of tokens.
"""

import argparse
import json
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch

from tiny_llm import checkpoint
from tiny_llm.data import load_files
from tiny_llm.engine import PAD, Engine, Request
from tiny_llm.quant import quantize, weight_bytes
from tiny_llm.train import evaluate, to_tensor

IGNORE = -1  # no token has this id


def workload(data, n):
    rng = random.Random(0)
    jobs = []
    for _ in range(n):
        start, length = rng.randrange(len(data) - 100), rng.randint(16, 96)
        jobs.append((data[start:start + length].tolist(), rng.randint(16, 128)))
    return jobs


@torch.inference_mode()
def no_cache(model, jobs):
    """Rerun the model on the whole text for every new token."""
    device, start, latency, outputs = model.embed.weight.device, time.perf_counter(), [], []
    for prompt, n in jobs:
        ids = list(prompt)
        for _ in range(n):
            length = min(model.cfg.max_len, -(-len(ids) // PAD) * PAD)
            x = torch.tensor([ids + [0] * (length - len(ids))], device=device)
            last = torch.tensor([len(ids) - 1], device=device)
            ids.append(int(model(x, last=last)[0].float().cpu().argmax()))
        latency.append(time.perf_counter() - start)
        outputs.append(ids[len(prompt):])
    return time.perf_counter() - start, latency, outputs


def with_engine(model, jobs, slots, static=False):
    engine = Engine(model, IGNORE, slots)
    start, requests = time.perf_counter(), []
    # Static batching: the next group waits until the whole group is done.
    groups = [jobs[i:i + slots] for i in range(0, len(jobs), slots)] if static else [jobs]
    for group in groups:
        requests += [engine.submit(Request(p, n)) for p, n in group]
        engine.run_until_done()
    seconds = time.perf_counter() - start
    return seconds, [r.finished - start for r in requests], [r.output for r in requests]


def chip():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model.pt"))
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device")
    ap.add_argument("--out", type=Path, default=Path("results/bench.json"))
    args = ap.parse_args()
    device = checkpoint.pick_device(args.device)
    model, tok = checkpoint.load(args.checkpoint, device)
    small, _ = checkpoint.load(args.checkpoint, device)
    quantize(small)
    held_out = to_tensor(tok, load_files()[1])
    jobs = workload(held_out, args.requests)

    # The two slow setups share the same 12 requests; the rest run all of them.
    setups = {
        "no cache, one at a time": lambda: no_cache(model, jobs[:12]),
        "KV cache, one at a time": lambda: with_engine(model, jobs[:12], 1),
        "static batching, 16 slots": lambda: with_engine(model, jobs, 16, static=True),
        "continuous batching, 4 slots": lambda: with_engine(model, jobs, 4),
        "continuous batching, 16 slots": lambda: with_engine(model, jobs, 16),
        "continuous batching, 32 slots": lambda: with_engine(model, jobs, 32),
        "continuous batching, 16 slots, int8": lambda: with_engine(small, jobs, 16),
    }
    for run in setups.values():  # warm up: the first run compiles GPU code
        run()
    runs = {name: [] for name in setups}
    for _ in range(args.repeats):  # interleaved, so drift affects all equally
        for name, run in setups.items():
            runs[name].append(run())

    rows, reference = [], runs["KV cache, one at a time"][0][2]
    for name, results in runs.items():
        outputs = results[0][2]
        speeds = [sum(map(len, r[2])) / r[0] for r in results]
        row = {"setup": name, "requests": len(outputs), "tokens": sum(map(len, outputs)),
               "tokens_per_second": round(statistics.median(speeds)),
               "slowest_run": round(min(speeds)), "fastest_run": round(max(speeds))}
        if len(outputs) == args.requests:
            waits = sorted(statistics.median(r[1][i] for r in results) for i in range(len(outputs)))
            row["median_seconds_to_finish"] = round(statistics.median(waits), 2)
        if "int8" not in name:
            row["same_output_as_one_at_a_time"] = "{}/{}".format(
                *(lambda p: (sum(a == b for a, b in p), len(p)))(list(zip(outputs, reference))))
        rows.append(row)
        print(row, flush=True)

    size = {"float32_mb": round(weight_bytes(model) / 1e6, 1),
            "int8_mb": round(weight_bytes(small) / 1e6, 1),
            "float32_held_out_loss": round(evaluate(model, held_out, device), 4),
            "int8_held_out_loss": round(evaluate(small, held_out, device), 4)}
    print(size)
    args.out.write_text(json.dumps({"chip": chip(), "device": device, "torch": torch.__version__,
                                    "repeats": args.repeats, "speed": rows, "size": size},
                                   indent=2) + "\n")


if __name__ == "__main__":
    main()
