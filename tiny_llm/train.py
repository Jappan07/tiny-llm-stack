"""Train the model: python -m tiny_llm.train"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checkpoint
from .data import load_files
from .model import GPT, Config
from .tokenizer import Tokenizer


def to_tensor(tokenizer, files):
    ids = []
    for text in files:
        ids += tokenizer.encode(text) + [tokenizer.eot]
    return torch.tensor(ids)


def batch(data, size, length, device, gen):
    starts = torch.randint(len(data) - length - 1, (size,), generator=gen)
    rows = data[starts[:, None] + torch.arange(length + 1)].to(device)
    return rows[:, :-1], rows[:, 1:]


def loss_of(model, x, y):
    return F.cross_entropy(model(x).float().flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, data, device, batches=20, size=32):
    """Mean loss over the same evenly spaced windows every time."""
    was_training = model.training
    model.eval()
    length = model.cfg.max_len
    starts = torch.linspace(0, len(data) - length - 2, batches * size).long()
    total = 0.0
    for part in starts.split(size):
        rows = data[part[:, None] + torch.arange(length + 1)].to(device)
        total += loss_of(model, rows[:, :-1], rows[:, 1:]).item() * len(part)
    model.train(was_training)
    return total / len(starts)


def learning_rate(step, steps, peak, warmup=100):
    if step < warmup:
        return peak * (step + 1) / warmup
    done = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * done)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--device")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/model.pt"))
    ap.add_argument("--log", type=Path, default=Path("results/train.json"))
    args = ap.parse_args()
    device = checkpoint.pick_device(args.device)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    train_files, val_files = load_files()
    tok = Tokenizer.train(train_files, args.vocab)
    train, val = to_tensor(tok, train_files), to_tensor(tok, val_files)
    chars = sum(map(len, train_files))
    model = GPT(Config(vocab_size=tok.vocab_size)).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"{len(train_files)} train files, {len(val_files)} held out; "
          f"{len(train):,} train tokens ({chars / len(train):.2f} chars each); "
          f"{params:,} parameters on {device}", flush=True)

    # Weight decay on matrices only, not on the normalisation scales.
    groups = [{"params": [p for p in model.parameters() if p.dim() == 2], "weight_decay": 0.1},
              {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history, best, start = [], float("inf"), time.time()
    model.train()
    for step in range(args.steps + 1):
        if step % 200 == 0 or step == args.steps:
            point = {"step": step, "train_loss": evaluate(model, train, device),
                     "held_out_loss": evaluate(model, val, device),
                     "seconds": round(time.time() - start)}
            history.append(point)
            print(point, flush=True)
            if point["held_out_loss"] < best:
                best = point["held_out_loss"]
                checkpoint.save(args.out, model, tok)
        if step == args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = learning_rate(step, args.steps, args.lr)
        loss = loss_of(model, *batch(train, args.batch, model.cfg.max_len, device, gen))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps({
        "device": device, "torch": torch.__version__, "parameters": params,
        "train_files": len(train_files), "held_out_files": len(val_files),
        "train_tokens": len(train), "held_out_tokens": len(val),
        "vocab": tok.vocab_size, "batch": args.batch, "best_held_out_loss": best,
        "history": history}, indent=2) + "\n")


if __name__ == "__main__":
    main()
