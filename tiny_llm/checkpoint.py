import dataclasses

import torch

from .model import GPT, Config
from .tokenizer import Tokenizer


def pick_device(name=None):
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def save(path, model, tokenizer):
    torch.save({"config": dataclasses.asdict(model.cfg), "tokenizer": tokenizer.to_json(),
                "weights": model.state_dict()}, path)


def load(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**data["config"]))
    model.load_state_dict(data["weights"])
    return model.to(device).eval(), Tokenizer.from_json(data["tokenizer"])
