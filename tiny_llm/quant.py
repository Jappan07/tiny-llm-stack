"""Int8 weight quantisation.

Each output row of a weight matrix gets one scale, and its values are rounded
to 8 bits. Weights are turned back into floats when used, so this saves memory
and costs some speed. Making it faster would need int8 kernels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        w = linear.weight.detach()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
        self.register_buffer("weight", (w / scale).round().to(torch.int8))
        self.register_buffer("scale", scale)

    def forward(self, x):
        return F.linear(x, self.weight.to(self.scale.dtype) * self.scale)


def quantize(model):
    """Replace every Linear layer in place. The shared embedding stays float."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, Int8Linear(child))
    return model


def weight_bytes(model):
    tensors = list(model.parameters()) + [
        b for n, b in model.named_buffers() if not n.endswith(("cos", "sin"))
    ]
    return sum(t.numel() * t.element_size() for t in tensors)
