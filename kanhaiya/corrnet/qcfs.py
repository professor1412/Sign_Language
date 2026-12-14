"""Quantization clip-floor-shift, Bu et al., ICLR 2022, equations 15–17."""
import math

import torch
from torch import nn


class QCFS(nn.Module):
    def __init__(self, steps=4, initial_clip=1.0):
        super().__init__()
        if steps < 1 or initial_clip <= 0 or not math.isfinite(initial_clip):
            raise ValueError("QCFS needs positive steps and a finite positive clip")
        self.steps = steps
        self.log_clip = nn.Parameter(torch.tensor(math.log(initial_clip)))

    def forward(self, x):
        limit = self.log_clip.exp()
        shifted = (x / limit * self.steps + 0.5).clamp(0, self.steps)
        # Straight-through floor. Clamping first keeps saturation gradients zero.
        discrete = shifted + (shifted.floor() - shifted).detach()
        return discrete * (limit / self.steps)


def sites(model, stage):
    if stage == "backbone":
        return model.conv2d
    if stage == "temporal":
        return model.conv1d.temporal_conv
    raise ValueError(stage)


def replace(model, stage, steps, limits=None):
    root = sites(model, stage)
    targets = [(name, m) for name, m in root.named_modules() if isinstance(m, nn.ReLU)]
    if len(targets) != {"backbone": 17, "temporal": 2}[stage]:
        raise RuntimeError(f"Unexpected ReLU count in {stage}: {len(targets)}")
    for name, _ in targets:
        parent, _, key = name.rpartition(".")
        layer = QCFS(steps, limits[name] if limits is not None else 1.0)
        setattr(root.get_submodule(parent), key, layer.to(next(model.parameters()).device))


@torch.no_grad()
def calibrate(model, stage, videos, seed):
    """Sample a bounded number of post-ReLU values per site and training clip."""
    model.eval()
    samples = {}
    hooks = []
    rng = torch.Generator().manual_seed(seed)

    def collect(name):
        def hook(module, inputs, output):
            flat = output.flatten()
            idx = torch.randint(flat.numel(), (8192,), generator=rng)
            samples.setdefault(name, []).append(flat[idx.to(flat.device)].float().cpu())
        return hook

    try:
        for name, layer in sites(model, stage).named_modules():
            if isinstance(layer, nn.ReLU):
                hooks.append(layer.register_forward_hook(collect(name)))
        for video in videos:
            model(video)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: max(float(torch.quantile(torch.cat(values), 0.999)), 1e-4)
            for name, values in samples.items()}


def clip_values(model):
    return {name: float(layer.log_clip.detach().exp())
            for name, layer in model.named_modules() if isinstance(layer, QCFS)}
