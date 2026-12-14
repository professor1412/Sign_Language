"""Resolve both released nested and extracted flat frame layouts."""
import re
from pathlib import Path


def resolve_frames(root, split, clip_id):
    base = Path(root).resolve() / "features" / "fullFrame-210x260px" / split / clip_id
    candidates = [p for p in (base, base / "1") if p.is_dir() and next(p.glob("*.png"), None)]
    if len(candidates) != 1:
        raise ValueError(f"Missing or ambiguous frame layout: {base}")
    folder = candidates[0].resolve()
    if not folder.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Frame path escapes dataset: {folder}")
    frames = sorted(folder.glob("*.png"), key=lambda p: int(re.search(r"(\d+)\.png$", p.name).group(1)) if re.search(r"(\d+)\.png$", p.name) else -1)
    numbers = []
    for p in frames:
        match = re.fullmatch(r"images(\d+)\.png", p.name)
        if not match:
            raise ValueError(f"Unexpected frame name: {p}")
        numbers.append(int(match.group(1)))
        if p.stat().st_size == 0:
            raise ValueError(f"Empty frame: {p}")
    if numbers != list(range(1, len(frames) + 1)):
        raise ValueError(f"Missing or duplicated frame indices: {folder}")
    return folder, frames
