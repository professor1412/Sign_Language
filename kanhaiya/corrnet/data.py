"""Read existing PHOENIX-2014-T files in place. No feature cache required."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .frame_reader import resolve_frames
from .augment import RandomCrop, RandomHorizontalFlip, ToTensor, TemporalRescale, CenterCrop


VOCAB_HASH = "7c336bd239e36216b1f7eb856567c84ca15acbf589ce627a772e7f7c766d222a"
NPY_HASH = "5f85a420ade0baed106369866e563b338580095de89a82d3e374bcd44f98d151"


def vocabulary(path):
    if path.suffix == ".npy":
        # Only the known upstream file is accepted because NumPy needs pickle.
        if hashlib.sha256(path.read_bytes()).hexdigest() != NPY_HASH:
            raise ValueError("Unknown gloss_dict.npy. Supply the released vocabulary.json.")
        entries = np.load(path, allow_pickle=True).item()
        words = ["<blank>"] + [k for k in sorted(entries, key=lambda k: entries[k][0])]
    else:
        words = json.loads(path.read_text(encoding="utf-8"))["id_to_gloss"]
    if hashlib.sha256("\n".join(words).encode()).hexdigest() != VOCAB_HASH:
        raise ValueError("Expected the 1,116-entry PHOENIX-2014-T CorrNet vocabulary")
    return words


def records(root, split, words):
    ids = {word: i for i, word in enumerate(words)}
    csv_path = root / "annotations" / "manual" / f"PHOENIX-2014-T.{split}.corpus.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [(r["name"], [ids[word] for word in r["orth"].split()])
                for r in csv.DictReader(stream, delimiter="|")]
    if not rows or any(not labels or 0 in labels for _, labels in rows):
        raise ValueError(f"Missing or invalid labels in {csv_path}")
    return rows


def ctc_steps(labels):
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def read_frames(root, split, name):
    _, paths = resolve_frames(Path(root), split, name)
    frames = []
    for path in paths:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return frames


def pad(raw, steps):
    right = 4 * steps + 6 - len(raw)
    padded = torch.cat((raw[:1].expand(6, -1, -1, -1), raw,
                        raw[-1:].expand(right, -1, -1, -1)))
    return padded


def read_clip(root, split, row, device):
    frames = read_frames(root, split, row[0])
    raw = ToTensor()(CenterCrop(224)(frames))
    return pad(raw, (len(raw) + 3) // 4).to(device, dtype=torch.float32).div_(127.5).sub_(1)


def training_batch(root, rows, device):
    # Same crop, flip, temporal resampling, length sorting and padding as BaseFeeder.
    batch = []
    for name, labels in rows:
        frames = RandomCrop(224)(read_frames(root, "train", name))
        raw = ToTensor()(RandomHorizontalFlip(0.5)(frames))
        raw = TemporalRescale(0.2, 1)(raw)
        if (len(raw) + 3) // 4 < ctc_steps(labels):
            return None
        batch.append((raw, labels))
    batch.sort(key=lambda item: len(item[0]), reverse=True)
    steps = [(len(raw) + 3) // 4 for raw, _ in batch]
    lengths = torch.tensor([4 * n + 12 for n in steps])
    video = torch.stack([pad(raw, steps[0]) for raw, _ in batch])
    labels = torch.tensor([label for _, sequence in batch for label in sequence])
    target_lengths = torch.tensor([len(sequence) for _, sequence in batch])
    return video.to(device, dtype=torch.float32).div_(127.5).sub_(1), lengths, labels, target_lengths
