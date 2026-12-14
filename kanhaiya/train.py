"""Fine-tune the released CorrNet with all 19 QCFS sites in one run."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from corrnet.data import read_clip, records, vocabulary, training_batch
from corrnet.model import load_released, teacher_loss
from corrnet.qcfs import calibrate, clip_values, convert
from corrnet.report import report
from corrnet.score import evaluate, Official

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
UPSTREAM = PROJECT / "external/corrnet/upstream"
RELEASE = PROJECT / "artifacts/pretrained/corrnet"


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", type=Path, default=PROJECT / "phoenix-2014-T.v3/PHOENIX-2014-T-release-v3/PHOENIX-2014-T",
                   help="PHOENIX-2014-T directory containing features and annotations")
    p.add_argument("--checkpoint", type=Path, default=RELEASE / "phoenix2014t.pt")
    p.add_argument("--vocab", type=Path, help="Released vocabulary.json or original gloss_dict.npy")
    p.add_argument("--upstream", type=Path, default=UPSTREAM, help="Existing CorrNet for optional official scorer")
    p.add_argument("--official", action="store_true", help="Beam 10 and sclite on Linux/WSL")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cudnn", action=argparse.BooleanOptionalAction, default=os.name != "nt",
                   help="Use cuDNN (disabled on Windows due to shutdown hangs)")
    p.add_argument("--steps", type=int, default=4, help="QCFS quantization steps")
    p.add_argument("--calibration", type=int, default=16, help="Training clips for clip calibration")
    p.add_argument("--epochs", type=int, default=40, help="Total epochs for joint QCFS fine-tuning")
    p.add_argument("--batch-size", type=int, default=2, choices=(1, 2), help="Training videos per update")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Mixed precision on CUDA")
    p.add_argument("--kd-weight", type=float, default=0.0, help="Extra frozen teacher weight, 0 uses original VAC losses only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="Four train clips and two dev clips, one epoch total")
    p.add_argument("--run", help="New folder name inside kanhaiya/runs")
    p.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    a = p.parse_args()
    if min(a.steps, a.calibration, a.epochs, a.batch_size) < 1 or a.lr <= 0 or a.kd_weight < 0:
        p.error("Use positive counts and learning rates, and nonnegative KD weight")
    if a.smoke:
        if a.official:
            p.error("Official scoring requires the full dev split. Omit --official for smoke checks.")
        a.calibration = a.epochs = 1
    a.run = a.run or ("smoke-joint" if a.smoke else "qcfs-joint")
    if not a.run.replace("-", "").replace("_", "").isalnum():
        p.error("Use letters, numbers, hyphens or underscores for --run")
    a.upstream = a.upstream.resolve()
    if not a.vocab:
        a.vocab = RELEASE / "vocabulary.json"
        if not a.vocab.is_file():
            a.vocab = a.upstream / "preprocess/phoenix2014-T/gloss_dict.npy"
    for path in [a.checkpoint, a.vocab, a.data / "features/fullFrame-210x260px"]:
        if not path.exists():
            p.error(f"Missing {path}. See README for --data, --vocab and --checkpoint.")
    return a


def save(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        temp.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    else:
        torch.save(obj, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def train_epoch(model, teacher, optimizer, scaler, rows, args, epoch):
    model.train()
    seed = args.seed + epoch
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    order = rows.copy()
    random.shuffle(order)
    total = updates = 0
    skipped = []
    size = args.batch_size
    for i in range(0, len(order) - size + 1, size):
        group = order[i:i + size]
        batch = training_batch(args.data, group, args.device)
        if batch is None:
            print(f"Skipped batch {i // size + 1} due to incompatible CTC lengths", flush=True)
            skipped.extend(name for name, _ in group)
            continue
        video, lengths, labels, label_lengths = batch
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=scaler.is_enabled()):
            if teacher is not None:
                with torch.no_grad():
                    reference = teacher(video, lengths)
            outputs = model(video, lengths)
            loss = model.criterion_calculation(outputs, labels, label_lengths)
            if teacher is not None:
                loss = loss + args.kd_weight * teacher_loss(outputs, reference)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid loss at batch {i // size + 1}. Try --no-amp.")
        scaler.scale(loss).backward()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            print(f"Skipped batch {i // size + 1} due to AMP overflow. Scale reduced to {scaler.get_scale()}", flush=True)
            skipped.extend(name for name, _ in group)
            continue
        total += loss.detach().item()
        updates += 1
        if updates % 25 == 0 or i + size == len(order):
            print(f"train {i + size}/{len(order)} mean loss {total/updates:.4f}", flush=True)
    if not updates:
        raise RuntimeError("No valid optimizer updates. Check CTC lengths or try --no-amp.")
    return dict(loss=total / updates, updates=updates, skipped=skipped)


def run(model, teacher, train, dev, args, official, root):
    last, best = root / "last.pt", root / "best.pt"
    limits = None
    if not last.exists():
        sample = random.Random(args.seed).sample(train, min(len(train), args.calibration))
        videos = (read_clip(args.data, "train", row, args.device) for row in sample)
        limits = calibrate(model, videos, args.seed)
        save(root / "initial_clips.json", limits)
    convert(model, args.steps, limits)
    print(f"19 QCFS sites ready before training. Total epochs: {args.epochs}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 35], gamma=0.2)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device.startswith("cuda"),
                                  init_scale=1.0)
    if last.exists():
        state = load(last)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        del state
    else:
        before = evaluate(model, dev, args, official, root / "dev_0")
        history = [{"epoch": 0, "dev_wer": before}]
        print(f"QCFS before fine-tuning: dev WER {before:.2f}%", flush=True)
        save(root / "history.json", history)

    for epoch in range(len(history), args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        t0 = time.monotonic()
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(args.device)
        row = train_epoch(model, teacher, optimizer, scaler, train, args, epoch)
        row["lr"] = optimizer.param_groups[0]["lr"]
        scheduler.step()
        clips = clip_values(model)
        if not all(math.isfinite(v) and v > 0 for v in clips.values()):
            raise FloatingPointError("Invalid learned QCFS limit")
        wer = evaluate(model, dev, args, official, root / f"dev_{epoch}")
        row.update(epoch=epoch, dev_wer=wer, seconds=time.monotonic() - t0, clips=clips)
        if args.device.startswith("cuda"):
            row["peak_gpu_mb"] = torch.cuda.max_memory_allocated(args.device) / 2**20
        history.append(row)
        weights = dict(steps=args.steps, epoch=epoch, dev_wer=wer, model_state_dict=model.state_dict())
        if epoch == 1 or wer < min(item["dev_wer"] for item in history[1:-1]):
            save(best, weights)
        save(last, dict(**weights, history=history, optimizer_state_dict=optimizer.state_dict(),
                        scheduler_state_dict=scheduler.state_dict(), scaler=scaler.state_dict()))
        save(root / "history.json", history)
        report(root, history, args.smoke, len(dev), "beam10_sclite" if official else "greedy_raw_gloss")
        print(f"Epoch {epoch}: dev WER {wer:.2f}%", flush=True)
    print(f"QCFS complete. Best trained model: {best}", flush=True)


def main():
    args = arguments()
    torch.backends.cudnn.enabled = args.cudnn
    torch.manual_seed(args.seed)
    words = vocabulary(args.vocab)
    train, dev = [records(args.data, s, words) for s in ("train", "dev")]
    if args.smoke:
        train, dev = train[:4], dev[:2]
    official = Official(args.upstream, words) if args.official else None
    metric = "beam10_sclite" if official else "greedy_raw_gloss"
    print(f"Device {args.device}, train {len(train)}, dev {len(dev)}, metric {metric}", flush=True)
    config = {k: str(v) for k, v in vars(args).items() if k != "resume"}
    config["weights_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    root = HERE / "runs" / args.run
    info = root / "config.json"
    if args.resume:
        if not info.exists() or json.loads(info.read_text(encoding="utf-8")) != config:
            raise SystemExit("Resume requires the same --run name, inputs and settings.")
    elif root.exists():
        raise SystemExit("Run exists. Use --resume or a fresh --run name.")
    model = load_released(args.checkpoint, len(words)).to(args.device)
    teacher = None
    if args.kd_weight > 0:
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        teacher.temporal_model.rnn.flatten_parameters()
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
        save(info, config)
    run(model, teacher, train, dev, args, official, root)


if __name__ == "__main__":
    main()
