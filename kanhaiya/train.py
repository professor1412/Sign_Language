"""Run the ReLU control, backbone QCFS and temporal QCFS, in that order."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from corrnet.data import read_clip, records, vocabulary
from corrnet.model import load_released, losses
from corrnet.qcfs import calibrate, clip_values, replace
from corrnet.report import report
from corrnet.score import evaluate, Official

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
UPSTREAM = PROJECT / "external/corrnet/upstream"
RELEASE = PROJECT / "artifacts/pretrained/corrnet"
STAGES = ("control", "backbone", "temporal")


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
    p.add_argument("--epochs", type=int, default=5, help="Epochs per QCFS stage")
    p.add_argument("--control-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip-lr", type=float, default=1e-3)
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Four train clips and two dev clips, one epoch per stage")
    p.add_argument("--run", help="New folder name inside kanhaiya/runs")
    p.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    a = p.parse_args()
    if min(a.steps, a.calibration, a.epochs, a.control_epochs) < 1 or min(a.lr, a.clip_lr) <= 0 or a.kd_weight < 0:
        p.error("Use positive counts and learning rates, and nonnegative KD weight")
    if a.smoke:
        if a.official:
            p.error("Official scoring requires the full dev split. Omit --official for smoke checks.")
        a.calibration = a.epochs = a.control_epochs = 1
    a.run = a.run or ("smoke" if a.smoke else "qcfs")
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


def train_epoch(student, teacher, optimizer, rows, args, seed):
    student.train()
    torch.manual_seed(seed)
    order = rows.copy()
    random.Random(seed).shuffle(order)
    totals = {}
    skipped = []
    count = 0
    for i, row in enumerate(order, 1):
        video = read_clip(args.data, "train", row, args.device)
        if video is None:
            skipped.append(row[0])
            print(f"Skipping CTC-incompatible train clip {row[0]}", flush=True)
            continue
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            reference, _ = teacher(video)
        loss, parts = losses(student(video), reference, torch.tensor(row[1]), args.kd_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid loss for {row[0]}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        for name, value in dict(parts, loss=loss).items():
            totals[name] = totals.get(name, 0.0) + value.detach().item()
        count += 1
        if i % 25 == 0 or i == len(order):
            print(f"train {i}/{len(order)} mean loss {totals['loss']/count:.4f}", flush=True)
    if not count:
        raise RuntimeError("No valid CTC training examples")
    return {**{name: value / count for name, value in totals.items()},
            "trained": count, "skipped": skipped}


def calibration_videos(rows, args):
    order = rows.copy()
    random.Random(args.seed).shuffle(order)
    count = 0
    for row in order:
        video = read_clip(args.data, "train", row, args.device)
        if video is not None:
            yield video
            count += 1
            if count >= args.calibration:
                break


def run_stage(stage, student, teacher, train, dev, args, official, root):
    folder = root / stage
    folder.mkdir(exist_ok=True)
    last, best = folder / "last.pt", folder / "best.pt"
    epochs = args.control_epochs if stage == "control" else args.epochs
    print(f"Starting {stage}", flush=True)
    if stage != "control":
        limits = None
        if not last.exists():
            limits = calibrate(student, stage, calibration_videos(train, args), args.seed)
            save(folder / "initial_clips.json", limits)
        replace(student, stage, args.steps, limits)

    common, clips = [], []
    for name, parameter in student.named_parameters():
        (clips if name.endswith("log_clip") else common).append(parameter)
    optimizer = torch.optim.Adam([{"params": common}, {"params": clips, "lr": args.clip_lr}],
                                 lr=args.lr, foreach=False)
    if last.exists():
        state = load(last)
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        save(folder / "history.json", history)
        del state
    else:
        before = evaluate(student, dev, args, official, folder / "dev_0")
        history = [{"epoch": 0, "dev_wer": before}]
        print(f"{stage} before training: dev WER {before:.2f}%", flush=True)
        save(folder / "history.json", history)

    for epoch in range(len(history), epochs + 1):
        print(f"{stage} epoch {epoch}/{epochs}", flush=True)
        t0 = time.monotonic()
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(args.device)
        row = train_epoch(student, teacher, optimizer, train, args, args.seed + epoch)
        limits = clip_values(student)
        if not all(math.isfinite(v) and v > 0 for v in limits.values()):
            raise FloatingPointError("Invalid learned QCFS limit")
        wer = evaluate(student, dev, args, official, folder / f"dev_{epoch}")
        row.update(epoch=epoch, dev_wer=wer, seconds=time.monotonic() - t0, clips=limits)
        if args.device.startswith("cuda"):
            row["peak_gpu_mb"] = torch.cuda.max_memory_allocated(args.device) / 2**20
        history.append(row)
        if wer == min(item["dev_wer"] for item in history[1:]):
            save(best, {"stage": stage, "steps": args.steps, "epoch": epoch,
                        "dev_wer": wer, "model": student.state_dict()})
        save(last, {"history": history, "optimizer": optimizer.state_dict(),
                    "model": student.state_dict()})
        save(folder / "history.json", history)
        print(f"{stage} epoch {epoch}: dev WER {wer:.2f}%", flush=True)

    selected = load(best)
    student.load_state_dict(selected.pop("model"))
    student.eval()
    selected["before_wer"] = history[0]["dev_wer"]
    return selected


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
    teacher = load_released(args.checkpoint, len(words)).to(args.device).requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    student.temporal_model.rnn.flatten_parameters()
    probe = next(calibration_videos(train, args))
    with torch.no_grad():
        torch.testing.assert_close(student(probe)[0], teacher(probe)[0])
    del probe
    print("Original teacher/student scores match.", flush=True)
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
        save(info, config)

    summary = {"metric": metric, "smoke": args.smoke, "dev_clips": len(dev)}
    for stage in STAGES:
        if stage == "backbone":
            # The control is a separate experiment. Start QCFS from released weights.
            student.load_state_dict(teacher.state_dict())
        summary[stage] = run_stage(stage, student, teacher, train, dev, args, official, root)
        save(root / "comparison.json", summary)
        report(root, summary)
    print(f"QCFS complete. Best trained model: {root / 'temporal/best.pt'}", flush=True)


if __name__ == "__main__":
    main()
