"""Portable greedy WER and optional official CorrNet beam-10/sclite scoring."""
import itertools
import re
import subprocess
import sys

import torch

from .data import read_clip


def distance(ref, predicted):
    prev = list(range(len(predicted) + 1))
    for i, truth in enumerate(ref, 1):
        row = [i]
        for j, hyp in enumerate(predicted, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (truth != hyp)))
        prev = row
    return prev[-1]


def greedy(scores):
    return [i for i, _ in itertools.groupby(scores[:, 0].argmax(-1).tolist()) if i]


class Official:
    """Use an existing Linux/WSL CorrNet installation. All writes stay in the run."""
    def __init__(self, upstream, words):
        from ctcdecode import CTCBeamDecoder
        self.words = words
        self.tools = upstream / "evaluation/slr_eval"
        self.stm = self.tools / "phoenix2014-T-groundtruth-dev.stm"
        self.sclite = upstream / "software/sclite"
        for path in (self.stm, self.sclite, self.tools / "mergectmstm.py",
                     self.tools / "preprocess.sh"):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.decoder = CTCBeamDecoder([chr(20000 + i) for i in range(len(words))],
                                      beam_width=10, blank_id=0, num_processes=1)

    def decode(self, scores):
        beams, _, _, lengths = self.decoder.decode(scores.transpose(0, 1).softmax(-1).cpu())
        best = beams[0, 0, :int(lengths[0, 0])].tolist()
        return [i for i, _ in itertools.groupby(best)]

    def score(self, predictions, folder):
        folder.mkdir(parents=True, exist_ok=True)
        refs = self.stm.read_text(encoding="utf-8").splitlines()
        if set(predictions) != {line.split()[0] for line in refs}:
            raise ValueError("Official scoring requires the complete dev split")
        (folder / "ref.stm").write_text("\n".join(sorted(refs)) + "\n", encoding="utf-8")
        with (folder / "pred.ctm").open("w", encoding="utf-8") as stream:
            for name, ids in predictions.items():
                for i, idx in enumerate(ids):
                    stream.write(f"{name} 1 {i/100:.2f} {(i+1)/100:.2f} {self.words[idx]}\n")
        subprocess.run(["bash", self.tools / "preprocess.sh", "pred.ctm", "tmp.ctm",
                        "hyp.ctm"], cwd=folder, check=True)
        subprocess.run([sys.executable, self.tools / "mergectmstm.py", "hyp.ctm",
                        "ref.stm"], cwd=folder, check=True)
        result = subprocess.run([self.sclite, "-h", "hyp.ctm", "ctm", "-r", "ref.stm",
                                 "stm", "-f", "0", "-o", "dtl", "stdout"],
                                cwd=folder, check=True, text=True, capture_output=True)
        (folder / "score.txt").write_text(result.stdout, encoding="utf-8")
        match = re.search(r"Percent Total Error\s*=\s*([\d.]+)%", result.stdout)
        if not match:
            raise RuntimeError(f"Cannot parse sclite report in {folder}")
        return float(match[1])


@torch.no_grad()
def evaluate(model, dev, args, official, folder):
    model.eval()
    predictions = {}
    errors = total = 0
    for i, row in enumerate(dev, 1):
        video = read_clip(args.data, "dev", row, args.device)
        scores = model(video)["sequence_logits"]
        if not torch.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite dev scores for {row[0]}")
        if official:
            predictions[row[0]] = official.decode(scores)
        else:
            errors += distance(row[1], greedy(scores))
            total += len(row[1])
        if i % 50 == 0:
            print(f"dev {i}/{len(dev)}", flush=True)
    return official.score(predictions, folder) if official else 100 * errors / total
