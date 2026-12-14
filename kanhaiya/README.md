# CorrNet training through QCFS

Run from the shared project's root in your existing Python environment. All training code and generated output stay inside `kanhaiya/`. The original CorrNet source, frames, annotations and pretrained weights remain in place. Training stops after temporal QCFS.

## Copy only this folder from GitHub

Use this once in an existing Git working tree where `kanhaiya/` does not yet exist. The second command writes just this folder into your working tree. It does not switch branches, stage changes or merge into main.

```sh
git fetch https://github.com/professor1412/Sign_Language.git refs/heads/kanhaiya-qcfs
git restore --source=FETCH_HEAD --worktree -- kanhaiya
```

## Run

Use Python 3.10+ with PyTorch, NumPy and OpenCV. Reuse your working CUDA environment. If dependencies are missing, install them in a personal virtual environment with `python -m pip install -r kanhaiya/requirements.txt`. The default selects CUDA when available.

1. Check the installation and data on four training and two development videos.

   ```sh
   python kanhaiya/train.py --smoke
   ```

2. Start training with the full train and dev splits.

   ```sh
   python kanhaiya/train.py
   ```

3. Open [the training report](runs/qcfs/report.html) after a stage finishes. The final trained model is `kanhaiya/runs/qcfs/temporal/best.pt`. Only the small smoke run writes to `runs/smoke/`. Smoke WER is for debugging only.

If training stops, repeat your command with `--resume`. The trainer restores the last completed epoch, restarts an interrupted epoch and skips completed stages. Keep all settings identical. For a new experiment add `--run experiment2`. A full run needs roughly 2 GB of free disk for checkpoints, plus space for logs and temporary files.

## Existing inputs

Default paths are relative to the directory containing `kanhaiya/`.

| Input | Existing location |
|---|---|
| Original frames and annotations | `phoenix-2014-T.v3/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/` |
| Released weights | `artifacts/pretrained/corrnet/phoenix2014t.pt` |
| Released vocabulary | `artifacts/pretrained/corrnet/vocabulary.json` |
| Fallback if the JSON is absent | `external/corrnet/upstream/preprocess/phoenix2014-T/gloss_dict.npy` |

The dataset root contains `annotations/manual/PHOENIX-2014-T.{train,dev}.corpus.csv` and `features/fullFrame-210x260px/{train,dev}/<clip>/`. Both flat and nested `1/` PNG layouts work. The vocabulary must match the original 1,116 class order. The NumPy fallback accepts only the known released file by hash. No test data is read.

If the laptop uses different paths, supply them directly without copying data.

```sh
python kanhaiya/train.py --data "D:/datasets/PHOENIX-2014-T" --checkpoint "D:/weights/phoenix2014t.pt" --vocab "D:/weights/vocabulary.json"
```

## What the command trains

| Stage | Initialization | Change | Default epochs |
|---|---|---|---:|
| control | Released checkpoint | Original ReLU model | 1 |
| backbone | Released checkpoint | 17 independent QCFS sites in ResNet18 | 5 |
| temporal | Best trained backbone | Two additional QCFS sites in TemporalConv | 5 |

The original teacher stays frozen. The student sees the same RGB clip as the teacher. Each stage scores dev before training and after every epoch. The best trained epoch has the lowest dev WER among trained checkpoints. Epoch zero is recorded separately. Use `--control-epochs 10` for a control matching the default total of ten QCFS epochs. Use `--epochs 1` for one epoch per QCFS stage.

- Input uses Lanczos resize, 224 center crop and CorrNet edge padding. One video per update avoids extra batch padding. Impossible CTC training alignments are logged and skipped. BatchNorm running statistics remain fixed. No random augmentation is applied.
- Spatial processing uses 16-frame groups. Four neighboring frames on both sides preserve the temporal context of each correlation module. The BiLSTM sees the complete sequence. Activation checkpointing reduces training memory.
- QCFS uses four steps, shift 0.5 and a learned positive limit per site. Sampled training activations from 16 clips initialize the limits at their 99.9th percentiles. The rounding operation uses a straight-through gradient.
- Training combines sequence CTC, convolution CTC, 25 times the internal distillation loss and teacher distillation. Temperature is 8 for internal distillation excluding blank and 4 for the teacher including blank. Adam uses learning rates of 0.00001 for network weights and 0.001 for log clipping limits. See `python kanhaiya/train.py --help` for overrides.
- Windows defaults to CUDA with cuDNN disabled when a GPU is available, due to a shutdown hang observed during testing. Linux enables cuDNN by default. Override with `--cudnn` or `--no-cudnn`.

## Reading results

The portable default computes **greedy raw gloss WER**. Compare stages within the same run. The earlier 18.9% dev result used beam search and official sclite scoring, so it is a separate metric.

For the official metric on a Linux or WSL machine with an existing CorrNet environment, use the following command. It requires ctcdecode, Bash, Perl, the upstream evaluation scripts and an executable `software/sclite`. Supply `--upstream /path/to/CorrNet` if needed.

```sh
python kanhaiya/train.py --official --run official-qcfs
```

Each run contains `config.json`, `comparison.json` and an offline `report.html` with loss and WER charts. Each stage saves `history.json`, `best.pt` and `last.pt`. QCFS stages also save `initial_clips.json`. Generated files are ignored by Git.

## Source and checks

Run `python kanhaiya/test_qcfs.py` for CPU tests without a dataset. Local copies of the frame reader and normalized classifier come from this project. The backbone, temporal convolution and BiLSTM are copied or adapted from [Hu et al., CorrNet](https://github.com/hulianyuyy/CorrNet/tree/a812814f4deefda0b75ab1dcc90b106c62912263), CVPR 2023. The QCFS implementation follows [Bu et al., ICLR 2022, sections 4.2 and 4.3](https://arxiv.org/pdf/2303.04347).
