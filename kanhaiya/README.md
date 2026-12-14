# CorrNet training through QCFS

Run from the shared project's root in your existing Python environment. All training code and generated output stay inside `kanhaiya/`. The original CorrNet source, frames, annotations and pretrained weights remain in place. Training stops after temporal QCFS.

## Copy only this folder from GitHub

Use this in an existing Git working tree where `kanhaiya/` is new or has no local edits to keep. The second command writes just this folder into your working tree. It does not switch branches, stage changes or merge into main.

```sh
git fetch https://github.com/professor1412/Sign_Language.git refs/heads/kanhaiya-qcfs
git restore --source=FETCH_HEAD --worktree -- kanhaiya
```

## Run

Use Python 3.10+ with PyTorch 2.4+, NumPy, Pillow and OpenCV. Reuse your working CUDA environment. If dependencies are missing, install them in a personal virtual environment with `python -m pip install -r kanhaiya/requirements.txt`. The default selects CUDA when available.

1. Check the installation and data on four training and two development videos.

   ```sh
   python kanhaiya/train.py --smoke
   ```

2. Start one 40-epoch run. All 17 ResNet18 and 2 TemporalConv activations use QCFS from the first optimizer update.

   ```sh
   python kanhaiya/train.py
   ```

3. Open [the training report](runs/qcfs-joint/report.html) after each epoch. The final trained model is `kanhaiya/runs/qcfs-joint/best.pt`. Only the small smoke run writes to `runs/smoke-joint/`. Smoke WER is for debugging only.

If training stops, repeat your command with `--resume`. The trainer restores the last completed epoch, and restarts an interrupted epoch. Keep all settings identical. For a new experiment add `--run experiment2`. A full run needs roughly 2 GB of free disk for checkpoints, plus space for logs and temporary files.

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

The default loads the original PHOENIX-2014-T weights strictly, calibrates all clipping limits on a sample of 16 training videos and replaces all 19 ReLU sites before building the optimizer. Each QCFS site learns its own positive limit with four quantization steps, shift 0.5 and a straight-through floor gradient. The correlation blocks, sigmoid gates, BiLSTM and classifier keep their original functions.

- **One joint run** trains the full network for 40 epochs. Epoch zero is a dev evaluation only. There is no ReLU control run or separate backbone run.
- **Original losses** are sequence CTC, convolution CTC and 25 times the CorrNet internal distillation loss. The optional mentor experiment adds a frozen original teacher with `python kanhaiya/train.py --kd-weight 1 --run mentor`. Use the same options when resuming. This uses extra memory.
- **Training settings** follow CorrNet's Adam configuration with learning rate 0.0001, weight decay 0.0001, a 0.2 learning rate multiplier after epochs 20 and 35, batch size 2, trainable BatchNorm, random crops, flips and temporal rescaling. Development uses center crops and one video at a time.
- **Laptop adaptations** include loading original PNGs with in-memory resizing, CUDA mixed precision with dynamic scaling, activation checkpointing and correlation windows with four frames of context on each side. Windows defaults to cuDNN disabled due to a shutdown hang. Use `--batch-size 1` if memory is tight. Try `--no-amp` if the GPU reports repeated overflows. Use a fresh run name for changed settings.
- **Outputs** in `kanhaiya/runs/qcfs-joint/` include `best.pt` chosen by lowest trained dev WER, `last.pt` for resume, `history.json`, `initial_clips.json`, `config.json` and an offline `report.html` with WER and loss charts. Old staged checkpoints use a different architecture schedule and cannot resume this run.

## Reading results

The portable default computes **greedy raw gloss WER**. Compare epochs within the same run. The earlier 18.9% dev result used beam search and official sclite scoring, so it is a separate metric.

For the official metric on a Linux or WSL machine with an existing CorrNet environment, use the following command. It requires ctcdecode, Bash, Perl, the upstream evaluation scripts and an executable `software/sclite`. Supply `--upstream /path/to/CorrNet` if needed.

```sh
python kanhaiya/train.py --official --run official-qcfs
```

Generated files are ignored by Git.

## Source and checks

Run `python kanhaiya/test_qcfs.py` for CPU tests without a dataset. Local copies of the frame reader and normalized classifier come from this project. The backbone, temporal convolution, BiLSTM, training transforms, SLR model and internal loss are copied or adapted from [Hu et al., CorrNet](https://github.com/hulianyuyy/CorrNet/tree/a812814f4deefda0b75ab1dcc90b106c62912263), CVPR 2023. The QCFS implementation follows [Bu et al., ICLR 2022, sections 4.2 and 4.3](https://arxiv.org/pdf/2303.04347).
