# CircularNet RF-DETR: waste segmentation on conveyor-belt video

Fine-tuning Google's **CircularNet** checkpoint (RF-DETR Seg Medium, July 2026) on our own conveyor-belt video
frames for **5 classes: Ferrous, plastic, Stone, Ceramic, glass**. Each object gets a class, a box and a mask.

## Current best model: `rfdetr-M_batch_4_epoch_50-27`

| | |
|---|---|
| Mask mAP50-95 / mAP50 (validation, EMA) | **0.8643 / 0.9405** |
| Box mAP50-95 | 0.8593 |
| F1, all classes | 0.911 (Stone 0.94, Ceramic 0.94, plastic 0.94, glass 0.88, Ferrous 0.85) |
| Speed, 1× H100, 1280×800 frame → masks | **70 FPS** optimized (14.2 ms), 45 FPS default; model-only up to 809 img/s (FP16, batch 16) |
| Input size | 432 × 432 |
| Weights (136 MB) | `gs://retraiz_storage_bucket/trained_models/circularnet Models/rfdetr-M_batch_4_epoch_50-27/model/checkpoint_best_total.pth` |
| W&B run | https://forge.coreweave.com/wandb/naveen3665-reneonix/circularnet-agi/runs/9rsfwspv |

Full details (configuration, per-class results, notes): [`results/rfdetr-M_batch_4_epoch_50-27/`](results/rfdetr-M_batch_4_epoch_50-27/),
speed and hardware: [`benchmark.md`](results/rfdetr-M_batch_4_epoch_50-27/benchmark/benchmark.md).

![Training curves](results/rfdetr-M_batch_4_epoch_50-27/results.png)

Model weights and videos are **not in git** (GitHub's 100 MB file limit). They are in the bucket
`gs://retraiz_storage_bucket/trained_models/circularnet Models/`.

## Repository layout

```
data_prep/     make_dataset.py, bbox_to_polygon.py, build_coco.py   video frames + labels -> COCO polygons
training/      train_circularnet.py      v1 training (BF16, EMA, batch 4/GPU, 2-GPU DDP)  -> the model above
               train_circularnet_v2.py   v2 experiment (FP32, no EMA, batch 8/GPU, low-memory losses)
               eval_split.py             evaluate a model on a dataset split
testing/       test_video.py             run a model on a video: masks + classes + per-frame counts (H.264 mp4)
               to_h264.py                re-encode a video so it plays in browsers
               plot_training.py          results.png, results.csv and plots/ from rfdetr's log.txt
               benchmark.py              latency / throughput / CPU benchmark
tools/         vram.sh                   live GPU memory of both GPUs, one line per second
results/       rfdetr-M_batch_4_epoch_50-27/   curves, per-epoch metrics, benchmark, video test summary
```

All scripts expect the project at `~/Projects/CircularNet` (`ROOT` at the top of each script).

## Setup

```bash
python3 -m venv ~/venv/cn-train && source ~/venv/cn-train/bin/activate
pip install "rfdetr==1.5.2" wandb tensorboard "opencv-python-headless<5"
```

`opencv-python-headless<5` is required: OpenCV 5 limits images to 128 channels and crashes on images with more
than 128 objects (the augmentation stacks one channel per object mask).

Expected project layout (not in git):

```
~/Projects/CircularNet/
├── datasets/AGI_Polygon_COCO/{train,valid,test}/   images + _annotations.coco.json
├── weights/checkpoint_best_total.pth               Google's CircularNet checkpoint (start of v1)
├── Model/rfdetr-seg-medium-432-v1/                 trained v1 model (start of v2)
└── video_tests/Input videos/                       test videos
```

## Train

```bash
cd training
torchrun --nproc_per_node=2 train_circularnet.py --smoke   # 1-epoch check on the 200 most crowded images
torchrun --nproc_per_node=2 train_circularnet.py           # full run (v1 settings)
torchrun --nproc_per_node=2 train_circularnet.py --resume ~/Projects/CircularNet/runs/<RUN_NAME>/checkpoint.pth
```

Both training scripts include a fix for rfdetr 1.5.2 multi-GPU segmentation training: `segmentation_head.bias`
is used outside the forward pass, which crashes DDP ("marked ready twice"). The scripts wrap it as `bias + 0`.

### v2 script: memory optimizations

`train_circularnet_v2.py` replaces three rfdetr loss functions with versions that give **identical losses and
gradients** (verified against the originals) but use far less memory:

| Change | Why |
|---|---|
| Mask loss reads the sampled points straight from the bool masks | rfdetr built a full-size float copy of every matched mask × 13 query groups (~21 GB at batch 8) |
| Box and class losses compute IoU/GIoU per matched pair | rfdetr built N×N matrices (N ≈ 24,000 at batch 8) and kept only the diagonal |
| Gradient checkpointing in the backbone, non-reentrant | less activation memory; the reentrant mode breaks DDP |

Result on the 200 most crowded images: **FP32 at batch 8 uses ~22 GB per GPU**, against ~48 GB for v1 at
BF16 batch 4.

> **Learning rate in v2 is currently 1e-2 and that value does not work.** In the smoke test the loss rose from 13.7
> to 35 during warm-up and mask mAP fell from 0.86 to 0.00. Use 5e-5 to 1e-4 (line `LR, LR_ENCODER, WARMUP`).

## Test and benchmark

```bash
cd testing
python test_video.py --video "~/Projects/CircularNet/video_tests/Input videos/v3.mp4"   # -> output/<model>/<video>/
python plot_training.py --log ~/Projects/CircularNet/Model/rfdetr-seg-medium-432-v1/log.txt
python benchmark.py
python ../training/eval_split.py --split valid
```

Use the model in your own code:

```python
import cv2
from rfdetr import RFDETRSegMedium

model = RFDETRSegMedium(pretrain_weights="checkpoint_best_total.pth")
model.optimize_for_inference()                                      # ~35% faster
frame = cv2.cvtColor(cv2.imread("frame.png"), cv2.COLOR_BGR2RGB)   # the model expects RGB
det = model.predict(frame, threshold=0.4)
names = [model.class_names[int(c)] for c in det.class_id]          # det.xyxy, det.mask, det.confidence
```

## Known limitations

- The dataset's `test` split is a link to `valid`, so there is no independent test score yet. The validation
  videos (10) are different from the training videos (39).
- Validation takes ~60% of each epoch in v1 (two models × 6,037 images, CPU-bound mask scoring).
- During training the GPUs are ~40% busy: rfdetr's Hungarian matching runs on the CPU.
