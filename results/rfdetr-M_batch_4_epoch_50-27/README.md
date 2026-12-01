# CircularNet: RF-DETR Seg Medium, batch 4, epochs 50 (stopped at 27)

> This is the README of the model folder in `gs://retraiz_storage_bucket/trained_models/circularnet Models/rfdetr-M_batch_4_epoch_50-27/`. The model weights, full log and predicted video are there; this repo keeps the plots, metrics and benchmark.

Google's CircularNet waste-segmentation checkpoint (July 2026, RF-DETR Seg Medium), fine-tuned on our own
conveyor-belt video frames for **5 classes: Ferrous, plastic, Stone, Ceramic, glass**.

| | |
|---|---|
| **Best model** | `model/checkpoint_best_total.pth` (EMA weights, **epoch 23**) |
| **Mask mAP50-95** | **0.8643** (validation, EMA) |
| **Mask mAP50** | **0.9405** |
| **Box mAP50-95** | 0.8593 |
| **F1 (all classes)** | 0.9105 |
| **W&B run** | https://forge.coreweave.com/wandb/naveen3665-reneonix/circularnet-agi/runs/9rsfwspv |

## Folder contents

```
rfdetr-M_batch_4_epoch_50-27/
├── README.md                     this file
├── results.png                   overview: losses, mAP, learning rate per epoch
├── results.csv                   every epoch's metrics (best epoch marked "yes")
├── model/
│   ├── checkpoint_best_total.pth best model, 136 MB (model weights + config, no optimizer)
│   ├── log.txt                   rfdetr's per-epoch log (JSON lines, includes per-class results)
│   └── full_train.log            full console output of the training run
├── plots/
│   ├── 1_loss_curves.png         train vs validation loss
│   ├── 2_map_curves.png          mask / box mAP50-95, best epoch marked
│   ├── 3_per_class_map.png       mask mAP50-95 per class per epoch
│   ├── 4_learning_rate.png       warm-up + cosine schedule
│   ├── 5_best_epoch_classes.png  precision / recall / F1 per class at the best epoch
│   └── metrics_per_epoch.csv
├── predicted videos/
│   └── v3/                       v3_detected.mp4, v3_counts.csv, v3_summary.txt
└── scripts/
    ├── train_circularnet.py      training script (2-GPU DDP, W&B logging)
    ├── eval_split.py             evaluate the model on a dataset split
    ├── test_video.py             run the model on a video (masks + classes + counts), saves H.264 mp4
    ├── to_h264.py                re-encode any video to H.264 so it plays in browsers
    └── plot_training.py          draws results.png, results.csv and plots/ from log.txt
```

## Results at the best epoch (23, EMA model, validation set)

### Overall

| Metric | Mask (segmentation) | Box (detection) |
|---|---|---|
| mAP50-95 | **0.8643** | 0.8593 |
| mAP50 | 0.9405 | 0.9391 |
| mAP75 | 0.9262 | 0.9176 |
| mAP small / medium / large | 0.653 / 0.879 / 0.830 | 0.748 / 0.872 / 0.745 |
| AR@500 | 0.899 | 0.897 |

### Per class (masks)

| Class | mAP50-95 | mAP50 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Stone | 0.9071 | 0.9527 | 0.933 | 0.950 | 0.941 |
| plastic | 0.8941 | 0.9545 | 0.940 | 0.933 | 0.937 |
| Ceramic | 0.8844 | 0.9602 | 0.945 | 0.939 | 0.942 |
| glass | 0.8383 | 0.9361 | 0.881 | 0.877 | 0.879 |
| Ferrous | 0.7976 | 0.8990 | 0.847 | 0.861 | 0.854 |
| **All** | **0.8643** | **0.9405** | **0.909** | **0.912** | **0.911** |

Ferrous is the weakest class, then glass.

### Regular vs EMA

The EMA (smoothed) model was better at every epoch from epoch 1 onwards. At epoch 23: EMA mask mAP50-95
0.8643 vs regular 0.8621, so the saved model uses the EMA weights.

### Video test (`predicted videos/v3`)

`v3.mp4`: 938 frames at 1280x800, 27.7 fps, confidence ≥ 0.40, one H100.
Model speed was **25.2 fps**; overall 9.7 fps including drawing masks and writing the video.
Average detections per frame: plastic 17.1, glass 16.7, Stone 3.2, Ceramic 0.2, Ferrous 0.0. Most in one frame: 83.
These count detections per frame, not unique pieces. The video has no labels, so it shows how the model behaves,
not how accurate it is.

## Important notes on the evaluation

- **The `test` split is the same as `valid`.** `datasets/build_coco.py` creates `test` as a link to `valid`.
  There is no separate test result yet.
- **The validation videos are separate from the training videos.** Training used 39 videos and validation
  10 other videos, with no video in both. The scores above are on unseen videos.
- The validation set also chose the best epoch, so the scores may be slightly optimistic. For an independent
  number, annotate new videos as `test/` and run `scripts/eval_split.py --split test`.

## Training configuration

### Model and data

| Setting | Value |
|---|---|
| Architecture | RF-DETR Seg Medium (`RFDETRSegMedium`), DINOv2 windowed-small backbone, 35.39 M parameters |
| Starting weights | Google CircularNet checkpoint, July 2026 (`checkpoint_best_total.pth`, 50 classes) |
| Classes | 5: Ferrous, plastic, Stone, Ceramic, glass (detection head re-initialised for these) |
| Input resolution | 432 × 432; multi-scale training at 552 (rfdetr default `multi_scale=True`, `expanded_scales=True`) |
| Dataset | `AGI_Polygon_COCO`: COCO JSON with polygon masks, PNG 1280×800 video frames |
| Train / valid | 23,395 images (39 videos) / 6,037 images (10 videos), about 100 objects per image |
| Queries | 200 (`num_queries`), 13 query groups in training (`group_detr=13`), `num_select=200` |

### Optimisation

| Setting | Value |
|---|---|
| Epochs | 50 planned, **stopped manually after epoch 27** (27 validated: 0–26). mAP had stopped improving |
| Batch size | **4 per GPU** × 2 GPUs × gradient accumulation 2 = **effective batch 16** |
| Optimizer | AdamW, weight decay 1e-4, gradient clipping 0.1 |
| Learning rate | 1e-4 (decoder and heads), 1.5e-4 (encoder), ViT layer decay 0.8, component decay 0.7 |
| Schedule | 2 warm-up epochs, then cosine decay (LR at stop: 4.7e-5) |
| EMA | On, decay 0.993, tau 100 |
| Early stopping | On, patience 8, min delta 0.001, on EMA mAP. Not reached (counter was at 6 of 8) |
| Precision | Mixed precision (AMP) in **BF16**, weights in FP32 |
| Seed | 42 |

### Augmentation (same as Google's notebook)

| Augmentation | Settings |
|---|---|
| HorizontalFlip | p = 0.2 |
| VerticalFlip | p = 0.2 |
| Rotate | 90°, p = 0.5 |
| GaussianBlur | blur_limit 3, p = 0.2 |
| GaussNoise | std 0.01–0.05, p = 0.3 |
| RandomBrightnessContrast | ±0.2 / ±0.2, p = 0.3 |
| ColorJitter | brightness/contrast/saturation 0.2, hue 0.1, p = 0.2 |

### Hardware and software

| Item | Value |
|---|---|
| Machine | Google Cloud VM, **2 × NVIDIA H100 80 GB**, 52 CPU cores, 460 GB RAM, Ubuntu 24.04 |
| Multi-GPU | PyTorch DDP via `torchrun --nproc_per_node=2` |
| GPU memory | about 48 GB allocated / 52 GB reserved per GPU (peak) |
| Time per epoch | about 1 h 43 min (training 40 min + validation of regular and EMA models about 60 min) |
| Total time | about 46.5 h (28 Nov 12:23 to 30 Nov 11:04 UTC) |
| Software | Python 3.12.3, PyTorch 2.15.0 (CUDA 13.2 build), rfdetr 1.5.2, albumentations 1.4.24, opencv-python-headless 4.14, supervision 0.32.3, scipy 1.18.1, numpy 2.5.5, wandb 0.31.2, NVIDIA driver 580.178.04 |

### Changes needed to make training work

1. **OpenCV pinned below 5** (`pip install "opencv-python-headless<5"`). OpenCV 5.1 limits images to
   128 channels, but albumentations stacks one channel per object mask and our images have up to about 240 objects.
2. **Batch 4 per GPU, not 8.** Batch 8 ran out of memory on an 80 GB H100 (about 88 GB needed). Crowded images ×
   13 query groups × full-size masks make segmentation much heavier than detection.
3. **DDP fix for rfdetr 1.5.2** (inside `train_circularnet.py`): rfdetr passes `segmentation_head.bias`
   to the loss outside the model's forward pass, which crashes multi-GPU training ("marked as ready twice").
   The script wraps it as `bias + 0`. The values are identical; only DDP's tracking changes.
4. W&B logging and file saving run on GPU 0 only. `GRAD_ACCUM` is computed from the GPU count to keep the
   effective batch at 16.

## Observations for the next run

- **Validation takes about 60% of every epoch** (both models on 6,037 images, mostly CPU-bound COCO mask scoring).
  Validating on a ~1,500-image subset would save about 45 min per epoch.
- **GPU utilisation during training is about 40%.** rfdetr's Hungarian matching runs on the CPU, one image at a time.
  Running it in parallel threads would save about 10%.
- Gains after epoch 20 were under 0.001 mAP per epoch; about 20–25 epochs is enough for this data.
- If the live cameras send JPEG, consider adding `"ImageCompression": {"quality_range": (60, 95), "p": 0.3}` to
  the augmentation.
- Add a real test split (new videos) for an independent final score.

## How to use the model

```python
import cv2
from rfdetr import RFDETRSegMedium

model = RFDETRSegMedium(pretrain_weights="model/checkpoint_best_total.pth")
frame = cv2.cvtColor(cv2.imread("frame.png"), cv2.COLOR_BGR2RGB)   # the model expects RGB
det = model.predict(frame, threshold=0.4)                           # supervision.Detections
names = [model.class_names[int(c)] for c in det.class_id]          # {1: Ferrous, 2: plastic, 3: Stone, 4: Ceramic, 5: glass}
# det.xyxy = boxes, det.mask = one mask per object, det.confidence = scores
```

Run on a video:

```bash
python scripts/test_video.py --video "path/to/video.mp4" --model model/checkpoint_best_total.pth --conf 0.4
```

## Reproduce the training

```bash
pip install "rfdetr==1.5.2" wandb tensorboard "opencv-python-headless<5"
torchrun --nproc_per_node=2 scripts/train_circularnet.py          # full run
torchrun --nproc_per_node=2 scripts/train_circularnet.py --smoke  # 1-epoch check on 200 images
```

Paths are set at the top of `train_circularnet.py` (`ROOT`, `DATASET_DIR`, `PRETRAINED`).
