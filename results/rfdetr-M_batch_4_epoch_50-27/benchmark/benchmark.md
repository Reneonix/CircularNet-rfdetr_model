# Inference benchmark: CircularNet RF-DETR Seg Medium 432

Model `checkpoint_best_total.pth` (141.8 MB, 35.39 M parameters, 5 classes: Ferrous, plastic, Stone, Ceramic, glass). Input to the network: **432x432**; source frames: 1280x800 RGB from v3.mp4. Confidence ≥ 0.4. 100 timed runs after 15 warm-up runs.

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 (79.2 GB), 1 of 2 used, driver 580.178.04, max SM clock 1980 MHz, power limit 700.00 W |
| CPU | Intel(R) Xeon(R) Platinum 8481C CPU @ 2.70GHz, 26 physical / 52 logical cores |
| RAM | 460 GB |
| OS | Ubuntu 24.04.5 LTS |
| Software | Python 3.12.3, PyTorch 2.15.0+cu132, CUDA 13.2, cuDNN 92600, rfdetr 1.5.2, OpenCV 4.14.0 |

## 1. End-to-end latency, `model.predict()`, batch 1 (GPU)

One 1280×800 RGB frame in, detections with full-size masks out (pre-processing + model + post-processing + copy to CPU).

| Mode | Mean | p50 | p90 | p99 | FPS |
|---|---|---|---|---|---|
| FP32, not optimized (default) | 21.97 ms | 21.91 ms | 22.96 ms | 23.96 ms | **45.5** |
| FP32, `optimize_for_inference()` | 14.24 ms | 14.18 ms | 14.64 ms | 15.65 ms | **70.2** |
| FP16, `optimize_for_inference()` | 14.23 ms | 14.07 ms | 15.17 ms | 16.04 ms | **70.3** |

Average objects per frame: 9.8. Peak GPU memory: FP32 1.14 GB, FP16 0.91 GB.

## 2. Where the time goes (FP16 optimized, batch 1)

| Stage | Time |
|---|---|
| Frame to tensor + upload to GPU | 3.04 ms |
| Normalize + resize to 432×432 | 0.3 ms |
| Model (backbone + decoder + mask head) | 8.26 ms |
| Post-process: top-200 + masks resized to 1280×800 | 1.6 ms |
| Confidence filter + copy results to CPU | 4.25 ms |
| **Total** | 17.45 ms |

## 3. Model-only throughput by batch size (GPU)

Pre-processed 432×432 tensors in, raw outputs out (no post-processing).

| Precision | Batch | Latency / batch | Per image | Images / s | Peak memory |
|---|---|---|---|---|---|
| FP32 | 1 | 6.76 ms | 6.76 ms | 147.9 | 0.59 GB |
| FP32 | 4 | 12.16 ms | 3.04 ms | 328.9 | 0.87 GB |
| FP32 | 8 | 18.77 ms | 2.35 ms | 426.2 | 1.2 GB |
| FP32 | 16 | 32.67 ms | 2.04 ms | 489.7 | 1.32 GB |
| FP16 | 1 | 7.11 ms | 7.11 ms | 140.6 | 0.65 GB |
| FP16 | 4 | 9.22 ms | 2.31 ms | 433.8 | 0.78 GB |
| FP16 | 8 | 12.29 ms | 1.54 ms | 650.9 | 0.94 GB |
| FP16 | 16 | 19.79 ms | 1.24 ms | 808.5 | 0.87 GB |

## 4. CPU only (no GPU), model-only, FP32, batch 1

| CPU threads | Latency | FPS |
|---|---|---|
| 1 | 801.19 ms | 1.2 |
| 8 | 166.63 ms | 6.0 |
| 26 | 118.5 ms | 8.4 |
| 52 | 112.47 ms | 8.9 |

## Notes

- Timings are wall-clock with `torch.cuda.synchronize()`, so they include all GPU work.
- `optimize_for_inference()` = rfdetr's export mode + TorchScript trace (fixed batch size).
- Post-processing resizes masks of the top 200 queries to full frame size before the confidence filter; that is the main cost outside the model.
- The stage breakdown adds a GPU sync between stages, so its total is a little higher than the end-to-end time.
- Video file decoding and drawing/writing output video are not included.
