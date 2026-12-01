"""Full inference benchmark of a trained CircularNet (RF-DETR Seg Medium) model.

    python benchmark.py                       # full benchmark (~5-8 min)
    python benchmark.py --quick               # fewer iterations, for a fast check

Measures, on real 1280x800 frames from a test video:
  1. Hardware and software
  2. GPU end-to-end latency of model.predict() (what an application sees), FP32 and FP16
  3. GPU stage breakdown: pre-processing / model / post-processing (masks to full size) / copy to CPU
  4. GPU model-only throughput for batch 1, 4, 8, 16 (FP32 and FP16)
  5. CPU model-only latency with 1, 8, all physical, all logical cores
Writes <model folder>/benchmark/benchmark.md and benchmark.json.
"""
import os, sys, json, time, copy, platform, argparse, warnings, subprocess
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
import rfdetr
from rfdetr import RFDETRSegMedium

ROOT = Path.home() / "Projects/CircularNet"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ROOT / "Model/rfdetr-seg-medium-432-v1/checkpoint_best_total.pth"))
ap.add_argument("--video", default=str(ROOT / "video_tests/Input videos/v3.mp4"))
ap.add_argument("--conf", type=float, default=0.40)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

ITERS, WARMUP = (20, 5) if args.quick else (100, 15)
CPU_ITERS = 2 if args.quick else 5
out_dir = Path(args.model).parent / "benchmark"
out_dir.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda:0")
R = {}                                                    # everything that goes into benchmark.json


def stats(times_s):
    t = np.array(times_s) * 1000
    return {"mean_ms": round(float(t.mean()), 2), "p50_ms": round(float(np.percentile(t, 50)), 2),
            "p90_ms": round(float(np.percentile(t, 90)), 2), "p99_ms": round(float(np.percentile(t, 99)), 2),
            "min_ms": round(float(t.min()), 2), "fps": round(float(1000 / t.mean()), 1)}


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


# ---------------- 1. hardware / software ----------------
lscpu = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines() if ":" in l}
phys_cores = int(lscpu.get("Core(s) per socket", "0")) * int(lscpu.get("Socket(s)", "1"))
R["hardware"] = {
    "gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
    "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1),
    "gpu_driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
    "gpu_max_sm_clock_mhz": sh("nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1"),
    "gpu_power_limit_w": sh("nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1"),
    "cpu": lscpu.get("Model name", platform.processor()), "cpu_physical_cores": phys_cores,
    "cpu_logical_cores": os.cpu_count(), "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3),
    "os": sh(". /etc/os-release && echo $PRETTY_NAME") or platform.platform(),
}
R["software"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                 "cudnn": torch.backends.cudnn.version(), "rfdetr": rfdetr.__version__ if hasattr(rfdetr, "__version__") else "1.5.2",
                 "opencv": cv2.__version__, "numpy": np.__version__}
print("Hardware:", json.dumps(R["hardware"], indent=1))

# ---------------- model + real frames ----------------
model = RFDETRSegMedium(pretrain_weights=args.model)
net = model.model.model.eval()
res = model.model.resolution
n_params = sum(p.numel() for p in net.parameters())
cap = cv2.VideoCapture(args.video)
frames = []
while len(frames) < 64:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
H, W = frames[0].shape[:2]
R["model"] = {"checkpoint": args.model, "checkpoint_mb": round(Path(args.model).stat().st_size / 1e6, 1),
              "architecture": "RF-DETR Seg Medium (DINOv2 windowed-small backbone)", "parameters": n_params,
              "classes": list(dict(model.class_names).values()), "input_resolution": f"{res}x{res}",
              "source_frames": f"{W}x{H} RGB from {Path(args.video).name}", "queries": 200,
              "confidence_threshold": args.conf}
print(f"Model: {n_params / 1e6:.2f} M params, input {res}x{res}, frames {W}x{H}")


def frame(i):
    return frames[i % len(frames)]


def sync():
    torch.cuda.synchronize(dev)


# ---------------- 2. end-to-end predict() latency, batch 1 ----------------
def bench_predict(label):
    for i in range(WARMUP):
        model.predict(frame(i), threshold=args.conf)
    sync()
    times, n_det = [], []
    for i in range(ITERS):
        t0 = time.perf_counter()
        d = model.predict(frame(i), threshold=args.conf)
        sync()
        times.append(time.perf_counter() - t0)
        n_det.append(len(d))
    s = stats(times)
    s["avg_objects_per_frame"] = round(float(np.mean(n_det)), 1)
    print(f"  predict() {label:28s} {s['mean_ms']:7.2f} ms  ({s['fps']} fps)")
    return s

print("\n[2] End-to-end model.predict(), batch 1, 1280x800 frame -> detections with full-size masks")
R["predict_end_to_end"] = {}
torch.cuda.reset_peak_memory_stats(dev)
R["predict_end_to_end"]["fp32_eager"] = bench_predict("FP32 (as used in training)")
R["predict_end_to_end"]["fp32_eager"]["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1024**3, 2)
model.optimize_for_inference(compile=True, batch_size=1, dtype=torch.float32)
R["predict_end_to_end"]["fp32_optimized"] = bench_predict("FP32 optimize_for_inference")
model.optimize_for_inference(compile=True, batch_size=1, dtype=torch.float16)
torch.cuda.reset_peak_memory_stats(dev)
R["predict_end_to_end"]["fp16_optimized"] = bench_predict("FP16 optimize_for_inference")
R["predict_end_to_end"]["fp16_optimized"]["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1024**3, 2)

# ---------------- 3. stage breakdown (FP16 optimized model, batch 1) ----------------
print("\n[3] Stage breakdown, batch 1, FP16 optimized")
inf = model.model.inference_model
post = model.model.postprocess
means, stds = model.means, model.stds
stage = {k: [] for k in ("1_to_tensor_upload", "2_normalize_resize", "3_model", "4_postprocess_masks_fullsize",
                         "5_threshold_copy_to_cpu")}
with torch.no_grad():
    for i in range(WARMUP + ITERS):
        img = frame(i)
        sync(); t0 = time.perf_counter()
        x = TF.to_tensor(img).to(dev)
        sync(); t1 = time.perf_counter()
        x = TF.resize(TF.normalize(x, means, stds), (res, res)).unsqueeze(0).half()
        sync(); t2 = time.perf_counter()
        boxes, logits, masks = inf(x)
        sync(); t3 = time.perf_counter()
        r = post({"pred_logits": logits, "pred_boxes": boxes, "pred_masks": masks},
                 target_sizes=torch.tensor([[H, W]], device=dev))[0]
        sync(); t4 = time.perf_counter()
        keep = r["scores"] > args.conf
        _ = (r["boxes"][keep].float().cpu().numpy(), r["scores"][keep].float().cpu().numpy(),
             r["labels"][keep].cpu().numpy(), r["masks"][keep].squeeze(1).cpu().numpy())
        sync(); t5 = time.perf_counter()
        if i >= WARMUP:
            for k, a, b in zip(stage, (t0, t1, t2, t3, t4), (t1, t2, t3, t4, t5)):
                stage[k].append(b - a)
R["stage_breakdown_fp16_b1"] = {k: stats(v)["mean_ms"] for k, v in stage.items()}
R["stage_breakdown_fp16_b1"]["total_ms"] = round(sum(R["stage_breakdown_fp16_b1"].values()), 2)
for k, v in R["stage_breakdown_fp16_b1"].items():
    print(f"  {k:32s} {v:7.2f} ms")

# ---------------- 4. model-only throughput by batch size ----------------
print("\n[4] Model-only (432x432 tensor in, raw outputs out), by batch size")
R["model_only_gpu"] = {}
x_one = TF.resize(TF.normalize(TF.to_tensor(frame(0)).to(dev), means, stds), (res, res))
for dtype, dname in ((torch.float32, "fp32"), (torch.float16, "fp16")):
    for bs in (1, 4, 8, 16):
        model.optimize_for_inference(compile=True, batch_size=bs, dtype=dtype)
        m = model.model.inference_model
        xb = x_one.unsqueeze(0).repeat(bs, 1, 1, 1).to(dtype)
        torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad():
            for _ in range(WARMUP):
                m(xb)
            sync()
            times = []
            for _ in range(ITERS):
                t0 = time.perf_counter(); m(xb); sync(); times.append(time.perf_counter() - t0)
        s = stats(times)
        s["images_per_s"] = round(bs * 1000 / s["mean_ms"], 1)
        s["ms_per_image"] = round(s["mean_ms"] / bs, 2)
        s["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1024**3, 2)
        R["model_only_gpu"][f"{dname}_batch{bs}"] = s
        print(f"  {dname} batch {bs:2d}: {s['mean_ms']:7.2f} ms/batch  {s['ms_per_image']:6.2f} ms/img  "
              f"{s['images_per_s']:7.1f} img/s  mem {s['peak_gpu_memory_gb']} GB")
model.remove_optimized_model()

# ---------------- 5. CPU model-only latency ----------------
print("\n[5] CPU model-only latency, FP32, batch 1")
R["model_only_cpu"] = {}
cpu_net = copy.deepcopy(net).cpu().eval()
x_cpu = x_one.unsqueeze(0).float().cpu()
for n_threads in sorted({1, 8, phys_cores, os.cpu_count()}):
    torch.set_num_threads(n_threads)
    with torch.no_grad():
        cpu_net(x_cpu)                                       # warm-up
        times = []
        for _ in range(CPU_ITERS):
            t0 = time.perf_counter(); cpu_net(x_cpu); times.append(time.perf_counter() - t0)
    s = stats(times)
    R["model_only_cpu"][f"{n_threads}_threads"] = s
    print(f"  {n_threads:2d} threads: {s['mean_ms']:8.1f} ms  ({s['fps']} fps)")
torch.set_num_threads(os.cpu_count())

# ---------------- report ----------------
(out_dir / "benchmark.json").write_text(json.dumps(R, indent=2))
hw, sw, md = R["hardware"], R["software"], R["model"]
e2e, st, mo, cpu = R["predict_end_to_end"], R["stage_breakdown_fp16_b1"], R["model_only_gpu"], R["model_only_cpu"]
L = [f"# Inference benchmark: CircularNet RF-DETR Seg Medium {res}", "",
     f"Model `{Path(args.model).name}` ({md['checkpoint_mb']} MB, {md['parameters'] / 1e6:.2f} M parameters, "
     f"{len(md['classes'])} classes: {', '.join(md['classes'])}). Input to the network: **{md['input_resolution']}**; "
     f"source frames: {md['source_frames']}. Confidence ≥ {args.conf}. {ITERS} timed runs after {WARMUP} warm-up runs.", "",
     "## Hardware and software", "", "| Item | Value |", "|---|---|",
     f"| GPU | {hw['gpu']} ({hw['gpu_memory_gb']} GB), 1 of {hw['gpu_count']} used, driver {hw['gpu_driver']}, "
     f"max SM clock {hw['gpu_max_sm_clock_mhz']} MHz, power limit {hw['gpu_power_limit_w']} W |",
     f"| CPU | {hw['cpu']}, {hw['cpu_physical_cores']} physical / {hw['cpu_logical_cores']} logical cores |",
     f"| RAM | {hw['ram_gb']} GB |", f"| OS | {hw['os']} |",
     f"| Software | Python {sw['python']}, PyTorch {sw['torch']}, CUDA {sw['cuda']}, cuDNN {sw['cudnn']}, "
     f"rfdetr {sw['rfdetr']}, OpenCV {sw['opencv']} |", "",
     "## 1. End-to-end latency, `model.predict()`, batch 1 (GPU)", "",
     "One 1280×800 RGB frame in, detections with full-size masks out (pre-processing + model + post-processing + copy to CPU).", "",
     "| Mode | Mean | p50 | p90 | p99 | FPS |", "|---|---|---|---|---|---|"]
for k, name in (("fp32_eager", "FP32, not optimized (default)"), ("fp32_optimized", "FP32, `optimize_for_inference()`"),
                ("fp16_optimized", "FP16, `optimize_for_inference()`")):
    s = e2e[k]
    L.append(f"| {name} | {s['mean_ms']} ms | {s['p50_ms']} ms | {s['p90_ms']} ms | {s['p99_ms']} ms | **{s['fps']}** |")
L += ["", f"Average objects per frame: {e2e['fp16_optimized']['avg_objects_per_frame']}. "
      f"Peak GPU memory: FP32 {e2e['fp32_eager']['peak_gpu_memory_gb']} GB, FP16 {e2e['fp16_optimized']['peak_gpu_memory_gb']} GB.", "",
      "## 2. Where the time goes (FP16 optimized, batch 1)", "", "| Stage | Time |", "|---|---|"]
names = {"1_to_tensor_upload": "Frame to tensor + upload to GPU", "2_normalize_resize": f"Normalize + resize to {res}×{res}",
         "3_model": "Model (backbone + decoder + mask head)", "4_postprocess_masks_fullsize": f"Post-process: top-200 + masks resized to {W}×{H}",
         "5_threshold_copy_to_cpu": "Confidence filter + copy results to CPU", "total_ms": "**Total**"}
for k, v in st.items():
    L.append(f"| {names[k]} | {v} ms |")
L += ["", "## 3. Model-only throughput by batch size (GPU)", "",
      f"Pre-processed {res}×{res} tensors in, raw outputs out (no post-processing).", "",
      "| Precision | Batch | Latency / batch | Per image | Images / s | Peak memory |", "|---|---|---|---|---|---|"]
for k, s in mo.items():
    p, b = k.split("_batch")
    L.append(f"| {p.upper()} | {b} | {s['mean_ms']} ms | {s['ms_per_image']} ms | {s['images_per_s']} | {s['peak_gpu_memory_gb']} GB |")
L += ["", "## 4. CPU only (no GPU), model-only, FP32, batch 1", "",
      "| CPU threads | Latency | FPS |", "|---|---|---|"]
for k, s in cpu.items():
    L.append(f"| {k.split('_')[0]} | {s['mean_ms']} ms | {s['fps']} |")
L += ["", "## Notes", "",
      "- Timings are wall-clock with `torch.cuda.synchronize()`, so they include all GPU work.",
      "- `optimize_for_inference()` = rfdetr's export mode + TorchScript trace (fixed batch size).",
      "- Post-processing resizes masks of the top 200 queries to full frame size before the confidence filter; "
      "that is the main cost outside the model.",
      "- The stage breakdown adds a GPU sync between stages, so its total is a little higher than the end-to-end time.",
      "- Video file decoding and drawing/writing output video are not included.", ""]
(out_dir / "benchmark.md").write_text("\n".join(L))
print(f"\nSaved: {out_dir / 'benchmark.md'}\n       {out_dir / 'benchmark.json'}")
