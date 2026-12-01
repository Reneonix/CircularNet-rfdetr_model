"""Run the trained CircularNet model (RF-DETR Seg Medium) on a video and check detection + classification.

Writes, in the same format as the other models in gs://retraiz_storage_bucket/video_tests/output/:
    output/<video>/<video>_detected.mp4   video with masks, boxes, class names and confidences drawn
    output/<video>/<video>_counts.csv     detections per class for every frame
    output/<video>/<video>_summary.txt    totals, speed and averages per class

Examples:
    python test_video.py                                   # v3.mp4, confidence 0.40
    python test_video.py --video "../video_tests/Input videos/v4.mp4"
    python test_video.py --conf 0.5 --max-frames 100       # quick check on the first 100 frames
"""
import os, csv, time, argparse, warnings
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import cv2
import numpy as np
import torch
import supervision as sv
from rfdetr import RFDETRSegMedium

ROOT = Path.home() / "Projects/CircularNet"
DEFAULT_MODEL = ROOT / "Model/rfdetr-seg-medium-432-v1/checkpoint_best_total.pth"
DEFAULT_VIDEO = ROOT / "video_tests/Input videos/v3.mp4"
MODEL_LABEL   = "CircularNet_SegM_432_v1"

# one fixed colour per class (BGR is handled by supervision; these are RGB hex)
CLASS_COLORS = {"Ferrous": "#E6194B", "plastic": "#3CB44B", "Stone": "#9A6324",
                "Ceramic": "#F58231", "glass": "#4363D8"}

ap = argparse.ArgumentParser()
ap.add_argument("--video", default=str(DEFAULT_VIDEO))
ap.add_argument("--model", default=str(DEFAULT_MODEL))
ap.add_argument("--conf", type=float, default=0.40, help="confidence cut-off (other models used 0.40)")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "output" / MODEL_LABEL))
ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
args = ap.parse_args()

video_path = Path(args.video)
stem = video_path.stem
out_dir = Path(args.out) / stem
out_dir.mkdir(parents=True, exist_ok=True)

# ---------------- model ----------------
print(f"Loading model: {args.model}")
model = RFDETRSegMedium(pretrain_weights=args.model)
id_to_name = dict(model.class_names)                     # {1: 'Ferrous', 2: 'plastic', ...}
class_names = [id_to_name[k] for k in sorted(id_to_name)]
palette = sv.ColorPalette([sv.Color.from_hex(CLASS_COLORS.get(n, "#FFFFFF")) for n in class_names])
id_to_index = {cid: i for i, cid in enumerate(sorted(id_to_name))}   # class_id -> palette index

mask_ann  = sv.MaskAnnotator(color=palette, opacity=0.45, color_lookup=sv.ColorLookup.CLASS)
box_ann   = sv.BoxAnnotator(color=palette, thickness=2, color_lookup=sv.ColorLookup.CLASS)
label_ann = sv.LabelAnnotator(color=palette, text_scale=0.45, text_thickness=1, text_padding=3,
                              color_lookup=sv.ColorLookup.CLASS)

# ---------------- video in / out ----------------
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {video_path}")
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
writer = cv2.VideoWriter(str(out_dir / f"{stem}_detected.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

csv_f = open(out_dir / f"{stem}_counts.csv", "w", newline="")
csv_w = csv.writer(csv_f)
csv_w.writerow(["frame", "time_s", *class_names, "total"])

sums = {n: 0 for n in class_names}
conf_sums = {n: 0.0 for n in class_names}
max_in_frame, frame_idx, infer_time = 0, 0, 0.0
print(f"Video: {video_path.name}  {W}x{H}  {fps:.1f} fps  {n_total} frames  | conf >= {args.conf}")

t_start = time.time()
while True:
    ok, frame_bgr = cap.read()
    if not ok or (args.max_frames and frame_idx >= args.max_frames):
        break

    t0 = time.time()
    det = model.predict(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), threshold=args.conf)  # model expects RGB
    torch.cuda.synchronize()
    infer_time += time.time() - t0

    names = [id_to_name.get(int(c), str(c)) for c in det.class_id]
    counts = {n: 0 for n in class_names}
    for n, s in zip(names, det.confidence):
        if n in counts:
            counts[n] += 1
            conf_sums[n] += float(s)
    for n in class_names:
        sums[n] += counts[n]
    total = sum(counts.values())
    max_in_frame = max(max_in_frame, total)
    csv_w.writerow([frame_idx, f"{frame_idx / fps:.3f}", *[counts[n] for n in class_names], total])

    # draw: masks, boxes, "class 0.87" labels, and a per-frame count banner
    det_draw = sv.Detections(xyxy=det.xyxy, mask=det.mask, confidence=det.confidence,
                             class_id=np.array([id_to_index.get(int(c), 0) for c in det.class_id], dtype=int))
    out = mask_ann.annotate(frame_bgr.copy(), det_draw)
    out = box_ann.annotate(out, det_draw)
    out = label_ann.annotate(out, det_draw, labels=[f"{n} {s:.2f}" for n, s in zip(names, det.confidence)])
    banner = "  ".join(f"{n}:{counts[n]}" for n in class_names) + f"  | total:{total}"
    cv2.rectangle(out, (0, 0), (W, 30), (0, 0, 0), -1)
    cv2.putText(out, f"{MODEL_LABEL}  frame {frame_idx}   {banner}", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    writer.write(out)

    frame_idx += 1
    if frame_idx % 50 == 0:
        print(f"  frame {frame_idx}/{n_total}  ({frame_idx / (time.time() - t_start):.1f} fps)")

cap.release(); writer.release(); csv_f.close()
elapsed = time.time() - t_start

# OpenCV writes MPEG-4 Part 2 (mp4v), which browsers / the Cloud Console cannot play -> re-encode to H.264
import subprocess, sys
subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "to_h264.py"),
                str(out_dir / f"{stem}_detected.mp4")], check=True)

# ---------------- summary ----------------
n = max(frame_idx, 1)
lines = [
    f"Input video        : {video_path.name}",
    f"Model              : {Path(args.model).name} (RF-DETR Seg Medium 432, {len(class_names)} classes)",
    f"Confidence cut-off : {args.conf:.2f}",
    f"Frames processed   : {frame_idx}  ({W}x{H}, {fps:.1f} frames per second, {frame_idx / fps:.1f} s long)",
    f"Processing speed   : {frame_idx / elapsed:.1f} frames per second ({elapsed:.0f} s in total, "
    f"model only {frame_idx / max(infer_time, 1e-9):.1f} fps)",
    f"Most objects in one frame : {max_in_frame}",
    "Average objects per frame, by class (average confidence):",
    *[f"  {c:8s}: {sums[c] / n:6.1f}   ({conf_sums[c] / sums[c]:.2f})" if sums[c] else f"  {c:8s}: {0:6.1f}"
      for c in class_names],
    "Note: these are detections per frame, not unique pieces. The same piece is",
    "counted again in every frame it is visible in.",
]
(out_dir / f"{stem}_summary.txt").write_text("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
print(f"\nSaved in: {out_dir}")
