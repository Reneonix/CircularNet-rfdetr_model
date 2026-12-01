"""Draw the training curves of a CircularNet run from rfdetr's log.txt.

    python plot_training.py                 # uses Model/rfdetr-seg-medium-432-v1/log.txt

Writes into <model folder>/plots/:
    1_loss_curves.png        train loss vs validation loss (regular and EMA)
    2_map_curves.png         mask and box mAP50-95 per epoch, best epoch marked
    3_per_class_map.png      mask mAP50-95 per class per epoch (EMA model)
    4_learning_rate.png      learning-rate schedule
    5_best_epoch_classes.png precision / recall / F1 per class at the best epoch
    metrics_per_epoch.csv    the numbers behind the charts
"""
import json, csv, argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "Projects/CircularNet"
ap = argparse.ArgumentParser()
ap.add_argument("--log", default=str(ROOT / "Model/rfdetr-seg-medium-432-v1/log.txt"))
args = ap.parse_args()

log_path = Path(args.log)
out = log_path.parent / "plots"
out.mkdir(exist_ok=True)
rows = [json.loads(l) for l in open(log_path) if l.strip()]

# ---- style: recessive grid/axes, thin marks, text in text inks (not series colours) ----
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # fixed order, never cycled
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.titlelocation": "left", "legend.frameon": False,
    "legend.labelcolor": TEXT, "lines.linewidth": 2,
})

ep = [r["epoch"] for r in rows]
def col(key, idx=None):
    vals = []
    for r in rows:
        v = r.get(key)
        vals.append(v[idx] if (idx is not None and v) else v)
    return vals

def per_class(prefix):
    out_ = {}
    for r in rows:
        cm = (r.get(prefix + "results_json_masks") or {}).get("class_map", [])
        for c in cm:
            if c["class"] != "all":
                out_.setdefault(c["class"], []).append(c)
    return out_

mask_reg, mask_ema = col("test_coco_eval_masks", 0), col("ema_test_coco_eval_masks", 0)
box_reg, box_ema = col("test_coco_eval_bbox", 0), col("ema_test_coco_eval_bbox", 0)
best_i = max(range(len(rows)), key=lambda i: mask_ema[i] or 0)
best_ep, best_val = ep[best_i], mask_ema[best_i]

def finish(ax, fig, name, ylabel):
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
    fig.tight_layout(); fig.savefig(out / name, dpi=150); plt.close(fig)
    print("saved", out / name)

def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)

# 1. loss curves (one axis, same unit)
fig, ax = plt.subplots(figsize=(8, 4.5))
for vals, name, c in ((col("train_loss"), "Train", SERIES[0]), (col("test_loss"), "Validation (regular)", SERIES[1]),
                      (col("ema_test_loss"), "Validation (EMA)", SERIES[2])):
    ax.plot(ep, vals, color=c, label=f"{name} (last {vals[-1]:.2f})")
ax.set_title("Loss per epoch")
ax.legend(loc="upper right")
finish(ax, fig, "1_loss_curves.png", "Loss")

# 2. mAP curves with best epoch marked
fig, ax = plt.subplots(figsize=(8, 4.5))
for vals, name, c in ((mask_ema, "Mask mAP50-95 (EMA)", SERIES[0]), (mask_reg, "Mask mAP50-95 (regular)", SERIES[1]),
                      (box_ema, "Box mAP50-95 (EMA)", SERIES[2])):
    ax.plot(ep, vals, color=c, label=name)
ax.plot([best_ep], [best_val], "o", ms=8, color=SERIES[0], mec=SURFACE, mew=2, zorder=5)
lo_ = min(v for v in box_ema if v is not None)
ax.annotate(f"Best: epoch {best_ep}, mask mAP {best_val:.4f}", (best_ep, best_val),
            xytext=(best_ep - 1, lo_ + (best_val - lo_) * 0.35), textcoords="data", ha="right", color=TEXT, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
ax.set_title("Validation mAP50-95 per epoch")
ax.legend(loc="lower right")
finish(ax, fig, "2_map_curves.png", "mAP50-95")

# 3. per-class mask mAP (EMA model)
pc = per_class("ema_test_")
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (cls, items) in enumerate(pc.items()):
    vals = [c["map@50:95"] for c in items]
    ax.plot(ep[:len(vals)], vals, color=SERIES[i % len(SERIES)], label=cls)
    end_label(ax, ep[len(vals) - 1], vals[-1], f"{cls} {vals[-1]:.3f}")
ax.set_title("Mask mAP50-95 per class (EMA model)")
ax.legend(loc="lower right", ncol=5, fontsize=8); ax.set_xlim(ep[0], ep[-1] + 5)
finish(ax, fig, "3_per_class_map.png", "mAP50-95")

# 4. learning rate (single series: title names it, no legend)
fig, ax = plt.subplots(figsize=(8, 3.5))
lr = col("train_lr")
ax.plot(ep, lr, color=SERIES[0])
ax.set_title("Learning rate (warm-up, then cosine decay)")
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
finish(ax, fig, "4_learning_rate.png", "Learning rate")

# 5. precision / recall / F1 per class at the best epoch
best_cm = [c for c in (rows[best_i].get("ema_test_results_json_masks") or {}).get("class_map", []) if c["class"] != "all"]
classes = [c["class"] for c in best_cm]
fig, ax = plt.subplots(figsize=(8, 4.5))
w, gap = 0.26, 0.02
for j, (key, name) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1"))):
    xs = [i + (j - 1) * (w + gap) for i in range(len(classes))]
    vals = [c[key] for c in best_cm]
    ax.bar(xs, vals, width=w, color=SERIES[j], label=name)
    if key == "f1_score":
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
lo = min(min(c[k] for k in ("precision", "recall", "f1_score")) for c in best_cm)
ax.set_ylim(max(0, lo - 0.1), 1.0); ax.grid(axis="x", visible=False)
ax.set_title(f"Per-class precision, recall and F1 at best epoch {best_ep} (EMA, masks)")
ax.legend(loc="upper left", ncol=3)
ax.set_xlabel("Class"); ax.set_ylabel("Score")
fig.tight_layout(); fig.savefig(out / "5_best_epoch_classes.png", dpi=150); plt.close(fig)
print("saved", out / "5_best_epoch_classes.png")

# metrics table
with open(out / "metrics_per_epoch.csv", "w", newline="") as f:
    w_ = csv.writer(f)
    w_.writerow(["epoch", "train_loss", "valid_loss", "valid_loss_ema", "mask_mAP50_95", "mask_mAP50_95_ema",
                 "box_mAP50_95", "box_mAP50_95_ema", "lr", "epoch_time"])
    for i, r in enumerate(rows):
        w_.writerow([r["epoch"], r.get("train_loss"), r.get("test_loss"), r.get("ema_test_loss"), mask_reg[i],
                     mask_ema[i], box_reg[i], box_ema[i], r.get("train_lr"), r.get("epoch_time")])
print("saved", out / "metrics_per_epoch.csv")
print(f"Best epoch {best_ep}: mask mAP50-95 (EMA) {best_val:.4f}")

# ---------------- results.png: one overview grid (small multiples, one measure per panel) ----------------
panels = [
    ("Train loss",                 [(col("train_loss"), "Train", SERIES[0])]),
    ("Validation loss",            [(col("ema_test_loss"), "EMA", SERIES[0]), (col("test_loss"), "Regular", SERIES[1])]),
    ("Mask mAP50-95",              [(mask_ema, "EMA", SERIES[0]), (mask_reg, "Regular", SERIES[1])]),
    ("Mask mAP50",                 [(col("ema_test_coco_eval_masks", 1), "EMA", SERIES[0]), (col("test_coco_eval_masks", 1), "Regular", SERIES[1])]),
    ("Box mAP50-95",               [(box_ema, "EMA", SERIES[0]), (box_reg, "Regular", SERIES[1])]),
    ("Learning rate",              [(col("train_lr"), "LR", SERIES[0])]),
]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (title, series) in zip(axes.flat, panels):
    for vals, name, c in series:
        ax.plot(ep, vals, color=c, label=name)
    ax.axvline(best_ep, color=TEXT2, lw=0.8, ls="--")
    ax.set_title(title); ax.set_xlabel("Epoch")
    if len(series) > 1:
        ax.legend(loc="best", fontsize=8)
    if title == "Learning rate":
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
fig.suptitle(f"CircularNet RF-DETR Seg Medium 432 - best epoch {best_ep} (dashed), mask mAP50-95 {best_val:.4f}",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
fig.tight_layout(); fig.savefig(out / "results.png", dpi=150); plt.close(fig)
print("saved", out / "results.png")

# ---------------- results.csv: every epoch, main metrics ----------------
with open(out / "results.csv", "w", newline="") as f:
    w_ = csv.writer(f)
    w_.writerow(["epoch", "train_loss", "valid_loss", "valid_loss_ema",
                 "mask_mAP50_95", "mask_mAP50", "mask_mAP75", "mask_mAP50_95_ema", "mask_mAP50_ema", "mask_mAP75_ema",
                 "box_mAP50_95", "box_mAP50", "box_mAP50_95_ema", "box_mAP50_ema", "lr", "epoch_time", "best"])
    for i, r in enumerate(rows):
        m, me = r.get("test_coco_eval_masks") or [None] * 3, r.get("ema_test_coco_eval_masks") or [None] * 3
        b, be = r.get("test_coco_eval_bbox") or [None] * 2, r.get("ema_test_coco_eval_bbox") or [None] * 2
        w_.writerow([r["epoch"], r.get("train_loss"), r.get("test_loss"), r.get("ema_test_loss"),
                     m[0], m[1], m[2], me[0], me[1], me[2], b[0], b[1], be[0], be[1],
                     r.get("train_lr"), r.get("epoch_time"), "yes" if i == best_i else ""])
print("saved", out / "results.csv")
