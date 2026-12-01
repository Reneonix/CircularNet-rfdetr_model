"""Fine-tune CircularNet (RF-DETR Seg Medium, rfdetr 1.5.2) on AGI_Polygon_COCO with W&B tracking."""
import os, re, json, time, random, shutil, argparse, warnings
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="albumentations")
warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides")
from pathlib import Path
import wandb
import torch
from rfdetr import RFDETRSegMedium
from rfdetr.models.segmentation_head import SegmentationHead

# --- multi-GPU fix: rfdetr 1.5.2 hands segmentation_head.bias straight to the loss, outside the
# model's forward pass. DDP then marks it "ready" twice and crashes. "bias + 0" makes the
# use visible to DDP. The result is identical; it only changes how DDP tracks the parameter.
_orig_sparse_forward = SegmentationHead.sparse_forward
def _sparse_forward_ddp_safe(self, *a, **k):
    outs = _orig_sparse_forward(self, *a, **k)
    for d in outs:
        d["bias"] = d["bias"] + 0
    return outs
SegmentationHead.sparse_forward = _sparse_forward_ddp_safe

RANK       = int(os.environ.get("RANK", 0))        # set by torchrun; 0 with plain python
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))  # number of GPUs in use
IS_MAIN    = RANK == 0                             # only GPU 0 logs to W&B and saves files

# ---------------- settings ----------------
ROOT          = Path.home() / "Projects/CircularNet"
DATASET_DIR   = ROOT / "datasets/AGI_Polygon_COCO"
PRETRAINED    = ROOT / "weights/checkpoint_best_total.pth"     # Google's CircularNet checkpoint
RUN_NAME      = "rfdetr-seg-medium-432-v1"                      # change for each new experiment
OUTPUT_DIR    = ROOT / "runs" / RUN_NAME                        # working checkpoints (for resume)
MODEL_DIR     = ROOT / "Model" / RUN_NAME                       # final model goes here
WANDB_DIR     = ROOT / "WanDB"                                  # W&B local files go here
WANDB_PROJECT = "circularnet-agi"

EPOCHS        = 50
BATCH_SIZE    = 4      # per GPU (8 ran out of memory on crowded images); lower to 2 if OOM
TARGET_BATCH  = 16     # effective batch = BATCH_SIZE x GPUs x GRAD_ACCUM
GRAD_ACCUM    = max(1, TARGET_BATCH // (BATCH_SIZE * WORLD_SIZE))  # 1 GPU -> 4, 2 GPUs -> 2
NUM_WORKERS   = 12
NUM_SELECT    = 200    # max objects returned per image (= checkpoint's 200 queries)
PATIENCE      = 8
LR, LR_ENCODER, WARMUP = 1e-4, 1.5e-4, 2

AUG_CONFIG = {         # same as Google's notebook
    "HorizontalFlip": {"p": 0.2},
    "VerticalFlip": {"p": 0.2},
    "Rotate": {"limit": (90, 90), "p": 0.5},
    "GaussianBlur": {"blur_limit": 3, "p": 0.2},
    "GaussNoise": {"std_range": (0.01, 0.05), "p": 0.3},
    "RandomBrightnessContrast": {"brightness_limit": 0.2, "contrast_limit": 0.2, "p": 0.3},
    "ColorJitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.1, "p": 0.2},
}

# ---------------- arguments ----------------
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="1 epoch on 200 train / 50 valid images to test the setup")
ap.add_argument("--resume", default=None, help="path to runs/<RUN_NAME>/checkpoint.pth to continue a stopped run")
args = ap.parse_args()


def make_subset(src: Path, dst: Path, n_train=200, n_valid=50) -> Path:
    """Small copy of the dataset (hard links, no extra space) for the smoke test."""
    ready = lambda: (dst / "valid" / "_annotations.coco.json").exists()  # valid is written last
    if not IS_MAIN:          # other GPUs wait until GPU 0 has built the subset
        while not ready():
            time.sleep(5)
        return dst
    if ready():              # already built earlier -> reuse (delete the folder to rebuild)
        return dst
    for split, n in (("train", n_train), ("valid", n_valid)):
        d = json.load(open(src / split / "_annotations.coco.json"))
        if split == "train":   # most crowded images = worst-case GPU memory
            cnt = {}
            for a in d["annotations"]:
                cnt[a["image_id"]] = cnt.get(a["image_id"], 0) + 1
            imgs = sorted(d["images"], key=lambda i: -cnt.get(i["id"], 0))[:n]
        else:
            imgs = random.Random(0).sample(d["images"], n)
        ids = {i["id"] for i in imgs}
        (dst / split).mkdir(parents=True, exist_ok=True)
        for i in imgs:
            t = dst / split / i["file_name"]
            if not t.exists():
                os.link(src / split / i["file_name"], t)
        out = {**d, "images": imgs, "annotations": [a for a in d["annotations"] if a["image_id"] in ids]}
        (dst / split / "_annotations.coco.json").write_text(json.dumps(out))
    return dst


# ---------------- W&B logging (once per epoch) ----------------
COCO_IDX = {"mAP50_95": 0, "mAP50": 1, "mAP75": 2, "mAP_small": 3, "mAP_medium": 4, "mAP_large": 5, "AR100": 8}
LOSS_RE = re.compile(r"^train_loss_[a-z_]+$")

def log_epoch(stats: dict):
    log = {"epoch": stats.get("epoch")}
    if "train_loss" in stats: log["Loss/Train"] = stats["train_loss"]
    if "test_loss" in stats:  log["Loss/Valid"] = stats["test_loss"]
    if "train_lr" in stats:   log["Train/LR"] = stats["train_lr"]
    for k, v in stats.items():
        if LOSS_RE.match(k) and not k.endswith("unscaled") and isinstance(v, (int, float)):
            log[f"TrainLoss/{k[len('train_'):]}"] = v
    for prefix, tag in (("test_", "Regular"), ("ema_test_", "EMA")):
        for kind, key in (("Box", "coco_eval_bbox"), ("Mask", "coco_eval_masks")):
            m = stats.get(prefix + key)
            if m:
                for name, i in COCO_IDX.items():
                    if i < len(m):
                        log[f"{kind}/{tag}/{name}"] = m[i]
        r = stats.get(prefix + "results_json_masks")
        if r:
            for c in r["class_map"]:
                for k in ("map@50:95", "map@50", "precision", "recall", "f1_score"):
                    log[f"PerClass_{tag}/{c['class']}/{k.replace(':', '_')}"] = c[k]
    log["GPU/peak_allocated_GB"] = torch.cuda.max_memory_allocated() / 1024**3
    log["GPU/peak_reserved_GB"]  = torch.cuda.max_memory_reserved() / 1024**3
    print(f"[VRAM] GPU {RANK} epoch {stats.get('epoch')}: peak allocated "
          f"{log['GPU/peak_allocated_GB']:.1f} GB, reserved {log['GPU/peak_reserved_GB']:.1f} GB",
          **({'force': True} if WORLD_SIZE > 1 else {}))  # rfdetr hides prints from GPU 1 otherwise
    if IS_MAIN:
        wandb.log(log)


if __name__ == "__main__":
    dataset_dir, output_dir, run_name, epochs = DATASET_DIR, OUTPUT_DIR, RUN_NAME, EPOCHS
    if args.smoke:
        dataset_dir = make_subset(DATASET_DIR, ROOT / "datasets/_smoke_subset")
        output_dir, run_name, epochs = ROOT / "runs/smoke_test", "smoke-test", 1

    WANDB_DIR.mkdir(parents=True, exist_ok=True)
    train_kwargs = dict(
        dataset_dir=str(dataset_dir), output_dir=str(output_dir), epochs=epochs,
        batch_size=BATCH_SIZE, grad_accum_steps=GRAD_ACCUM, num_workers=NUM_WORKERS,
        lr=LR, lr_encoder=LR_ENCODER, warmup_epochs=WARMUP, lr_scheduler="cosine",
        num_select=NUM_SELECT, aug_config=AUG_CONFIG,
        early_stopping=True, early_stopping_patience=PATIENCE,
        early_stopping_min_delta=0.001, early_stopping_use_ema=True,
        run_test=False, progress_bar=True, tensorboard=True,
        wandb=False,                       # rfdetr's own W&B is off; we log to WANDB_DIR ourselves
        resume=args.resume, device="cuda",
    )
    if IS_MAIN:
        wandb.init(project=WANDB_PROJECT, name=run_name, dir=str(WANDB_DIR),
                   config={**train_kwargs, "model": "RFDETRSegMedium", "resolution": 432,
                           "pretrained": str(PRETRAINED), "num_gpus": WORLD_SIZE,
                           "effective_batch": BATCH_SIZE * WORLD_SIZE * GRAD_ACCUM})

    model = RFDETRSegMedium(pretrain_weights=str(PRETRAINED))
    model.callbacks["on_fit_epoch_end"].append(log_epoch)
    try:
        model.train(**train_kwargs)
    finally:
        if IS_MAIN:
            wandb.finish()

    if not IS_MAIN:          # only GPU 0 copies the final model
        raise SystemExit(0)

    # ---------------- copy final model to Model/ ----------------
    best = output_dir / "checkpoint_best_total.pth"
    if not args.smoke and best.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for f in ("checkpoint_best_total.pth", "results_mask.json", "results.json", "metrics_plot.png"):
            if (output_dir / f).exists():
                shutil.copy2(output_dir / f, MODEL_DIR / f)
        print("Final model saved in:", MODEL_DIR)
    else:
        print("Run finished. Outputs in:", output_dir)
