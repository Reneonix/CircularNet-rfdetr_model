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

# --- memory fix: rfdetr's mask loss copies EVERY matched ground-truth mask (x13 query groups) to a
# full-resolution float tensor, only to read ~1,200 points from each with nearest-neighbour sampling.
# At batch 8 that single tensor is ~21 GB, created at all 6 decoder levels. This version reads the
# same points directly from the bool masks: identical labels (nearest = floor(coord * size)),
# the predicted-mask side is unchanged, and memory for the targets drops from GBs to MBs.
from rfdetr.models.lwdetr import SetCriterion, sigmoid_ce_loss_jit, dice_loss_jit
from rfdetr.models.segmentation_head import (point_sample, calculate_uncertainty,
                                             get_uncertain_point_coords_with_randomness)

def _loss_masks_lowmem(self, outputs, targets, indices, num_boxes):
    idx = self._get_src_permutation_idx(indices)
    pred_masks = outputs["pred_masks"]
    if isinstance(pred_masks, torch.Tensor):
        src_masks = pred_masks[idx]
    else:
        spatial_features = pred_masks["spatial_features"]
        query_features = pred_masks["query_features"]
        bias = pred_masks["bias"]
        if idx[0].numel() == 0:
            src_masks = torch.tensor([], device=spatial_features.device)
        else:
            parts = []
            counts = idx[0].unique(return_counts=True)[1]
            bounds = torch.cat((torch.zeros_like(counts[:1]), counts)).cumsum(0)
            for i in range(counts.shape[0]):
                b_idx = idx[0][bounds[i]:bounds[i + 1]]
                q_idx = idx[1][bounds[i]:bounds[i + 1]]
                parts.append(torch.einsum("chw,nc->nhw", spatial_features[b_idx[-1]],
                                          query_features[(b_idx, q_idx)]) + bias)
            src_masks = torch.cat(parts)
    if src_masks.numel() == 0:
        return {"loss_mask_ce": src_masks.sum(), "loss_mask_dice": src_masks.sum()}

    src_masks = src_masks.unsqueeze(1)                                   # [N, 1, h, w]
    num_points = max(src_masks.shape[-2], src_masks.shape[-2] * src_masks.shape[-1] // self.mask_point_sample_ratio)
    with torch.no_grad():
        point_coords = get_uncertain_point_coords_with_randomness(
            src_masks, lambda logits: calculate_uncertainty(logits), num_points, 3, 0.75)
    point_logits = point_sample(src_masks, point_coords, align_corners=False).squeeze(1)

    with torch.no_grad():                                                # ground-truth labels at the points
        labels, start = [], 0
        for t, (_, j) in zip(targets, indices):
            n = len(j)
            if n == 0:
                continue
            m = t["masks"]                                               # [n_t, H, W] bool, no copy
            H, W = m.shape[-2:]
            pc = point_coords[start:start + n]
            start += n
            x = (pc[..., 0] * W).floor().long().clamp_(0, W - 1)
            y = (pc[..., 1] * H).floor().long().clamp_(0, H - 1)
            labels.append(m[j.to(m.device)[:, None], y, x].to(point_logits.dtype))
        point_labels = torch.cat(labels)

    return {"loss_mask_ce": sigmoid_ce_loss_jit(point_logits, point_labels, num_boxes),
            "loss_mask_dice": dice_loss_jit(point_logits, point_labels, num_boxes)}

SetCriterion.loss_masks = _loss_masks_lowmem

# --- memory fix 2: the box loss and the IoU-aware class loss compute IoU / GIoU of EVERY matched
# prediction against EVERY matched target (an N x N matrix, N ~ 24,000 at batch 8 -> ~2.3 GB per matrix,
# several matrices per call, 6 decoder levels) and then keep only the diagonal with torch.diag().
# The functions below compute just the diagonal (prediction i vs its own target i): identical values.
import re, inspect, textwrap
import rfdetr.models.lwdetr as _lw

def _paired_iou(b1, b2):                       # == torch.diag(box_ops.box_iou(b1, b2)[0]), plus union
    area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    wh = (torch.min(b1[:, 2:], b2[:, 2:]) - torch.max(b1[:, :2], b2[:, :2])).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area1 + area2 - inter
    return inter / union, union

def _paired_giou(b1, b2):                      # == torch.diag(box_ops.generalized_box_iou(b1, b2))
    iou, union = _paired_iou(b1, b2)
    wh = (torch.max(b1[:, 2:], b2[:, 2:]) - torch.min(b1[:, :2], b2[:, :2])).clamp(min=0)
    area = wh[:, 0] * wh[:, 1]
    return iou - (area - union) / area

_lw._paired_iou, _lw._paired_giou = _paired_iou, _paired_giou
for _name in ("loss_labels", "loss_boxes"):
    _src = textwrap.dedent(inspect.getsource(getattr(SetCriterion, _name)))
    _src, _n1 = re.subn(r"torch\.diag\(\s*box_ops\.generalized_box_iou\(", "(_paired_giou(", _src)
    _src, _n2 = re.subn(r"torch\.diag\(\s*box_ops\.box_iou\(", "(_paired_iou(", _src)
    assert _n1 + _n2 > 0, f"rfdetr changed: could not patch {_name}"
    _ns = {}
    exec(compile(_src, f"<lowmem {_name}>", "exec"), _lw.__dict__, _ns)
    setattr(SetCriterion, _name, _ns[_name])

RANK       = int(os.environ.get("RANK", 0))        # set by torchrun; 0 with plain python
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))  # number of GPUs in use
IS_MAIN    = RANK == 0                             # only GPU 0 logs to W&B and saves files

# ---------------- settings ----------------
ROOT          = Path.home() / "Projects/CircularNet"
DATASET_DIR   = ROOT / "datasets/AGI_Polygon_COCO"
PRETRAINED    = ROOT / "Model/rfdetr-seg-medium-432-v1/checkpoint_best_total.pth"  # our v1 model (epoch 23, mAP 0.8643)
RUN_NAME      = "rfdetr-seg-medium-432-v2-fp32-noema-lr1e-2"   # change for each new experiment
OUTPUT_DIR    = ROOT / "runs" / RUN_NAME                        # working checkpoints (for resume)
MODEL_DIR     = ROOT / "Model" / RUN_NAME                       # final model goes here
WANDB_DIR     = ROOT / "WanDB"                                  # W&B local files go here
WANDB_PROJECT = "circularnet-agi"

EPOCHS        = 50
BATCH_SIZE    = int(os.environ.get("BATCH_SIZE", 8))  # per GPU; fits in FP32 thanks to the low-memory mask loss
GRAD_CKPT     = True   # gradient checkpointing in the backbone: less memory, ~20% slower
TARGET_BATCH  = 16     # effective batch = BATCH_SIZE x GPUs x GRAD_ACCUM
GRAD_ACCUM    = max(1, TARGET_BATCH // (BATCH_SIZE * WORLD_SIZE))  # 1 GPU -> 4, 2 GPUs -> 2
NUM_WORKERS   = 12
NUM_SELECT    = 200    # max objects returned per image (= checkpoint's 200 queries)
PATIENCE      = 8
LR, LR_ENCODER, WARMUP = 1e-2, 1.5e-2, 2   # v1 used 1e-4 / 1.5e-4 (encoder kept at 1.5x LR)
AMP           = False  # False = full FP32 training (v1 used BF16 mixed precision)
USE_EMA       = False  # False = no EMA model; best checkpoint and early stopping use the regular model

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
        early_stopping_min_delta=0.001, early_stopping_use_ema=USE_EMA,
        use_ema=USE_EMA, amp=AMP,
        run_test=False, progress_bar=True, tensorboard=True,
        wandb=False,                       # rfdetr's own W&B is off; we log to WANDB_DIR ourselves
        resume=args.resume, device="cuda",
    )
    if IS_MAIN:
        wandb.init(project=WANDB_PROJECT, name=run_name, dir=str(WANDB_DIR),
                   config={**train_kwargs, "model": "RFDETRSegMedium", "resolution": 432,
                           "pretrained": str(PRETRAINED), "num_gpus": WORLD_SIZE,
                           "effective_batch": BATCH_SIZE * WORLD_SIZE * GRAD_ACCUM, "gradient_checkpointing": GRAD_CKPT})

    model = RFDETRSegMedium(pretrain_weights=str(PRETRAINED), gradient_checkpointing=GRAD_CKPT)
    if GRAD_CKPT:
        # rfdetr enables checkpointing through transformers, which uses the old "reentrant" mode. That mode
        # breaks multi-GPU DDP ("marked ready twice"). Non-reentrant mode: same maths, same memory saving.
        import functools, torch.utils.checkpoint as _ckpt
        n_ckpt = 0
        for _m in model.model.model.modules():
            if getattr(_m, "gradient_checkpointing", False) and hasattr(_m, "_gradient_checkpointing_func"):
                _m._gradient_checkpointing_func = functools.partial(_ckpt.checkpoint, use_reentrant=False)
                n_ckpt += 1
        assert n_ckpt > 0, "gradient checkpointing module not found"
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
