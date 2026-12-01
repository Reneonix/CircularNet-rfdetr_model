"""Evaluate a trained CircularNet model on a dataset split it never trained on (default: test).

    python eval_split.py                 # full test split
    python eval_split.py --limit 20      # quick check on 20 images
"""
import os, json, shutil, random, argparse, warnings
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path
import rfdetr.main as rf_main
from rfdetr import RFDETRSegMedium

ROOT = Path.home() / "Projects/CircularNet"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ROOT / "Model/rfdetr-seg-medium-432-v1/checkpoint_best_total.pth"))
ap.add_argument("--split", default="test", choices=["test", "valid"])
ap.add_argument("--limit", type=int, default=0, help="evaluate only N random images (quick check)")
args = ap.parse_args()

model_path = Path(args.model)
src = ROOT / "datasets/AGI_Polygon_COCO" / args.split
out_dir = model_path.parent / (f"eval_{args.split}" + (f"_{args.limit}" if args.limit else ""))

# rfdetr's eval mode always reads the "valid" folder, so build a small view where valid/ (and train/) = the split
view = ROOT / f"datasets/_eval_view_{args.split}"
if view.exists():
    shutil.rmtree(view)                       # only links live here; real images are untouched
view.mkdir(parents=True)
if args.limit:
    d = json.load(open(src / "_annotations.coco.json"))
    imgs = random.Random(0).sample(d["images"], args.limit)
    ids = {i["id"] for i in imgs}
    (view / "valid").mkdir()
    for i in imgs:
        os.link(src / i["file_name"], view / "valid" / i["file_name"])
    d = {**d, "images": imgs, "annotations": [a for a in d["annotations"] if a["image_id"] in ids]}
    (view / "valid" / "_annotations.coco.json").write_text(json.dumps(d))
    (view / "train").symlink_to(view / "valid")
else:
    (view / "valid").symlink_to(src)
    (view / "train").symlink_to(src)

captured = {}
_orig_evaluate = rf_main.evaluate
def _evaluate_and_keep(*a, **k):
    stats, coco_eval = _orig_evaluate(*a, **k)
    captured["stats"] = stats
    return stats, coco_eval
rf_main.evaluate = _evaluate_and_keep

out_dir.mkdir(parents=True, exist_ok=True)
model = RFDETRSegMedium(pretrain_weights=str(model_path))
model.train(dataset_dir=str(view), output_dir=str(out_dir), eval=True, resume=str(model_path),
            epochs=1, batch_size=4, grad_accum_steps=1, num_workers=12, device="cuda",
            num_select=200, early_stopping=False, tensorboard=False, wandb=False, run_test=False)

s = captured["stats"]
names = ["mAP50_95", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large"]
summary = {"model": str(model_path), "split": args.split, "images": args.limit or "all",
           "mask": dict(zip(names, s["coco_eval_masks"][:6])), "box": dict(zip(names, s["coco_eval_bbox"][:6])),
           "per_class_mask": s.get("results_json_masks", {}).get("class_map")}
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
shutil.rmtree(view)

print("\n================ RESULT:", args.split.upper(), "================")
print(f"MASK mAP50-95 {summary['mask']['mAP50_95']:.4f} | mAP50 {summary['mask']['mAP50']:.4f}")
print(f"BOX  mAP50-95 {summary['box']['mAP50_95']:.4f} | mAP50 {summary['box']['mAP50']:.4f}")
for c in summary["per_class_mask"] or []:
    print(f"  {c['class']:10s} mAP50-95 {c['map@50:95']:.4f}  P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1_score']:.3f}")
print("Saved:", out_dir / "summary.json")
