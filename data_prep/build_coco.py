import json, os, sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CLASSES = ["Ferrous", "plastic", "Stone", "Ceramic", "glass"]
VALID_VIDEOS = {"video8", "video9"}

def area(xs, ys):
    return abs(sum(xs[i]*ys[i-1] - xs[i-1]*ys[i] for i in range(len(xs)))) / 2

cats = [{"id": 0, "name": "waste", "supercategory": "none"}] + \
       [{"id": i+1, "name": n, "supercategory": "waste"} for i, n in enumerate(CLASSES)]
coco = {s: {"images": [], "annotations": [], "categories": cats} for s in ("train", "valid")}
img_id = ann_id = 0

for folder in sorted(p.name for p in SRC.iterdir() if p.is_dir()):
    for js in sorted((SRC/folder/"labels").glob("*.json")):
        d = json.load(open(js))
        img = SRC/folder/"images"/Path(d["imagePath"]).name
        split = "valid" if js.stem.split("_")[0] in VALID_VIDEOS else "train"
        name = f"{folder}_{img.name}"
        dst = OUT/split/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(img, dst)
        img_id += 1
        coco[split]["images"].append({"id": img_id, "file_name": name,
                                      "width": d["imageWidth"], "height": d["imageHeight"]})
        for s in d["shapes"]:
            xs = [p[0] for p in s["points"]]; ys = [p[1] for p in s["points"]]
            x0, y0 = min(xs), min(ys)
            ann_id += 1
            coco[split]["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": CLASSES.index(s["label"]) + 1,
                "segmentation": [[c for xy in zip(xs, ys) for c in xy]],
                "bbox": [x0, y0, max(xs)-x0, max(ys)-y0],
                "area": area(xs, ys), "iscrowd": 0})

for s, d in coco.items():
    (OUT/s/"_annotations.coco.json").write_text(json.dumps(d))
    print(f"{s}: {len(d['images'])} images, {len(d['annotations'])} objects")
if not (OUT/"test").exists():
    os.symlink("valid", OUT/"test")
