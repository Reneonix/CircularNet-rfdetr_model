import json, os, sys, cv2, numpy as np
from pathlib import Path

SRC, SEG, OUT = map(Path, sys.argv[1:4])
CLASSES = {0: "Ferrous", 1: "plastic", 2: "Stone", 3: "Ceramic", 4: "glass"}
bad = 0

for folder in sorted(p.name for p in SRC.iterdir() if p.is_dir()):
    img_dir, lbl_dir, prv_dir = OUT/folder/"images", OUT/folder/"labels", OUT/folder/"preview"
    for d in (img_dir, lbl_dir, prv_dir):
        d.mkdir(parents=True, exist_ok=True)

    for img in sorted((SRC/folder/"images").glob("*.png")):
        if not (img_dir/img.name).exists():
            os.link(img, img_dir/img.name)
        im = cv2.imread(str(img)); H, W = im.shape[:2]

        shapes = []
        txt = SEG/folder/"labels"/(img.stem + ".txt")
        for line in (txt.read_text().splitlines() if txt.exists() else []):
            v = line.split()
            if len(v) < 7:
                bad += bool(v); continue
            pts = np.array(v[1:], float).reshape(-1, 2) * [W, H]
            shapes.append({"label": CLASSES[int(v[0])], "points": pts.round(2).tolist(),
                           "group_id": None, "description": "", "shape_type": "polygon", "flags": {}})
            cv2.polylines(im, [pts.astype(np.int32)], True, (0, 255, 0), 1)

        json.dump({"version": "5.4.1", "flags": {}, "shapes": shapes,
                   "imagePath": f"../images/{img.name}", "imageData": None,
                   "imageHeight": H, "imageWidth": W},
                  open(lbl_dir/(img.stem + ".json"), "w"))
        cv2.imwrite(str(prv_dir/(img.stem + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(folder, "done")
print("polygons skipped (SAM gave no outline):", bad)
