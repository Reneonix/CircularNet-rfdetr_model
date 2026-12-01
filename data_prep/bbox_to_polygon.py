import sys
from pathlib import Path
from ultralytics.data.converter import yolo_bbox2segment

SRC, SEG = Path(sys.argv[1]), Path(sys.argv[2])
for folder in sorted(p.name for p in SRC.iterdir() if p.is_dir()):
    print("==>", folder)
    yolo_bbox2segment(im_dir=str(SRC/folder/"images"), save_dir=str(SEG/folder/"labels"),
                      sam_model="sam2.1_b.pt", device=0)
