"""Download the public sample of 500 COCO 2017 validation photos used by 02_attack.py (the first 200 are used).
The photos are not part of this repository. Usage: python 00_get_coco.py [target folder], then set COCO_DIR."""
import sys, os
from huggingface_hub import snapshot_download
target = sys.argv[1] if len(sys.argv) > 1 else "coco"
snapshot_download("LibreYOLO/coco-val2017-mini500", repo_type="dataset", local_dir=target, allow_patterns=["images/val2017/*"])
print("set COCO_DIR =", os.path.abspath(os.path.join(target, "images", "val2017")))
