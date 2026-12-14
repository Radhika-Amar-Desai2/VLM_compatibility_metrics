"""Calibration data: random image-text pairs from LLaVA-1.5 alignment data (LCS-558K)."""
import json
import random
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

LCS_JSON = "/data/radhika/OCL-VQA/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json"
LCS_IMAGES = "/data/radhika/OCL-VQA/LLaVA-Pretrain/images"


def load_pairs(n: int, seed: int, json_path: str = LCS_JSON, image_dir: str = LCS_IMAGES):
    """Returns (PIL images, captions); images are held in RAM so every encoder reuses them."""
    with open(json_path) as f:
        records = json.load(f)
    rng = random.Random(seed)
    records = rng.sample(records, n)
    captions = [r["conversations"][1]["value"] for r in records]
    paths = [f"{image_dir}/{r['image']}" for r in records]

    def _open(p):
        with Image.open(p) as im:
            return im.convert("RGB")

    with ThreadPoolExecutor(16) as ex:
        images = list(ex.map(_open, paths))
    return images, captions
