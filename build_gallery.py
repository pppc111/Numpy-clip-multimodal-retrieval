"""Encode the ten local image/text pairs once and save aligned gallery data."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from clip import CLIP
from retrieval import DEMO_ROOT, GALLERY_ROOT


def main():
    cases = json.loads((DEMO_ROOT / "cases.json").read_text(encoding="utf-8"))
    rows = cases["gallery"]
    fields = ("article_id", "image", "caption", "headline", "text")
    records = [{field: row[field] for field in fields} for row in rows]
    model = CLIP()

    # Both matrices and JSON use the exact same row order.
    images = []
    for index, row in enumerate(records, 1):
        images.append(model.encode_image(DEMO_ROOT / row["image"])[0])
        print(f"Encoded image {index}/{len(records)}", flush=True)
    texts = model.encode_text([row["text"] for row in records])
    records_bytes = (json.dumps(records, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    GALLERY_ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=GALLERY_ROOT) as temp:
        stage = Path(temp)
        (stage / "records.json").write_bytes(records_bytes)
        np.savez_compressed(
            stage / "features.npz",
            img_features=np.stack(images),
            text_features=texts,
            records_sha256=hashlib.sha256(records_bytes).hexdigest(),
        )
        for name in ("records.json", "features.npz"):
            (stage / name).replace(GALLERY_ROOT / name)
    print(f"Gallery ready: {len(records)} rows, two {texts.shape} feature matrices.")


if __name__ == "__main__":
    main()
