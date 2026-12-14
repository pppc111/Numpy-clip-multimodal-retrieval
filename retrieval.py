"""Load the saved demo gallery and run either direction of retrieval."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DEMO_ROOT = ROOT / "demo_data"
GALLERY_ROOT = ROOT / "gallery"


class Gallery:
    def __init__(self, model):
        try:
            records_bytes = (GALLERY_ROOT / "records.json").read_bytes()
            with np.load(GALLERY_ROOT / "features.npz", allow_pickle=False) as data:
                digest = hashlib.sha256(records_bytes).hexdigest()
                if data["records_sha256"].item() != digest:
                    raise ValueError("Gallery records and features come from different builds.")
                self.images = data["img_features"]
                self.texts = data["text_features"]
        except (OSError, KeyError, ValueError) as error:
            raise RuntimeError("Run 'python -B build_gallery.py' to rebuild the gallery.") from error

        self.records = json.loads(records_bytes)
        self.model = model
        count = len(self.records)
        ids = {row["article_id"] for row in self.records}
        if not count or len(ids) != count:
            raise ValueError("The gallery must contain at least one record and have unique IDs.")
        for array in (self.images, self.texts):
            if array.shape != (count, 512) or not np.isfinite(array).all():
                raise ValueError("Gallery features must be finite arrays of shape [N, 512].")
            if not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5):
                raise ValueError("Each gallery feature must have a unit norm.")

    def search_text(self, query, top_k):
        vector = self.model.encode_text(query)
        scores = self.model.similarity(self.images, vector)[:, 0]
        return self.rank(scores, top_k)

    def search_image(self, path, top_k):
        vector = self.model.encode_image(path)
        scores = self.model.similarity(vector, self.texts)[0]
        return self.rank(scores, top_k)

    def rank(self, scores, top_k):
        # Keep the scores in gallery order for the chart and rank a separate list.
        order = self.model.rank(scores)
        matches = []
        for index in order[:top_k]:
            row = self.records[index].copy()
            row.update(row_number=int(index) + 1, score=float(scores[index]))
            matches.append(row)
        return matches, scores.tolist(), int(order[0])
