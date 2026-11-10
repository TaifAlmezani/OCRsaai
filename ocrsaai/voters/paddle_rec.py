"""PP-OCRv5 recognition, the baseline in the bakeoff (paddle container only).
Each crop is read by every language model in the list and the highest-scoring text is kept."""
from __future__ import annotations

import numpy as np


class PaddleRec:
    def __init__(self, vcfg: dict, device: str, paddle_kwargs: dict | None = None):
        from paddleocr import TextRecognition
        self.batch = int(vcfg.get("batch", 32))
        self.models = [(n, TextRecognition(model_name=n, device=device, **(paddle_kwargs or {}))) for n in vcfg["models"]]
        self.name = "+".join(n for n, _ in self.models)

    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float, str]]:
        if not crops:
            return []
        best: list[tuple[str, float, str]] = [("", -1.0, "")] * len(crops)
        for name, model in self.models:
            outs = list(model.predict(crops, batch_size=self.batch))
            for i, o in enumerate(outs):
                score = float(o["rec_score"])
                if score > best[i][1]:
                    best[i] = (str(o["rec_text"]), score, name)
        return best
