"""Runs only where paddleocr is installed (paddle container): real models on a synthetic line."""
import cv2
import numpy as np
import pytest

paddleocr = pytest.importorskip("paddleocr")


def test_paddle_rec_english_line(cfg):
    from ocrsaai.voters.paddle_rec import PaddleRec
    rec = PaddleRec(cfg["bakeoff"]["ppocr"], cfg["detect"]["device"], cfg["detect"].get("paddle_kwargs"))
    img = np.full((64, 600, 3), 255, np.uint8)
    cv2.putText(img, "Agentic AI 2026", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    (text, score, model), = rec.recognize([img])
    assert "Agentic" in text and score > 0.5
