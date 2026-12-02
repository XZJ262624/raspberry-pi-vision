"""Shared EMNIST/camera preprocessing and compact HOG + linear SVM inference."""
from pathlib import Path
import cv2
import numpy as np

HOG = cv2.HOGDescriptor((28, 28), (14, 14), (7, 7), (7, 7), 9)


def normalize_ink(ink):
    """White handwriting on black -> aspect-preserved, mass-centred 28x28."""
    mask = (ink > 30).astype(np.uint8)
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    crop = ink[y:y+h, x:x+w]
    scale = 20.0 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    ox, oy = (28-width)//2, (28-height)//2
    canvas[oy:oy+height, ox:ox+width] = crop
    moments = cv2.moments(canvas)
    if moments["m00"]:
        dx = 13.5 - moments["m10"] / moments["m00"]
        dy = 13.5 - moments["m01"] / moments["m00"]
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, dx], [0, 1, dy]]), (28, 28))
    return canvas


def feature(ink):
    normalized = normalize_ink(ink)
    if normalized is None:
        return None
    return HOG.compute(normalized).ravel()


def camera_ink(bgr):
    """Single dark letter on plain light paper; reject empty/overfilled crops."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 5:
        return None
    # Divide out slow illumination/shadows before thresholding.
    background = cv2.GaussianBlur(gray, (0, 0), 15)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    _, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    cleaned = np.zeros_like(ink)
    area_min = max(4, ink.size * 0.001)
    for index in range(1, n):
        x, y, w, h, area = stats[index]
        # Paper edges and shadows touching the ROI border are not a letter.
        if area >= area_min and x > 0 and y > 0 and x+w < ink.shape[1] and y+h < ink.shape[0]:
            cleaned[labels == index] = 255
    fraction = np.count_nonzero(cleaned) / cleaned.size
    if not 0.005 <= fraction <= 0.45:
        return None
    return cleaned


class LetterModel:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as data:
            self.weights = data["weights"]
            self.bias = data["bias"]
            self.classes = data["classes"]

    def predict_ink(self, ink):
        vector = feature(ink)
        if vector is None:
            return []
        scores = self.weights @ vector + self.bias
        order = np.argsort(scores)[::-1][:3]
        return [{"letter": chr(64 + int(self.classes[i])), "score": round(float(scores[i]), 4)} for i in order]
