"""Document and handwriting image preprocessing utilities.

Designed for both clean benchmark datasets (IAM, MathWriting, PubTabNet) and
real-world smartphone camera photos of handwritten exam papers (shadows, skew,
uneven lighting, ruled paper).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreprocessConfig:
    """Configuration for document image preprocessing."""

    apply_shadow_removal: bool = True
    apply_clahe: bool = True
    apply_deskew: bool = True
    apply_denoise: bool = True
    min_pixels: int = 100352   # 128 * 28 * 28
    max_pixels: int = 401408   # 512 * 28 * 28
    trocr_target_height: int = 384


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to an OpenCV BGR uint8 array."""
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR array to an RGB PIL Image."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def remove_shadows(bgr: np.ndarray) -> np.ndarray:
    """Normalize uneven paper illumination using morphological background division."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ksize = max(15, (min(h, w) // 20) | 1)
    ksize = min(ksize, 101)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (ksize, ksize), 0)
    background = np.clip(background.astype(np.float32), 1.0, 255.0)

    normalized = (gray.astype(np.float32) / background) * 255.0
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)
    return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)


def enhance_contrast_clahe(gray: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to ink strokes."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(gray)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate document tilt angle in degrees using foreground bounding box orientation."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Dilate slightly horizontally so words form connected lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    coords = np.column_stack(np.where(dilated > 0))
    if len(coords) < 50:
        return 0.0

    # cv2.minAreaRect expects (x, y) order
    points = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(points)
    angle = rect[-1]
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) > max_angle or abs(angle) < 0.4:
        return 0.0
    return float(angle)


def rotate_image_white_bg(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center while filling exposed corners with white."""
    if abs(angle_deg) < 1e-3:
        return img
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border_val = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def trim_margins(gray: np.ndarray, pad: int = 16) -> np.ndarray:
    """Crop excess white margins around handwritten content safely."""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 20:
        return gray
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    h, w = gray.shape[:2]
    y0 = max(0, int(y_min) - pad)
    x0 = max(0, int(x_min) - pad)
    y1 = min(h, int(y_max) + pad + 1)
    x1 = min(w, int(x_max) + pad + 1)
    return gray[y0:y1, x0:x1]


def smart_resize_for_vlm(
    image: Image.Image,
    min_pixels: int = 100352,
    max_pixels: int = 401408,
    factor: int = 28,
) -> Image.Image:
    """Resize image preserving aspect ratio and rounding dimensions to Qwen2-VL's patch factor."""
    w, h = image.size
    w = max(w, factor)
    h = max(h, factor)

    pixels = w * h
    scale = 1.0
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
    elif pixels < min_pixels:
        scale = math.sqrt(min_pixels / pixels)

    new_w = max(factor, int(round((w * scale) / factor) * factor))
    new_h = max(factor, int(round((h * scale) / factor) * factor))

    # Re-clamp if rounding pushed past max_pixels
    while new_w * new_h > max_pixels and (new_w > factor or new_h > factor):
        if new_w >= new_h and new_w > factor:
            new_w -= factor
        elif new_h > factor:
            new_h -= factor
        else:
            break

    if (new_w, new_h) != image.size:
        return image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return image


def segment_text_lines(
    image: Image.Image,
    min_line_height: int = 16,
    energy_ratio_threshold: float = 0.03,
    pad_y: int = 6,
) -> List[Image.Image]:
    """Segment a multi-line handwritten page into individual line crops via horizontal projection.

    Used primarily for the TrOCR specialist baseline on multi-line essays.
    """
    bgr = pil_to_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Sum foreground pixels across each row and smooth slightly
    projection = binary.sum(axis=1).astype(np.float32) / 255.0
    if projection.max() <= 0:
        return [image]

    kernel_size = max(3, min(11, (gray.shape[0] // 80) | 1))
    smoothed = np.convolve(
        projection, np.ones(kernel_size, dtype=np.float32) / kernel_size, mode="same"
    )
    thresh = smoothed.max() * energy_ratio_threshold

    lines: List[Tuple[int, int]] = []
    in_line = False
    start_y = 0
    for y, val in enumerate(smoothed):
        if val > thresh and not in_line:
            in_line = True
            start_y = y
        elif val <= thresh and in_line:
            in_line = False
            if y - start_y >= min_line_height:
                lines.append((start_y, y))
    if in_line and len(smoothed) - start_y >= min_line_height:
        lines.append((start_y, len(smoothed)))

    if not lines:
        return [image]

    h, w = gray.shape
    crops: List[Image.Image] = []
    for y0, y1 in lines:
        crop = image.crop((0, max(0, y0 - pad_y), w, min(h, y1 + pad_y)))
        crops.append(crop)
    return crops


class DocumentPreprocessor:
    """End-to-end preprocessing pipeline for handwritten OCR inputs."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()

    def process(self, image: Image.Image, for_vlm: bool = True) -> Image.Image:
        """Clean, enhance, deskew, and resize an input image for OCR."""
        bgr = pil_to_bgr(image)

        if self.config.apply_shadow_removal:
            bgr = remove_shadows(bgr)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if self.config.apply_denoise:
            gray = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)

        if self.config.apply_clahe:
            gray = enhance_contrast_clahe(gray, clip_limit=2.0)

        if self.config.apply_deskew:
            angle = estimate_skew_angle(gray)
            if abs(angle) > 0.0:
                gray = rotate_image_white_bg(gray, angle)

        # Convert back to clean 3-channel RGB PIL image
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        out = Image.fromarray(rgb)

        if for_vlm:
            out = smart_resize_for_vlm(
                out,
                min_pixels=self.config.min_pixels,
                max_pixels=self.config.max_pixels,
            )
        return out
