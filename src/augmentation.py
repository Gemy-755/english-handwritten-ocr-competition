"""Handwriting-specific data augmentation pipeline.

Simulates real-world exam paper variations: handwriting slant/shear, mild camera
rotation and perspective warp, ruled/grid notebook backgrounds, uneven lighting,
and pen stroke thickness variation.
"""

from __future__ import annotations

from dataclasses import dataclass
import random

import cv2
import numpy as np
from PIL import Image

from src.preprocessing import bgr_to_pil, pil_to_bgr


@dataclass
class AugmentationConfig:
    """Configuration for handwriting data augmentation."""

    enabled: bool = True
    prob: float = 0.75
    max_rotation_deg: float = 3.5
    max_shear_deg: float = 6.0
    ruled_paper_prob: float = 0.35
    shadow_gradient_prob: float = 0.40
    perspective_prob: float = 0.30
    stroke_morph_prob: float = 0.25


class HandwritingAugmentor:
    """Applies realistic domain augmentations to handwritten images during training."""

    def __init__(self, config: AugmentationConfig | None = None, seed: int = 42) -> None:
        self.config = config or AugmentationConfig()
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def _random_affine(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        angle = self.rng.uniform(-self.config.max_rotation_deg, self.config.max_rotation_deg)
        shear = np.deg2rad(
            self.rng.uniform(-self.config.max_shear_deg, self.config.max_shear_deg)
        )

        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        shear_mat = np.array([[1.0, np.tan(shear), 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        # Combine rotation and horizontal shear around center
        rot_3x3 = np.vstack([rot_mat, [0.0, 0.0, 1.0]])
        shear_3x3 = np.vstack([shear_mat, [0.0, 0.0, 1.0]])
        combined = (shear_3x3 @ rot_3x3)[:2]

        return cv2.warpAffine(
            bgr,
            combined,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    def _random_perspective(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if h < 20 or w < 20:
            return bgr
        dx = w * 0.025
        dy = h * 0.04
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32(
            [
                [self.rng.uniform(0, dx), self.rng.uniform(0, dy)],
                [w - self.rng.uniform(0, dx), self.rng.uniform(0, dy)],
                [w - self.rng.uniform(0, dx), h - self.rng.uniform(0, dy)],
                [self.rng.uniform(0, dx), h - self.rng.uniform(0, dy)],
            ]
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(
            bgr,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    def _add_ruled_lines(self, bgr: np.ndarray) -> np.ndarray:
        """Overlay faint horizontal ruled lines to simulate lined notebook paper."""
        out = bgr.copy()
        h, w = out.shape[:2]
        spacing = self.rng.randint(28, 52)
        offset = self.rng.randint(8, spacing)
        line_color = (
            self.rng.randint(175, 215),
            self.rng.randint(185, 225),
            self.rng.randint(205, 235),
        )
        overlay = out.copy()
        for y in range(offset, h, spacing):
            cv2.line(overlay, (0, y), (w, y), line_color, thickness=1)
        alpha = self.rng.uniform(0.25, 0.50)
        return cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)

    def _add_shadow_gradient(self, bgr: np.ndarray) -> np.ndarray:
        """Apply a smooth directional illumination gradient mimicking camera shadow."""
        h, w = bgr.shape[:2]
        x = np.linspace(0, 1, w, dtype=np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)

        angle = self.rng.uniform(0, 2 * np.pi)
        grad = np.cos(angle) * xx + np.sin(angle) * yy
        grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
        darkness = self.rng.uniform(0.72, 0.90)
        illum = darkness + (1.0 - darkness) * grad
        shaded = bgr.astype(np.float32) * illum[..., None]
        return np.clip(shaded, 0, 255).astype(np.uint8)

    def _random_stroke_morph(self, bgr: np.ndarray) -> np.ndarray:
        """Slightly thicken (erode bright bg) or thin (dilate bright bg) pen strokes."""
        kernel = np.ones((2, 2), np.uint8)
        if self.rng.random() < 0.5:
            return cv2.erode(bgr, kernel, iterations=1)
        return cv2.dilate(bgr, kernel, iterations=1)

    def _add_sensor_noise(self, bgr: np.ndarray) -> np.ndarray:
        sigma = self.rng.uniform(2.0, 8.0)
        noise = self.np_rng.normal(0.0, sigma, bgr.shape).astype(np.float32)
        noisy = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return noisy

    def __call__(self, image: Image.Image) -> Image.Image:
        """Apply stochastic augmentations and return an augmented RGB PIL image."""
        if not self.config.enabled or self.rng.random() > self.config.prob:
            return image

        bgr = pil_to_bgr(image)
        bgr = self._random_affine(bgr)

        if self.rng.random() < self.config.perspective_prob:
            bgr = self._random_perspective(bgr)

        if self.rng.random() < self.config.stroke_morph_prob:
            bgr = self._random_stroke_morph(bgr)

        if self.rng.random() < self.config.ruled_paper_prob:
            bgr = self._add_ruled_lines(bgr)

        if self.rng.random() < self.config.shadow_gradient_prob:
            bgr = self._add_shadow_gradient(bgr)

        if self.rng.random() < 0.35:
            bgr = self._add_sensor_noise(bgr)

        return bgr_to_pil(bgr)
