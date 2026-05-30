"""
Face quality validation.

Validates that a detected face passes configurable quality gates
(minimum size, detection confidence, and rotation angle) before
it is allowed into the recognition / registration pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import config


@dataclass
class ValidationResult:
    """Outcome of a face-quality check."""

    is_valid: bool = True
    face_width: int = 0
    face_height: int = 0
    confidence: float = 0.0
    rotation_angle: float = 0.0
    reasons: list[str] = field(default_factory=list)


class FaceQualityValidator:
    """Checks whether a detected face is suitable for embedding."""

    def __init__(
        self,
        min_width: int = config.MIN_FACE_WIDTH,
        min_height: int = config.MIN_FACE_HEIGHT,
        min_confidence: float = config.MIN_FACE_CONFIDENCE,
        max_rotation: float = config.MAX_FACE_ROTATION_ANGLE,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.min_confidence = min_confidence
        self.max_rotation = max_rotation

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, face, detection_confidence: float) -> ValidationResult:
        """Run all quality gates against a single ``Face`` object.

        Parameters
        ----------
        face:
            A ``Face`` dict-like object from ``FaceDetector.detect()``.
            Must contain ``bbox`` ([x1, y1, x2, y2]) and ``kps`` (5×2).
        detection_confidence:
            The raw detection score from the YOLO model.

        Returns
        -------
        ValidationResult
            Carries ``is_valid`` plus human-readable ``reasons`` when
            the face fails any gate.
        """
        bbox = face.bbox
        x1, y1, x2, y2 = bbox
        face_width = int(x2 - x1)
        face_height = int(y2 - y1)

        rotation_angle = self._estimate_rotation(face.kps)

        result = ValidationResult(
            face_width=face_width,
            face_height=face_height,
            confidence=round(detection_confidence, 4),
            rotation_angle=round(rotation_angle, 2),
        )

        # Gate 1 — bounding-box size
        if face_width < self.min_width or face_height < self.min_height:
            result.reasons.append(
                f"Face too small ({face_width}x{face_height} px, "
                f"minimum {self.min_width}x{self.min_height})"
            )

        # Gate 2 — detection confidence
        if detection_confidence < self.min_confidence:
            result.reasons.append(
                f"Detection confidence too low ({detection_confidence:.2f}, "
                f"minimum {self.min_confidence:.2f})"
            )

        # Gate 3 — face rotation
        if rotation_angle > self.max_rotation:
            result.reasons.append(
                f"Face rotated too much ({rotation_angle:.1f}°, "
                f"maximum {self.max_rotation:.1f}°)"
            )

        result.is_valid = len(result.reasons) == 0
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_rotation(kps: np.ndarray) -> float:
        """Estimate in-plane rotation from the two eye keypoints.

        The keypoints array follows the standard 5-point layout:
        [left_eye, right_eye, nose, left_mouth, right_mouth].

        Returns the absolute angle in degrees between the inter-ocular
        line and the horizontal.
        """
        if kps is None or len(kps) < 2:
            return 0.0

        left_eye = kps[0]
        right_eye = kps[1]
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]

        angle_rad = math.atan2(dy, dx)
        return abs(math.degrees(angle_rad))
