from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.services import plate_recovery
from app.services.video_quality import measure_frame_quality


class PlateRecoveryTests(unittest.TestCase):
    def test_quality_metrics_measure_dark_blurred_frame(self) -> None:
        frame = np.full((32, 64, 3), 20, dtype=np.uint8)
        metrics = measure_frame_quality(frame)

        self.assertEqual(metrics["width"], 64)
        self.assertEqual(metrics["height"], 32)
        self.assertEqual(metrics["brightness_mean"], 20.0)
        self.assertEqual(metrics["blur_laplacian_variance"], 0.0)
        self.assertEqual(metrics["overexposed_fraction"], 0.0)

    def test_enhancement_is_opt_in_and_keeps_original_candidate(self) -> None:
        crop = np.full((24, 64, 3), 30, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as cache_dir:
            with patch.object(plate_recovery, "PLATE_ENHANCEMENT_CACHE_DIR", Path(cache_dir)):
                baseline = plate_recovery.enhancement_candidates(crop, enabled=False)
                recovered = plate_recovery.enhancement_candidates(crop, enabled=True)

        self.assertEqual([item["variant"] for item in baseline], ["original"])
        self.assertEqual(recovered[0]["variant"], "original")
        self.assertTrue(any("clahe" in item["operations"] for item in recovered))
        self.assertTrue(any(item["variant"] == "upscaled_cubic" for item in recovered))
        self.assertEqual(crop.shape, (24, 64, 3))

    def test_plate_format_validation(self) -> None:
        self.assertTrue(plate_recovery.validate_plate_format("MH12AB1234"))
        self.assertTrue(plate_recovery.validate_plate_format("22BH1234AA"))
        self.assertFalse(plate_recovery.validate_plate_format("MH12AB12"))

    def test_no_reading_returns_unable_to_recognize(self) -> None:
        result = plate_recovery.temporal_vote([], min_agreeing_frames=2)

        self.assertEqual(result["status"], "Unable to recognize")
        self.assertIsNone(result["final_text"])

    def test_single_reading_needs_review(self) -> None:
        result = plate_recovery.temporal_vote(
            [{"text": "MH12AB1234", "confidence": 0.95, "frame": 10, "variant": "original"}],
            min_agreeing_frames=2,
        )

        self.assertEqual(result["final_text"], "MH12AB1234")
        self.assertEqual(result["status"], "Needs review")
        self.assertEqual(result["agreeing_frames"], 1)

    def test_agreement_across_frames_can_reach_high_confidence(self) -> None:
        result = plate_recovery.temporal_vote(
            [
                {"text": "MH12AB1234", "confidence": 0.92, "frame": 10, "variant": "original"},
                {"text": "MH12AB1234", "confidence": 0.87, "frame": 14, "variant": "clahe"},
            ],
            min_agreeing_frames=2,
        )

        self.assertEqual(result["status"], "High confidence")
        self.assertEqual(result["agreeing_frames"], 2)

    def test_disagreement_and_same_frame_variants_need_review(self) -> None:
        disagreement = plate_recovery.temporal_vote(
            [
                {"text": "MH12AB1234", "confidence": 0.9, "frame": 10, "variant": "original"},
                {"text": "MH12AC1234", "confidence": 0.9, "frame": 11, "variant": "original"},
            ],
            min_agreeing_frames=2,
        )
        same_frame = plate_recovery.temporal_vote(
            [
                {"text": "MH12AB1234", "confidence": 0.9, "frame": 10, "variant": "original"},
                {"text": "MH12AB1234", "confidence": 0.99, "frame": 10, "variant": "clahe"},
            ],
            min_agreeing_frames=2,
        )

        self.assertEqual(disagreement["status"], "Needs review")
        self.assertIn(disagreement["final_text"], [row["text"] for row in disagreement["candidates"]])
        self.assertEqual(same_frame["status"], "Needs review")
        self.assertEqual(same_frame["agreeing_frames"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
