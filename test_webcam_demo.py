"""Offline regression checks. No camera, preview or voice is opened."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

import webcam_demo as demo


class CameraTests(unittest.TestCase):
    @patch.object(demo, "sleep")
    @patch.object(demo.cv2, "VideoCapture")
    def test_camera_recovers_and_releases(self, capture, _sleep):
        first, second = Mock(), Mock()
        capture.side_effect = [first, second]
        image = np.ones((2, 2, 3), dtype=np.uint8)
        first.read.side_effect = [(False, None), (True, image)] + [(False, None)] * 5
        second.read.return_value = (True, image)
        frames = demo.camera_frames(0, 1280)
        self.assertIs(next(frames)[1], image)
        self.assertIs(next(frames)[1], image)
        frames.close()
        first.release.assert_called_once()
        second.release.assert_called_once()

    @patch.object(demo, "sleep")
    @patch.object(demo.cv2, "VideoCapture")
    def test_camera_failure_is_bounded(self, capture, _sleep):
        capture.return_value.read.return_value = (False, None)
        with self.assertRaisesRegex(RuntimeError, "unavailable after retries"):
            next(demo.camera_frames(0, 1280))
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(capture.return_value.release.call_count, 3)


class SignTests(unittest.TestCase):
    def stroke(self, y):
        a = np.zeros((len(y), 147), np.float32)
        a[:, 11] = 1.6
        a[:, 13] = y
        a[:, [-3, -1]] = 1
        return a

    def test_opposite_strokes(self):
        rising = self.stroke([.82, .67, .55, .45, .36, .25, .03, -.25, -.4, -.32, .2, .66])
        self.assertEqual(demo.time_of_day_motion(rising), "Morning")
        self.assertEqual(demo.time_of_day_motion(rising[::-1]), "Night")
        self.assertIsNone(demo.time_of_day_motion(rising[:4]))
        rising[:, -1] = 0
        self.assertIsNone(demo.time_of_day_motion(rising))

    def test_evening_requires_sideways_sweep_and_stability(self):
        stroke = self.stroke([.8, .6, .4, .3, .2, .1, .2, .35, .42, .5, .62, .74])
        rest = self.stroke([1.6] * 5)
        for sweep, score, expected in ((.5, .92, ["Evening"]), (.05, .92, []), (.5, .4, [])):
            stroke[:, 12] = np.linspace(0, -sweep, len(stroke))
            model = Mock()
            model.predict.side_effect = lambda window, obs: (
                "Evening", score if obs[-1, 13] < .85 else .4)
            stream = demo.SignStream(model)
            words = []
            for i, sample in enumerate(np.vstack([rest, stroke, rest])):
                event = stream.update(i * demo.STEP, sample)
                if event:
                    words.append(event[0])
            self.assertEqual(words, expected)


if __name__ == "__main__":
    unittest.main()
