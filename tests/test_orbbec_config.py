import unittest
from types import SimpleNamespace

from robovision.cameras.orbbec import _find_stream_profile, _parse_ob_format
from robovision.config.loader import CameraConfig, CameraStreamConfig


class _Profile:
    def __init__(self, width, height, fmt, fps):
        self._width = width
        self._height = height
        self._fmt = fmt
        self._fps = fps

    def get_width(self):
        return self._width

    def get_height(self):
        return self._height

    def get_format(self):
        return self._fmt

    def get_fps(self):
        return self._fps


class _ProfileList:
    def __init__(self, profiles):
        self._profiles = profiles

    def __len__(self):
        return len(self._profiles)

    def get_stream_profile_by_index(self, idx):
        return self._profiles[idx]

    def get_default_video_stream_profile(self):
        return self._profiles[0]


class OrbbecConfigTest(unittest.TestCase):
    def test_camera_config_preserves_orbbec_stream_settings(self):
        raw = {
            "name": "orbbec_335lg",
            "type": "orbbec",
            "intrinsics": SimpleNamespace(),
            "connection": None,
            "network": None,
            "color": {"width": 1280, "height": 800, "format": "MJPG", "fps": 15},
            "depth": {
                "width": 1280,
                "height": 800,
                "format": "Y16",
                "fps": 15,
                "align_to_color": True,
                "align_mode": "SW_MODE",
                "min_depth_mm": 100,
                "max_depth_mm": 1200,
            },
        }

        cfg = CameraConfig.from_dict(raw)

        self.assertIsInstance(cfg.color, CameraStreamConfig)
        self.assertEqual(1280, cfg.color.width)
        self.assertEqual("MJPG", cfg.color.format)
        self.assertEqual("SW_MODE", cfg.depth.align_mode)
        self.assertEqual(1200, cfg.depth.max_depth_mm)

    def test_find_stream_profile_prefers_configured_resolution_format_and_fps(self):
        profiles = _ProfileList([
            _Profile(640, 480, "MJPG", 30),
            _Profile(1280, 800, "MJPG", 15),
        ])

        found = _find_stream_profile(profiles, width=1280, height=800, fmt="MJPG", fps=15)

        self.assertEqual(1280, found.get_width())
        self.assertEqual(800, found.get_height())
        self.assertEqual(15, found.get_fps())

    def test_parse_ob_format_returns_named_sdk_format(self):
        sdk = SimpleNamespace(OBFormat=SimpleNamespace(MJPG="sdk-mjpg", Y16="sdk-y16"))

        self.assertEqual("sdk-mjpg", _parse_ob_format(sdk, "MJPG"))
        self.assertEqual("sdk-y16", _parse_ob_format(sdk, "Y16"))


if __name__ == "__main__":
    unittest.main()
