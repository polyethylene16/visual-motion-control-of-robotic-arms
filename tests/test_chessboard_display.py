import types
import unittest

import numpy as np

from robovision.cameras.base import CameraIntrinsics
from scripts import collect_handeye_data


class ChessboardDisplayTest(unittest.TestCase):
    def test_scale_intrinsics_matches_resized_chessboard_display(self):
        intrinsics = CameraIntrinsics(
            camera_matrix=np.array(
                [
                    [1000.0, 0.0, 640.0],
                    [0.0, 900.0, 360.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            dist_coeffs=np.zeros(5),
            width=1280,
            height=720,
            name="cam",
        )

        scaled = collect_handeye_data.scale_intrinsics_for_display(
            intrinsics, 0.5, 0.5, 640, 360
        )

        np.testing.assert_allclose(
            scaled.camera_matrix,
            np.array(
                [
                    [500.0, 0.0, 320.0],
                    [0.0, 450.0, 180.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
        )
        self.assertEqual((640, 360), (scaled.width, scaled.height))

    def test_scale_chessboard_result_scales_corners_only(self):
        result = {
            "corners": np.array([[[10.0, 20.0]], [[30.0, 40.0]]], dtype=np.float32),
            "tvec": np.array([[1.0], [2.0], [3.0]]),
        }

        scaled = collect_handeye_data.scale_chessboard_result_for_display(
            result, 0.5, 0.25
        )

        np.testing.assert_allclose(scaled["corners"], [[[5.0, 5.0]], [[15.0, 10.0]]])
        self.assertEqual(np.float32, scaled["corners"].dtype)
        self.assertEqual((2, 1, 2), scaled["corners"].shape)
        np.testing.assert_allclose(scaled["tvec"], result["tvec"])

    def test_tcp_pose_to_mm_converts_keba_meters_and_preserves_jaka_millimeters(self):
        keba_cfg = types.SimpleNamespace(tcp_position_unit="m")
        jaka_cfg = types.SimpleNamespace(tcp_position_unit="mm")

        self.assertEqual(
            [240.0, -830.0, 320.0, 1.0, 2.0, 3.0],
            collect_handeye_data.tcp_pose_to_mm((0.24, -0.83, 0.32, 1.0, 2.0, 3.0), keba_cfg),
        )
        self.assertEqual(
            [240.0, -830.0, 320.0, 1.0, 2.0, 3.0],
            collect_handeye_data.tcp_pose_to_mm((240.0, -830.0, 320.0, 1.0, 2.0, 3.0), jaka_cfg),
        )


if __name__ == "__main__":
    unittest.main()
