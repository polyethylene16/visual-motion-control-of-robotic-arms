import unittest

import numpy as np

from robovision.cameras.base import CameraIntrinsics
from robovision.visualization.aruco_overlay import _scale_aruco_result, _scale_intrinsics
from scripts import auto_collect_aruco, collect_aruco_poses, collect_aruco_poses_mecheye


class CollectArucoDisplayScaleTest(unittest.TestCase):
    def test_scale_intrinsics_matches_resized_display(self):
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

        scaled = _scale_intrinsics(intrinsics, 0.5, 0.5, 640, 360)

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

    def test_scale_aruco_result_scales_corner_coordinates_only(self):
        result = {
            2: {
                "filtered_corners": np.array([[10.0, 20.0], [30.0, 40.0]]),
                "raw_corners": np.array([[50.0, 60.0], [70.0, 80.0]]),
                "tvec_m2c": np.array([[1.0], [2.0], [3.0]]),
            }
        }

        scaled = _scale_aruco_result(result, 0.5, 0.25)

        np.testing.assert_allclose(scaled[2]["filtered_corners"], [[5.0, 5.0], [15.0, 10.0]])
        np.testing.assert_allclose(scaled[2]["raw_corners"], [[25.0, 15.0], [35.0, 20.0]])
        np.testing.assert_allclose(scaled[2]["tvec_m2c"], result[2]["tvec_m2c"])

    def test_auto_collect_overlay_pose_converts_mm_to_m(self):
        self.assertEqual(
            [0.1, 0.2, 0.3, 10.0, 20.0, 30.0],
            auto_collect_aruco.tcp_pose_mm_to_overlay_m([100.0, 200.0, 300.0, 10.0, 20.0, 30.0]),
        )
        self.assertIsNone(auto_collect_aruco.tcp_pose_mm_to_overlay_m(None))

    def test_collect_scripts_overlay_pose_converts_mm_to_m(self):
        expected = [0.1, 0.2, 0.3, 10.0, 20.0, 30.0]
        pose_mm = [100.0, 200.0, 300.0, 10.0, 20.0, 30.0]

        self.assertEqual(expected, collect_aruco_poses.tcp_pose_mm_to_overlay_m(pose_mm))
        self.assertEqual(expected, collect_aruco_poses_mecheye.tcp_pose_mm_to_overlay_m(pose_mm))


if __name__ == "__main__":
    unittest.main()
