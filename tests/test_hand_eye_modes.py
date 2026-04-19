import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from robovision.calibration.hand_eye import (
    compute_reprojection_error,
    run_calibration,
)
from robovision.geometry.transforms import matrix_to_pose
from scripts import auto_handeye_collect
from scripts import run_handeye_calib
from scripts.run_handeye_calib import resolve_default_paths


def _make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class HandEyeModeTest(unittest.TestCase):
    def _synthetic_eye_to_hand_data(self):
        rng = np.random.default_rng(8)
        T_base_cam = _make_T(
            Rotation.from_euler("ZYX", [25.0, -10.0, 6.0], degrees=True).as_matrix(),
            np.array([120.0, -340.0, 860.0]),
        )
        T_gripper_target = _make_T(
            Rotation.from_euler("ZYX", [-4.0, 3.0, 8.0], degrees=True).as_matrix(),
            np.array([35.0, -20.0, 55.0]),
        )

        robot_data = []
        cam_data = []
        for _ in range(18):
            T_base_gripper = _make_T(
                Rotation.random(random_state=rng).as_matrix(),
                rng.normal(size=3) * 180.0 + np.array([400.0, -200.0, 300.0]),
            )
            T_cam_target = np.linalg.inv(T_base_cam) @ T_base_gripper @ T_gripper_target
            robot_data.append(matrix_to_pose(T_base_gripper, euler_order="ZYX"))
            cam_data.append(matrix_to_pose(T_cam_target, euler_order="ZYX"))
        return T_base_cam, cam_data, robot_data

    def test_eye_to_hand_mode_returns_base_from_camera(self):
        T_base_cam, cam_data, robot_data = self._synthetic_eye_to_hand_data()

        result = run_calibration(
            cam_data=cam_data,
            robot_data=robot_data,
            mode="eye-to-hand",
            method="tsai",
        )

        np.testing.assert_allclose(result.to_matrix_4x4(), T_base_cam, atol=1e-6)
        self.assertEqual("eye-to-hand", result.mode)
        self.assertEqual("base_from_cam", result.transform_name)

    def test_eye_to_hand_error_uses_fixed_target_in_gripper_frame(self):
        T_base_cam, cam_data, robot_data = self._synthetic_eye_to_hand_data()
        result = run_calibration(cam_data=cam_data, robot_data=robot_data, mode="eye-to-hand")

        mean_pos, std_pos, avg_error, positions = compute_reprojection_error(
            result.R_cam2gripper,
            result.t_cam2gripper,
            result.R_gripper2base_list,
            result.t_gripper2base_list,
            result.R_target2cam_list,
            result.t_target2cam_list,
            mode="eye-to-hand",
        )

        self.assertEqual((18, 3), positions.shape)
        self.assertLess(avg_error, 1e-6)
        np.testing.assert_allclose(std_pos, np.zeros(3), atol=1e-6)

    def test_run_script_defaults_keep_eye_to_hand_files_separate(self):
        args = SimpleNamespace(
            mode="eye-to-hand",
            board=None,
            robot=None,
            output=None,
        )

        resolve_default_paths(args)

        self.assertEqual("data/handeye_eye_to_hand/board_to_cam.txt", args.board)
        self.assertEqual("data/handeye_eye_to_hand/robot_tcp.txt", args.robot)
        self.assertEqual("data/handeye_eye_to_hand/base_from_cam_result.txt", args.output)

    def test_run_script_defaults_keep_eye_in_hand_files_separate(self):
        args = SimpleNamespace(
            mode="eye-in-hand",
            board=None,
            robot=None,
            output=None,
        )

        resolve_default_paths(args)

        self.assertEqual("data/handeye_eye_in_hand/board_to_cam.txt", args.board)
        self.assertEqual("data/handeye_eye_in_hand/robot_tcp.txt", args.robot)
        self.assertEqual("data/handeye_eye_in_hand/hand_eye_result.txt", args.output)

    def test_auto_collect_defaults_keep_eye_to_hand_files_separate(self):
        args = auto_handeye_collect.parse_args(["--mode", "eye-to-hand", "--dry-run"])

        auto_handeye_collect.resolve_default_paths(args)

        self.assertEqual("data/handeye_eye_to_hand/board_to_cam.txt", args.board_output)
        self.assertEqual("data/handeye_eye_to_hand/robot_tcp.txt", args.robot_output)

    def test_auto_collect_defaults_keep_eye_in_hand_files_separate(self):
        args = auto_handeye_collect.parse_args(["--mode", "eye-in-hand", "--dry-run"])

        auto_handeye_collect.resolve_default_paths(args)

        self.assertEqual("data/handeye_eye_in_hand/board_to_cam.txt", args.board_output)
        self.assertEqual("data/handeye_eye_in_hand/robot_tcp.txt", args.robot_output)

    def test_auto_collect_allows_explicit_output_override(self):
        args = auto_handeye_collect.parse_args([
            "--mode",
            "eye-to-hand",
            "--board-output",
            "tmp/board.txt",
            "--robot-output",
            "tmp/robot.txt",
        ])

        auto_handeye_collect.resolve_default_paths(args)

        self.assertEqual("tmp/board.txt", args.board_output)
        self.assertEqual("tmp/robot.txt", args.robot_output)

    def test_auto_collect_requires_mode(self):
        with self.assertRaises(SystemExit):
            auto_handeye_collect.parse_args(["--dry-run"])

    def test_run_script_requires_mode(self):
        with mock.patch("sys.argv", ["run_handeye_calib.py", "--no-save"]):
            with self.assertRaises(SystemExit):
                run_handeye_calib.parse_args()


if __name__ == "__main__":
    unittest.main()
