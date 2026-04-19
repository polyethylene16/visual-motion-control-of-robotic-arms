import unittest

import numpy as np

from robovision.geometry.transforms import (
    offset_pose_along_tool_axis,
    pose_to_matrix,
    rotation_angle_deg,
)
from scripts.auto_handeye_collect import build_waypoints


class ToolFrameMotionTest(unittest.TestCase):
    def test_offset_pose_along_tool_z_preserves_rotation_and_moves_in_local_z(self):
        pose = [100.0, 200.0, 300.0, 10.0, 20.0, 30.0]

        moved = offset_pose_along_tool_axis(pose, 50.0, axis="z")

        np.testing.assert_allclose(moved[3:], pose[3:], atol=1e-6)

        expected_delta = np.array([
            0.37852231,
            0.01802831,
            0.92541658,
        ]) * 50.0
        np.testing.assert_allclose(
            np.array(moved[:3]) - np.array(pose[:3]),
            expected_delta,
            atol=1e-6,
        )

    def test_auto_handeye_tool_frame_waypoints_translate_along_local_axes(self):
        center = [100.0, 200.0, 300.0, 0.0, 0.0, 90.0]

        waypoints = build_waypoints(
            center,
            xy_span=40.0,
            z_down=0.0,
            z_up=0.0,
            rot_delta=0.0,
            rot_z_delta=0.0,
            motion_frame="tool",
        )

        positions = {tuple(round(v, 6) for v in wp[:3]) for wp in waypoints}
        self.assertIn((100.0, 240.0, 300.0), positions)
        self.assertIn((100.0, 160.0, 300.0), positions)
        self.assertIn((60.0, 200.0, 300.0), positions)
        self.assertIn((140.0, 200.0, 300.0), positions)

    def test_auto_handeye_tool_frame_rotation_uses_local_axis_sign(self):
        center = [100.0, 200.0, 300.0, 0.0, 0.0, 45.0]

        waypoints = build_waypoints(
            center,
            xy_span=0.0,
            z_down=0.0,
            z_up=0.0,
            rot_delta=10.0,
            rot_z_delta=0.0,
            motion_frame="tool",
        )

        center_T = pose_to_matrix(center)
        rotations = [pose_to_matrix(wp)[:3, :3] for wp in waypoints]
        plus_local_rx = center_T[:3, :3] @ pose_to_matrix([0, 0, 0, 10, 0, 0])[:3, :3]
        minus_local_rx = center_T[:3, :3] @ pose_to_matrix([0, 0, 0, -10, 0, 0])[:3, :3]

        self.assertTrue(
            any(rotation_angle_deg(R, plus_local_rx) < 1e-6 for R in rotations)
        )
        self.assertTrue(
            any(rotation_angle_deg(R, minus_local_rx) < 1e-6 for R in rotations)
        )


if __name__ == "__main__":
    unittest.main()
