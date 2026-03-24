import unittest

import numpy as np

from robovision.geometry.transforms import offset_pose_along_tool_axis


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


if __name__ == "__main__":
    unittest.main()
