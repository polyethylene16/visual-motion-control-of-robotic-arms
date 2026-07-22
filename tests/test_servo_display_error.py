import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from robovision.servo.session import ServoSession


def _target_data(x=0.0, y=0.0, z=0.0):
    return {
        "R_m2c": np.eye(3),
        "tvec_m2c": np.array([[x], [y], [z]], dtype=float),
    }


class ServoDisplayErrorTest(unittest.TestCase):
    def test_compute_aruco_error_uses_current_marker_against_reference_marker(self):
        session = ServoSession(SimpleNamespace(target_marker=1, no_robot=True))
        session.T_aruco2cam_ref = np.eye(4)

        xyz, trans_norm, rot_err = session.compute_aruco_error(
            _target_data(x=3.0, y=4.0, z=0.0)
        )

        np.testing.assert_allclose(xyz, [3.0, 4.0, 0.0])
        self.assertAlmostEqual(trans_norm, 5.0)
        self.assertAlmostEqual(rot_err, 0.0)

    def test_draw_servo_status_labels_aruco_error_as_primary_error(self):
        from robovision.servo import osd

        image = np.zeros((240, 640, 3), dtype=np.uint8)

        with mock.patch.object(osd, "put_text") as put_text:
            osd.draw_servo_status(
                image,
                20,
                gain=0.1,
                tcp_trans_err=12.0,
                tcp_rot_err=3.0,
                target_pose=[1, 2, 3, 4, 5, 6],
                moving=False,
                step_history=[],
                ref_set=True,
                aruco_trans_err=5.0,
                aruco_rot_err=1.0,
                aruco_trans_xyz=np.array([1.0, 2.0, 4.0]),
            )

        drawn = [call.args[1] for call in put_text.call_args_list]
        self.assertTrue(any(text.startswith("ArUco Error: 5.00 mm") for text in drawn))
        self.assertTrue(any(text.startswith("TCP Target Error: 12.00 mm") for text in drawn))
        self.assertFalse(any(text.startswith("Error:") for text in drawn))


if __name__ == "__main__":
    unittest.main()
