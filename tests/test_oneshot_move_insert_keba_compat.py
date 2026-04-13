import types
import unittest

from robovision.robot.keba import KebaRobot
from scripts import oneshot_move_insert as script


class OneShotMoveInsertKebaCompatTest(unittest.TestCase):
    def test_tcp_pose_to_mm_converts_keba_meters_for_internal_script_math(self):
        keba_cfg = types.SimpleNamespace(tcp_position_unit="m")

        self.assertEqual(
            [240.0, -830.0, 320.0, -170.21, -71.58, -93.16],
            script.tcp_pose_to_mm(
                (0.24, -0.83, 0.32, -170.21, -71.58, -93.16),
                keba_cfg,
            ),
        )

    def test_get_robot_tcp_pose_mm_reads_robot_and_converts_units(self):
        class _Robot:
            def get_tcp_pose(self):
                return (0.24, -0.83, 0.32, -170.21, -71.58, -93.16)

        robot = _Robot()
        keba_cfg = types.SimpleNamespace(tcp_position_unit="m")

        self.assertEqual(
            [240.0, -830.0, 320.0, -170.21, -71.58, -93.16],
            script.get_robot_tcp_pose_mm(robot, keba_cfg),
        )


class KebaMoveAndWaitArrivalTest(unittest.TestCase):
    def test_move_and_wait_repowers_and_retries_when_first_command_does_not_arrive(self):
        class _Robot(KebaRobot):
            def _load_kinematics_library(self):
                pass

            def move_linear(self, target):
                self.move_calls += 1
                return 0

            def power_on(self):
                self.power_on_calls += 1
                return True

            def get_status(self):
                return 1

            def _target_reached(self, target):
                self.reached_calls += 1
                return self.move_calls >= 2

        robot = _Robot(ip="192.168.1.133")
        robot.move_calls = 0
        robot.power_on_calls = 0
        robot.reached_calls = 0
        target = types.SimpleNamespace(x=240.0, y=-830.0, z=320.0, rx=1.0, ry=2.0, rz=3.0)

        self.assertTrue(robot.move_and_wait(target, timeout=0.01))
        self.assertEqual(2, robot.move_calls)
        self.assertEqual(1, robot.power_on_calls)


if __name__ == "__main__":
    unittest.main()
