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

    def test_parse_args_accepts_force_retract_target_without_changing_insert_key(self):
        args = script.parse_args(["--force-retract-target", "80", "--insert-cm", "12"])

        self.assertEqual(80, args.force_retract_target)
        self.assertEqual(12, args.insert_cm)

    def test_parse_args_accepts_move_timeout_for_blocking_insert_moves(self):
        args = script.parse_args(["--move-timeout", "8"])

        self.assertEqual(8.0, args.move_timeout)

    def test_execute_keba_force_mode_calls_driver_force_api(self):
        class _Robot:
            def __init__(self):
                self.calls = []

            def move_force(self, mode, displace_target=0):
                self.calls.append((mode, displace_target))
                return True

        robot = _Robot()

        self.assertTrue(script.execute_keba_force_mode(robot, 3, displace_target=70))
        self.assertEqual([(3, 70)], robot.calls)

    def test_execute_keba_force_mode_fails_when_driver_does_not_support_it(self):
        class _Robot:
            pass

        self.assertFalse(script.execute_keba_force_mode(_Robot(), 1))


class KebaMoveAndWaitArrivalTest(unittest.TestCase):
    def test_move_and_wait_repowers_and_retries_when_first_command_does_not_arrive(self):
        class _Robot(KebaRobot):
            def _load_kinematics_library(self):
                pass

            def move_linear(self, target, wait=True):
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
