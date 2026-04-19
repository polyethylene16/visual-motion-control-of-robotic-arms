import math
import types
import unittest
from unittest import mock

from robovision.robot.jaka import JAKARobot
from scripts import auto_handeye_collect


class _FakeJAKASDKRobot:
    def __init__(self):
        self.linear_move_calls = []
        self.motion_status_ret = None
        self.in_pos_ret = (0, 1)

    def linear_move(self, end_pos, move_mode, is_block, speed):
        self.linear_move_calls.append((end_pos, move_mode, is_block, speed))
        return (0,)

    def get_motion_status(self):
        if self.motion_status_ret is None:
            raise AttributeError("get_motion_status not configured")
        return self.motion_status_ret

    def is_in_pos(self):
        return self.in_pos_ret


class JAKARobotCompatTest(unittest.TestCase):
    def _make_robot(self):
        with mock.patch("robovision.robot.jaka._ensure_sdk_path", return_value=None):
            robot = JAKARobot(ip="192.168.1.106", sdk_path="third_party/jaka-python-sdk")
        robot._connected = True
        robot._robot = _FakeJAKASDKRobot()
        return robot

    def test_move_linear_uses_async_sdk_call_and_converts_degrees_to_radians(self):
        robot = self._make_robot()
        target = types.SimpleNamespace(x=100.0, y=200.0, z=300.0, rx=10.0, ry=-20.0, rz=30.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        [(end_pos, move_mode, is_block, speed)] = robot._robot.linear_move_calls
        self.assertEqual(0, move_mode)
        self.assertFalse(is_block)
        self.assertEqual(robot._speed_mmps, speed)
        self.assertEqual([100.0, 200.0, 300.0], end_pos[:3])
        self.assertTrue(math.isclose(math.radians(10.0), end_pos[3], rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(math.radians(-20.0), end_pos[4], rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(math.radians(30.0), end_pos[5], rel_tol=0, abs_tol=1e-9))

    def test_get_status_reports_busy_until_motion_queue_is_empty_and_robot_in_pos(self):
        robot = self._make_robot()
        busy_status = types.SimpleNamespace(inpos=False, queue=1, active_queue=0)
        idle_status = types.SimpleNamespace(inpos=True, queue=0, active_queue=0)

        robot._robot.motion_status_ret = (0, busy_status)
        self.assertEqual(1, robot.get_status())

        robot._robot.motion_status_ret = (0, idle_status)
        self.assertEqual(0, robot.get_status())

    def test_get_status_falls_back_to_is_in_pos_when_motion_status_is_unavailable(self):
        robot = self._make_robot()
        robot._robot.motion_status_ret = (1,)
        robot._robot.in_pos_ret = (0, 0)
        self.assertEqual(1, robot.get_status())

        robot._robot.in_pos_ret = (0, 1)
        self.assertEqual(0, robot.get_status())


class AutoHandeyeDriverCapabilityTest(unittest.TestCase):
    def test_requires_move_linear_and_get_status_not_only_move_and_wait(self):
        robot = types.SimpleNamespace(
            move_and_wait=lambda *args, **kwargs: True,
            get_tcp_pose=lambda: (0, 0, 0, 0, 0, 0),
        )

        self.assertFalse(auto_handeye_collect.robot_supports_auto_handeye_collect(robot))

    def test_accepts_robot_with_required_motion_methods(self):
        robot = types.SimpleNamespace(
            move_linear=lambda target: 0,
            get_status=lambda: 0,
            get_tcp_pose=lambda: (0, 0, 0, 0, 0, 0),
        )

        self.assertTrue(auto_handeye_collect.robot_supports_auto_handeye_collect(robot))


class AutoHandeyeRobotSpeedTest(unittest.TestCase):
    def test_parse_args_defaults_robot_speed_to_20_percent(self):
        args = auto_handeye_collect.parse_args(["--mode", "eye-in-hand"])

        self.assertEqual(20, args.robot_speed)

    def test_apply_robot_speed_uses_driver_speed_hook(self):
        robot = mock.Mock()
        robot.set_speed.return_value = 0

        auto_handeye_collect.apply_robot_speed(robot, 15)

        robot.set_speed.assert_called_once_with(15)

    def test_apply_robot_speed_skips_base_noop_speed_hook(self):
        from robovision.robot.base import RobotBase

        class _ReadOnlyRobot(RobotBase):
            def connect(self):
                return True

            def disconnect(self):
                return None

            def get_tcp_pose(self):
                return (0, 0, 0, 0, 0, 0)

            @property
            def is_connected(self):
                return True

            def move_and_wait(self, target, timeout=30.0):
                return False

        robot = _ReadOnlyRobot()

        self.assertEqual(0, auto_handeye_collect.apply_robot_speed(robot, 15))

    def test_apply_robot_speed_skips_keba_unsupported_speed_hook(self):
        class _KebaRobot:
            def __init__(self):
                self.set_speed_calls = []

            def set_speed(self, speed_pct):
                self.set_speed_calls.append(speed_pct)
                return -1

        _KebaRobot.__name__ = "KebaRobot"
        robot = _KebaRobot()

        self.assertEqual(0, auto_handeye_collect.apply_robot_speed(robot, 15))
        self.assertEqual([], robot.set_speed_calls)


class AutoHandeyeMoveWaitTest(unittest.TestCase):
    def test_keba_move_with_display_uses_move_and_wait_arrival_check(self):
        class _KebaRobot:
            def __init__(self):
                self.move_and_wait_calls = []
                self.move_linear_calls = []

            def move_and_wait(self, target, timeout=30.0):
                self.move_and_wait_calls.append((target, timeout))
                return True

            def move_linear(self, target):
                self.move_linear_calls.append(target)
                return 0

            def get_status(self):
                return 1

        _KebaRobot.__name__ = "KebaRobot"
        robot = _KebaRobot()

        ok = auto_handeye_collect.move_with_display(
            robot,
            [100.0, 200.0, 300.0, 1.0, 2.0, 3.0],
            timeout=7.0,
        )

        self.assertTrue(ok)
        self.assertEqual(1, len(robot.move_and_wait_calls))
        self.assertEqual([], robot.move_linear_calls)


if __name__ == "__main__":
    unittest.main()
