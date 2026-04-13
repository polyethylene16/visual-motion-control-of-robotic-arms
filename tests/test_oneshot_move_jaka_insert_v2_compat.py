import types
import unittest
from unittest import mock

from scripts import oneshot_move_jaka_insert_v2 as script


class OneShotMoveJakaInsertV2CompatTest(unittest.TestCase):
    def test_parse_args_accepts_jaka_and_keba_drivers(self):
        self.assertEqual(
            "jaka",
            script.parse_args(["--robot-driver", "jaka", "--no-robot"]).robot_driver,
        )
        self.assertEqual(
            "keba",
            script.parse_args(["--robot-driver", "keba", "--no-robot"]).robot_driver,
        )

    def test_execute_move_uses_current_robotbase_move_and_wait_signature(self):
        robot = mock.Mock()
        robot.set_speed.return_value = 0
        robot.move_and_wait.return_value = True

        ok = script.execute_move(robot, [1, 2, 3, 4, 5, 6], move_speed=50, timeout=7.0)

        self.assertTrue(ok)
        robot.set_speed.assert_called_once_with(50)
        robot.move_and_wait.assert_called_once()
        args, kwargs = robot.move_and_wait.call_args
        self.assertEqual(1, len(args))
        self.assertEqual({"timeout": 7.0}, kwargs)
        target = args[0]
        self.assertEqual((1, 2, 3, 4, 5, 6), (target.x, target.y, target.z, target.rx, target.ry, target.rz))

    def test_execute_move_skips_base_noop_speed_hook(self):
        from robovision.robot.base import RobotBase

        class _RobotWithoutSpeed(RobotBase):
            def __init__(self):
                self.target = None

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
                self.target = target
                return True

        robot = _RobotWithoutSpeed()

        self.assertTrue(script.execute_move(robot, [1, 2, 3, 4, 5, 6], move_speed=50))

    def test_tcp_pose_to_mm_converts_keba_meters_and_preserves_jaka_millimeters(self):
        keba_cfg = types.SimpleNamespace(tcp_position_unit="m")
        jaka_cfg = types.SimpleNamespace(tcp_position_unit="mm")

        self.assertEqual(
            [1000.0, 2000.0, 3000.0, 10.0, 20.0, 30.0],
            script.tcp_pose_to_mm((1.0, 2.0, 3.0, 10.0, 20.0, 30.0), keba_cfg),
        )
        self.assertEqual(
            [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            script.tcp_pose_to_mm((1.0, 2.0, 3.0, 10.0, 20.0, 30.0), jaka_cfg),
        )

    def test_tcp_pose_mm_to_overlay_m_converts_only_position_for_shared_overlay(self):
        self.assertAlmostEqual(
            0.1789,
            script.tcp_pose_mm_to_overlay_m([178.9, -629.1, 23.6, 160.5, -70.4, -77.9])[0],
        )
        self.assertAlmostEqual(
            -0.6291,
            script.tcp_pose_mm_to_overlay_m([178.9, -629.1, 23.6, 160.5, -70.4, -77.9])[1],
        )
        self.assertAlmostEqual(
            0.0236,
            script.tcp_pose_mm_to_overlay_m([178.9, -629.1, 23.6, 160.5, -70.4, -77.9])[2],
        )
        self.assertEqual(
            [160.5, -70.4, -77.9],
            script.tcp_pose_mm_to_overlay_m([178.9, -629.1, 23.6, 160.5, -70.4, -77.9])[3:],
        )
        self.assertIsNone(script.tcp_pose_mm_to_overlay_m(None))

    def test_tcp_pose_mm_to_overlay_m_accepts_tuple_input(self):
        converted = script.tcp_pose_mm_to_overlay_m(
            (178.9, -629.1, 23.6, 160.5, -70.4, -77.9)
        )
        self.assertAlmostEqual(0.1789, converted[0])
        self.assertAlmostEqual(-0.6291, converted[1])
        self.assertAlmostEqual(0.0236, converted[2])
        self.assertEqual([160.5, -70.4, -77.9], converted[3:])

    def test_onscreen_font_matches_oneshot_move_insert(self):
        from scripts import oneshot_move_insert

        self.assertEqual(oneshot_move_insert._FONT_SCALE, script._FONT_SCALE)
        self.assertEqual(oneshot_move_insert._FONT_THICK, script._FONT_THICK)

    def test_onscreen_labels_are_ascii_for_cv2_puttext(self):
        labels = script.build_overlay_text(
            insertgun_marker=2,
            takegun_marker=0,
            insertgun_data=None,
            takegun_data=None,
            ref_set=True,
            ref_takegun_set=True,
            robot_str="Robot:ON",
            camera_name="none",
        )

        for text in labels:
            text.encode("ascii")

        self.assertIn("1=ForceIn", labels[-1])
        self.assertIn("3=ForceOut", labels[-1])

    def test_parse_args_accepts_keba_force_retract_target(self):
        args = script.parse_args(["--force-retract-target", "80", "--no-robot"])

        self.assertEqual(80, args.force_retract_target)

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

    def test_takegun_reference_error_is_hidden_when_takegun_marker_missing(self):
        self.assertFalse(script.should_display_takegun_error(takegun_data=None))
        self.assertTrue(script.should_display_takegun_error(takegun_data=object()))

    def test_ensure_base_tool_treats_robots_without_tool_feedback_as_supported(self):
        robot = mock.Mock()
        robot.set_tool_id.return_value = 0
        robot.get_tool_id.return_value = None

        self.assertTrue(script.ensure_base_tool(robot, 0))

    def test_ensure_base_tool_skips_keba_unsupported_tool_switch(self):
        class _KebaRobot:
            def __init__(self):
                self.set_tool_id_calls = []

            def set_tool_id(self, tool_id):
                self.set_tool_id_calls.append(tool_id)
                return -1

            def get_tool_id(self):
                return None

        _KebaRobot.__name__ = "KebaRobot"
        robot = _KebaRobot()

        self.assertTrue(script.ensure_base_tool(robot, 0))
        self.assertEqual([0], robot.set_tool_id_calls)


if __name__ == "__main__":
    unittest.main()
