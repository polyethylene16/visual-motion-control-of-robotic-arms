import unittest

from robovision.robot.force_control import (
    AXIS_FX,
    AXIS_FY,
    AXIS_FZ,
    AXIS_MX,
    AXIS_MY,
    AXIS_MZ,
    FT_FRAME_TOOL,
    FT_FRAME_WORLD,
    apply_ft_ctrl_config,
    ft_ctrl_config_args,
    prepare_force_control,
)


class ForceControlConfigTest(unittest.TestCase):
    def test_axis_indices_use_zero_based_sdk_order(self):
        self.assertEqual((0, 1, 2, 3, 4, 5), (AXIS_FX, AXIS_FY, AXIS_FZ, AXIS_MX, AXIS_MY, AXIS_MZ))

    def test_ft_ctrl_config_args_converts_values_to_sdk_integer_signature(self):
        self.assertEqual(
            (3, 1, 80, 0, 10, 0),
            ft_ctrl_config_args(axis=3, opt=1, damping=80.0, rebound=0.0, target_force=10.0, normal_track=0.0),
        )

    def test_ft_frame_constants_match_sdk_docs(self):
        self.assertEqual(0, FT_FRAME_TOOL)
        self.assertEqual(1, FT_FRAME_WORLD)

    def test_apply_ft_ctrl_config_passes_six_positional_arguments(self):
        class _FakeRobot:
            def __init__(self):
                self.calls = []

            def set_ft_ctrl_config(self, *args):
                self.calls.append(args)
                return (0,)

        robot = _FakeRobot()

        ret = apply_ft_ctrl_config(
            robot,
            axis=4,
            opt=0,
            damping=80.0,
            rebound=0.0,
            target_force=0.0,
            normal_track=0.0,
        )

        self.assertEqual((0,), ret)
        self.assertEqual([(4, 0, 80, 0, 0, 0)], robot.calls)

    def test_prepare_force_control_disables_ft_mode_waits_and_zeros_sensor(self):
        class _FakeRobot:
            def __init__(self):
                self.calls = []

            def set_ft_ctrl_mode(self, mode):
                self.calls.append(("set_ft_ctrl_mode", mode))
                return (0,)

            def clear_error(self):
                self.calls.append(("clear_error",))
                return (0,)

            def set_torque_sensor_mode(self, mode):
                self.calls.append(("set_torque_sensor_mode", mode))
                return (0,)

            def set_ft_ctrl_frame(self, frame):
                self.calls.append(("set_ft_ctrl_frame", frame))
                return (0,)

            def zero_end_sensor(self):
                self.calls.append(("zero_end_sensor",))
                return (0,)

        robot = _FakeRobot()
        waits = []

        prepare_force_control(robot, sleep_fn=waits.append)

        self.assertEqual(
            [
                ("set_ft_ctrl_mode", 0),
                ("clear_error",),
                ("set_torque_sensor_mode", 1),
                ("set_ft_ctrl_frame", 0),
                ("zero_end_sensor",),
            ],
            robot.calls,
        )
        self.assertEqual([6.0], waits)


if __name__ == "__main__":
    unittest.main()
