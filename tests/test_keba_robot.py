import math
import types
import unittest
from unittest import mock

from robovision.config.loader import Config
from robovision.robot import build_robot
from robovision.robot.keba import CartesianPose, JointPose, KebaRobot
from scripts import auto_handeye_collect


class _FakeKebaRobot(KebaRobot):
    def _load_kinematics_library(self):
        self.forward_calls = []

    def _read_joint_pose(self):
        return JointPose(Q1=10.0, Q2=100.0, Q3=30.0, Q4=120.0, Q5=50.0, Q6=60.0)

    def _forward_kinematics(self, joint_pose):
        self.forward_calls.append(joint_pose)
        return CartesianPose(x=1.2, y=-0.5, z=0.25, roll=10.0, pitch=20.0, yaw=30.0)


class KebaTcpPoseTest(unittest.TestCase):
    def test_get_tcp_pose_returns_base_units_and_rpy_order_after_joint_mapping(self):
        robot = _FakeKebaRobot(ip="192.168.1.133")
        robot._connected = True

        tcp = robot.get_tcp_pose()

        self.assertEqual((1.2, -0.5, 0.25, 10.0, 20.0, 30.0), tcp)
        [joint_for_fk] = robot.forward_calls
        self.assertTrue(math.isclose(10.0, joint_for_fk.Q1, rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(10.0, joint_for_fk.Q2, rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(-30.0, joint_for_fk.Q3, rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(30.0, joint_for_fk.Q4, rel_tol=0, abs_tol=1e-9))

    def test_auto_handeye_converts_keba_tcp_meters_to_script_millimeters(self):
        cfg = types.SimpleNamespace(tcp_position_unit="m")
        pose = (1.2, -0.5, 0.25, 10.0, 20.0, 30.0)

        self.assertEqual(
            [1200.0, -500.0, 250.0, 10.0, 20.0, 30.0],
            auto_handeye_collect.tcp_pose_to_mm(pose, cfg),
        )


class KebaMotionTest(unittest.TestCase):
    def test_move_linear_converts_script_mm_target_to_keba_meter_degree_ik(self):
        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = KebaRobot(ip="192.168.1.133")
        robot._connected = True
        robot._client = mock.Mock()
        robot._client.write_register.return_value = None
        robot._client.write_registers.return_value = None
        robot._read_joint_pose = mock.Mock(
            return_value=JointPose(Q1=1.0, Q2=2.0, Q3=3.0, Q4=4.0, Q5=5.0, Q6=6.0)
        )
        robot._inverse_kinematics = mock.Mock(
            return_value=JointPose(Q1=11.0, Q2=12.0, Q3=13.0, Q4=14.0, Q5=15.0, Q6=16.0)
        )
        target = types.SimpleNamespace(x=1200.0, y=-500.0, z=250.0, rx=10.0, ry=20.0, rz=30.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        ik_args, _ = robot._inverse_kinematics.call_args
        ik_pose = ik_args[0]
        self.assertEqual((1.2, -0.5, 0.25, 10.0, 20.0, 30.0), ik_pose.to_tuple())
        robot._client.write_registers.assert_called_once()
        robot._client.write_register.assert_any_call(robot.REG_MODE_WRITE, 0)
        robot._client.write_register.assert_any_call(robot.REG_JOINTDATASENDSTATE_WRITE, 1)

    def test_move_linear_waits_after_auto_power_on_before_reading_joint(self):
        events = []

        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = KebaRobot(ip="192.168.1.133")
        robot._connected = True
        robot._client = mock.Mock()
        robot._client.write_register.return_value = None
        robot._client.write_registers.return_value = None
        robot.get_power_status = mock.Mock(return_value=0)
        robot.power_on = mock.Mock(side_effect=lambda: events.append("power_on") or True)
        robot._read_joint_pose = mock.Mock(
            side_effect=lambda: events.append("read_joint") or JointPose(Q1=1.0, Q2=2.0, Q3=3.0, Q4=4.0, Q5=5.0, Q6=6.0)
        )
        robot._inverse_kinematics = mock.Mock(
            return_value=JointPose(Q1=11.0, Q2=12.0, Q3=13.0, Q4=14.0, Q5=15.0, Q6=16.0)
        )
        target = types.SimpleNamespace(x=1200.0, y=-500.0, z=250.0, rx=10.0, ry=20.0, rz=30.0)

        with mock.patch("robovision.robot.keba.time.sleep", side_effect=lambda _: events.append("sleep")):
            self.assertEqual(0, robot.move_linear(target))

        self.assertLess(events.index("power_on"), events.index("sleep"))
        self.assertLess(events.index("sleep"), events.index("read_joint"))

    def test_get_status_maps_motion_done_to_common_idle_busy_values(self):
        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = KebaRobot(ip="192.168.1.133")
        robot._connected = True
        robot._client = mock.Mock()
        result = types.SimpleNamespace(registers=[1], isError=lambda: False)
        robot._client.read_holding_registers.return_value = result

        self.assertEqual(0, robot.get_status())

        result.registers = [0]
        self.assertEqual(1, robot.get_status())

    def test_move_force_mode_1_writes_force_insert_mode(self):
        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = KebaRobot(ip="192.168.1.133")
        robot._connected = True
        robot._client = mock.Mock()

        self.assertTrue(robot.move_force(1))

        robot._client.write_register.assert_called_once_with(robot.REG_MODE_WRITE, 1)

    def test_move_force_mode_3_writes_target_then_force_retract_mode(self):
        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = KebaRobot(ip="192.168.1.133")
        robot._connected = True
        robot._client = mock.Mock()

        self.assertTrue(robot.move_force(3, displace_target=70))

        self.assertEqual(
            [
                mock.call(robot.REG_MODE3TARGET_WRITE, 70),
                mock.call(robot.REG_MODE_WRITE, 3),
            ],
            robot._client.write_register.call_args_list,
        )

    def test_move_force_rejects_unknown_mode(self):
        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = KebaRobot(ip="192.168.1.133")
        robot._connected = True
        robot._client = mock.Mock()

        self.assertFalse(robot.move_force(2))
        robot._client.write_register.assert_not_called()


class KebaConfigTest(unittest.TestCase):
    def test_config_loader_and_robot_factory_support_keba(self):
        cfg = Config()
        robot_cfg = cfg.get_robot(driver="keba")

        self.assertEqual("keba", robot_cfg.driver)
        self.assertEqual("third_party/keba/RobotControlkeba.so", robot_cfg.kin_lib_path)
        self.assertEqual("m", robot_cfg.tcp_position_unit)

        with mock.patch.object(KebaRobot, "_load_kinematics_library", return_value=None):
            robot = build_robot(robot_cfg)
        self.assertIsInstance(robot, KebaRobot)

    def test_auto_handeye_cli_accepts_keba_driver(self):
        args = auto_handeye_collect.parse_args(["--robot-driver", "keba", "--dry-run"])

        self.assertEqual("keba", args.robot_driver)


if __name__ == "__main__":
    unittest.main()
