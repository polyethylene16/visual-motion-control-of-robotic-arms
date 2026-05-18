import types
import unittest
from unittest import mock

from robovision.robot.crp import CRPRobot
from scripts import auto_handeye_collect
from third_party.crp_robot_sdk.crp_robot._enums import MotionType, ProgramStatus


class _FakeCRPSDKRobot:
    def __init__(self):
        self.file = types.SimpleNamespace(
            exists=self._file_exists,
            upload=self._file_upload,
        )
        self.motion = types.SimpleNamespace(
            is_available=self._motion_is_available,
            is_ready=self._motion_is_ready,
            move_l=self._motion_move_l,
            finalize=self._motion_finalize,
        )
        self.is_moving_ret = False
        self.set_speed_ratio_calls = []
        self.set_work_mode_calls = []
        self.clear_error_calls = 0
        self.servo_on_calls = 0
        self.start_program_calls = []
        self.resume_program_calls = []
        self.upload_calls = []
        self.move_l_calls = []
        self.finalize_calls = []
        self.program_uploaded = False
        self.motion_ready = True
        self.motion_available = True
        self.has_error_ret = False
        self.has_emergency_error_ret = False
        self.is_servo_on_ret = True
        self.program_status = ProgramStatus.Stop
        self.program_path = None

    def _file_exists(self, path):
        return self.program_uploaded and path == "guidanceInst.pro"

    def _file_upload(self, local_path, remote_path):
        self.upload_calls.append((local_path, remote_path))
        self.program_uploaded = True
        return True

    def _motion_is_available(self):
        return self.motion_available

    def _motion_is_ready(self, motion_type):
        return self.motion_ready

    def _motion_move_l(self, index, target, param=None, strategy=None):
        self.move_l_calls.append((index, target, param, strategy))
        return True

    def _motion_finalize(self, motion_type):
        self.finalize_calls.append(motion_type)
        return True

    def set_work_mode(self, mode):
        self.set_work_mode_calls.append(mode)
        return True

    def has_error(self):
        return self.has_error_ret

    def has_emergency_error(self):
        return self.has_emergency_error_ret

    def clear_error(self):
        self.clear_error_calls += 1
        return True

    def is_servo_on(self):
        return self.is_servo_on_ret

    def servo_on(self):
        self.servo_on_calls += 1
        self.is_servo_on_ret = True
        return True

    def start_program(self, program, line=0):
        self.start_program_calls.append((program, line))
        return True

    def resume_program(self, program):
        self.resume_program_calls.append(program)
        return True

    def get_program_status(self):
        return self.program_status

    def get_program_path(self):
        return self.program_path

    def is_moving(self):
        return self.is_moving_ret

    def set_speed_ratio(self, ratio):
        self.set_speed_ratio_calls.append(ratio)
        return True


class CRPRobotCompatTest(unittest.TestCase):
    def _make_robot(self):
        robot = CRPRobot(
            ip="192.168.1.133",
            so_path="third_party/crp_robot_sdk/libRobotService.so",
            sdk_path="third_party/crp_robot_sdk",
        )
        robot._connected = True
        robot._robot = _FakeCRPSDKRobot()
        return robot

    def test_move_linear_uses_crp_cartesian_motion_with_mm_deg_target(self):
        robot = self._make_robot()
        target = types.SimpleNamespace(x=100.0, y=200.0, z=300.0, rx=10.0, ry=-20.0, rz=30.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        self.assertEqual([("guidanceInst.pro", 1)], robot._robot.start_program_calls)
        self.assertEqual([(robot._guidance_program_local_path, "guidanceInst.pro")], robot._robot.upload_calls)
        [(index, move_target, param, strategy)] = robot._robot.move_l_calls
        self.assertEqual(0, index)
        self.assertEqual(100.0, move_target.x)
        self.assertEqual(200.0, move_target.y)
        self.assertEqual(300.0, move_target.z)
        self.assertEqual(10.0, move_target.Rx)
        self.assertEqual(-20.0, move_target.Ry)
        self.assertEqual(30.0, move_target.Rz)
        self.assertEqual(100.0, param.speed)
        self.assertEqual(1, param.acc)
        self.assertEqual(1, param.dec)
        self.assertEqual(1.0, param.pl)
        self.assertEqual(1, len(robot._robot.finalize_calls))

    def test_move_linear_resumes_guidance_program_when_paused(self):
        robot = self._make_robot()
        robot._robot.program_uploaded = True
        robot._robot.program_status = ProgramStatus.Pause
        target = types.SimpleNamespace(x=1.0, y=2.0, z=3.0, rx=4.0, ry=5.0, rz=6.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        self.assertEqual([], robot._robot.start_program_calls)
        self.assertEqual(["guidanceInst.pro"], robot._robot.resume_program_calls)

    def test_move_linear_skips_program_restart_when_guidance_program_already_running(self):
        robot = self._make_robot()
        robot._robot.program_uploaded = True
        robot._robot.program_status = ProgramStatus.Running
        robot._robot.program_path = "guidanceInst.pro"
        target = types.SimpleNamespace(x=1.0, y=2.0, z=3.0, rx=4.0, ry=5.0, rz=6.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        self.assertEqual([], robot._robot.start_program_calls)
        self.assertEqual([], robot._robot.resume_program_calls)

    def test_build_instruction_motion_param_uses_internal_defaults(self):
        robot = self._make_robot()

        param = robot._build_instruction_motion_param()

        self.assertEqual(100.0, param.speed)
        self.assertEqual(1.0, param.pl)
        self.assertEqual(0, param.smooth)
        self.assertEqual(1, param.acc)
        self.assertEqual(1, param.dec)

    def test_move_linear_finalize_uses_instruction_motion_type(self):
        robot = self._make_robot()
        robot._robot.program_uploaded = True
        target = types.SimpleNamespace(x=1.0, y=2.0, z=3.0, rx=4.0, ry=5.0, rz=6.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        self.assertEqual([MotionType.Instruction], robot._robot.finalize_calls)

    def test_get_status_maps_sdk_motion_state_to_common_idle_busy_values(self):
        robot = self._make_robot()
        robot._robot.is_moving_ret = True
        self.assertEqual(1, robot.get_status())

        robot._robot.is_moving_ret = False
        self.assertEqual(0, robot.get_status())

    def test_set_speed_uses_crp_speed_ratio_api(self):
        robot = self._make_robot()

        ret = robot.set_speed(35)

        self.assertEqual(0, ret)
        self.assertEqual([35], robot._robot.set_speed_ratio_calls)

    def test_move_linear_prepares_playing_mode_and_servo_before_instruction_motion(self):
        robot = self._make_robot()
        robot._robot.program_uploaded = True
        robot._robot.has_error_ret = True
        robot._robot.is_servo_on_ret = False
        target = types.SimpleNamespace(x=1.0, y=2.0, z=3.0, rx=4.0, ry=5.0, rz=6.0)

        ret = robot.move_linear(target)

        self.assertEqual(0, ret)
        self.assertEqual(1, robot._robot.clear_error_calls)
        self.assertEqual(1, robot._robot.servo_on_calls)
        self.assertEqual(1, len(robot._robot.set_work_mode_calls))

    def test_guidance_program_resolution_uses_first_existing_local_candidate(self):
        robot = self._make_robot()

        with mock.patch("robovision.robot.crp.os.path.exists", side_effect=lambda path: path.endswith("third_party/crp_robot_sdk/data/guidanceInst.pro")):
            resolved = robot._resolve_guidance_program_local_path()

        self.assertTrue(resolved.endswith("third_party/crp_robot_sdk/data/guidanceInst.pro"))


class CRPAutoHandeyeCapabilityTest(unittest.TestCase):
    def test_crp_robot_supports_auto_handeye_collect_after_driver_alignment(self):
        robot = CRPRobot(
            ip="192.168.1.133",
            so_path="third_party/crp_robot_sdk/libRobotService.so",
            sdk_path="third_party/crp_robot_sdk",
        )

        self.assertTrue(auto_handeye_collect.robot_supports_auto_handeye_collect(robot))

    def test_apply_robot_speed_uses_crp_driver_hook(self):
        robot = mock.Mock(spec=CRPRobot)
        robot.set_speed.return_value = 0

        auto_handeye_collect.apply_robot_speed(robot, 42)

        robot.set_speed.assert_called_once_with(42)


if __name__ == "__main__":
    unittest.main()
