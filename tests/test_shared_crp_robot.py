import unittest
from unittest import mock

from third_party.crp_robot_sdk.crp_robot._enums import MotionType
from third_party.force_control_crp.shared_crp_robot import BridgeCRobotAdapter


class _FakeMotion:
    def __init__(self):
        self.move_abs_j_calls = []
        self.finalize_calls = []

    def move_abs_j(self, index, joint, param):
        self.move_abs_j_calls.append((index, joint, param))
        return True

    def finalize(self, motion_type):
        self.finalize_calls.append(motion_type)
        return True


class _FakeBridgeRobot:
    def __init__(self):
        self.motion = _FakeMotion()
        self._moving_states = [True, False]
        self.is_moving_calls = 0

    def is_moving(self):
        self.is_moving_calls += 1
        if self._moving_states:
            return self._moving_states.pop(0)
        return False


class _FlakyJointBridgeRobot:
    def __init__(self):
        self.motion = _FakeMotion()
        self._calls = 0

    def get_joint(self):
        self._calls += 1
        if self._calls == 1:
            raise RuntimeError("crp_get_joint failed")
        return mock.Mock(body=[1.1111, 2.2222, 3.3333, 4.4444, 5.5555, 6.6666])


class SharedCRPRobotCompatTest(unittest.TestCase):
    def _make_adapter(self):
        adapter = BridgeCRobotAdapter.__new__(BridgeCRobotAdapter)
        adapter.bridge_robot = _FakeBridgeRobot()
        adapter._connected = True
        return adapter

    @mock.patch("third_party.force_control_crp.shared_crp_robot.time.sleep", return_value=None)
    def test_move_by_joint_list_waits_until_robot_stops(self, _sleep):
        adapter = self._make_adapter()
        adapter._ensure_ready_for_motion = mock.Mock()
        adapter._ensure_instruction_program = mock.Mock()

        ret = adapter.move_by_joint_list(
            joints=[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
            speeds=[25],
        )

        self.assertEqual(1, ret)
        self.assertEqual([MotionType.Instruction], adapter.bridge_robot.motion.finalize_calls)
        self.assertEqual(2, adapter.bridge_robot.is_moving_calls)

    def test_inverse_kinematics_prefers_seeded_continuous_solution(self):
        adapter = BridgeCRobotAdapter.__new__(BridgeCRobotAdapter)
        adapter.a_list = [0, 621.899, 559.067, 0, 0, 0]
        adapter.d_list = [0, 0, 0, -165.124, 119.425, 115.0]
        adapter.alpha_deg_list = [90, 0, 0, 90, 90, 0]
        adapter.offset_deg_list = [0, 0, -90, 90, -90, 0]
        adapter.bridge_robot = mock.Mock()
        adapter.bridge_robot.model.pos2joint.return_value.body = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        seed_joints = [132.42581272925017, 66.05898708742127, -42.39352593961633,
                       141.58292495413454, -23.826932912965223, -15.152051357184616]
        target_pose = adapter.forward_kinematics(seed_joints, representation="euler")

        solved = adapter.inverse_kinematics(target_pose, initial_joints=seed_joints)

        for actual, expected in zip(solved, seed_joints):
            self.assertAlmostEqual(actual, expected, places=2)

    @mock.patch("third_party.force_control_crp.shared_crp_robot.time.sleep", return_value=None)
    def test_get_joint_pose_retries_after_readying_robot(self, _sleep):
        adapter = BridgeCRobotAdapter.__new__(BridgeCRobotAdapter)
        adapter.bridge_robot = _FlakyJointBridgeRobot()
        adapter._ensure_ready_for_motion = mock.Mock()

        joints = adapter.get_joint_pose()

        self.assertEqual([1.111, 2.222, 3.333, 4.444, 5.556, 6.667], joints)
        adapter._ensure_ready_for_motion.assert_called_once()


if __name__ == "__main__":
    unittest.main()
