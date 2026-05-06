import unittest

from robovision.robot.base import RobotBase
from robovision.robot.tool_coord import ensure_tool_id


class _RobotWithBaseToolStub(RobotBase):
    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        return None

    def get_tcp_pose(self):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def is_connected(self) -> bool:
        return True

    def move_and_wait(self, target, timeout: float = 30.0) -> bool:
        return True


class _RobotWithRealToolApi(_RobotWithBaseToolStub):
    def __init__(self):
        self.current_tool = 0

    def set_tool_id(self, tool_id: int) -> int:
        self.current_tool = int(tool_id)
        return 0

    def get_tool_id(self):
        return self.current_tool


class ToolCoordCompatTest(unittest.TestCase):
    def test_ensure_tool_id_skips_robotbase_default_stub_methods(self):
        robot = _RobotWithBaseToolStub()

        self.assertTrue(ensure_tool_id(robot, 2, timeout=0.0, settle_sec=0.0))

    def test_ensure_tool_id_still_uses_real_driver_overrides(self):
        robot = _RobotWithRealToolApi()

        self.assertTrue(ensure_tool_id(robot, 2, timeout=0.01, settle_sec=0.0))
        self.assertEqual(2, robot.get_tool_id())


if __name__ == "__main__":
    unittest.main()
