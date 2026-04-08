"""
JAKA 机械臂接口 | JAKA Robot Interface

封装 jkrc SDK，提供：
- 连接 / 断开管理（支持 with 语句）
- 获取 TCP 位姿（mm, deg）
- 欧拉角约定：ZYX 内旋 / RPY（与 JAKA 控制器一致）
"""

import logging
import os
import sys
from typing import Optional

import numpy as np
import time

from robovision.robot.base import RobotBase

logger = logging.getLogger(__name__)


def _ensure_sdk_path(sdk_path: str) -> None:
    """确保 JAKA SDK 路径在 sys.path 和 LD_LIBRARY_PATH 中。"""
    ld_path = os.environ.get('LD_LIBRARY_PATH', '')
    if sdk_path not in ld_path:
        os.environ['LD_LIBRARY_PATH'] = sdk_path + ':' + ld_path
        # 重启进程以使 LD_LIBRARY_PATH 生效（SDK 要求）
        os.execv(sys.executable, [sys.executable] + sys.argv)
    if sdk_path not in sys.path:
        sys.path.insert(0, sdk_path)


class JAKARobot(RobotBase):
    """
    JAKA 协作机器人接口。

    用法::

        robot = JAKARobot(ip='192.168.1.106', sdk_path='/path/to/jaka-python-sdk')
        robot.connect()
        pose = robot.get_tcp_pose()
        robot.disconnect()

        # 或者用 with 语句
        with JAKARobot(ip='192.168.1.106', sdk_path='...') as robot:
            pose = robot.get_tcp_pose()
    """

    def __init__(self, ip: str, sdk_path: str):
        self._ip = ip
        # 将相对路径转为绝对路径（相对于项目根目录）
        if not os.path.isabs(sdk_path):
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            sdk_path = os.path.join(project_root, sdk_path)
        self._sdk_path = sdk_path
        self._robot = None
        self._connected = False
        self._powered = False
        self._enabled = False
        self._speed_mmps = 80.0  # 默认速度，set_speed() 会更新
        # 在构造时立即确保 SDK 路径，os.execv 若需重启会在此触发，
        # 避免相机已 open() 后重启导致独占句柄未释放
        _ensure_sdk_path(sdk_path)

    def connect(self) -> bool:
        """连接机械臂，返回是否成功。"""
        try:
            import jkrc  # 延迟导入，避免 SDK 路径未设置时报错
            self._robot = jkrc.RC(self._ip)
            ret = self._robot.login()
            if ret[0] == 0:
                self._connected = True
                logger.info("机械臂连接成功: %s", self._ip)
                return True
            else:
                self._connected = False
                logger.warning("机械臂登录失败，错误码: %s", ret)
                return False
        except Exception as e:
            self._connected = False
            logger.error("机械臂连接异常: %s", e)
            return False

    def robot_powered(self):
        # power
        ret_power = self._robot.power_on()
        if ret_power[0] == 0:
            self._powered = True
            logger.info("机械臂上电成功: %s", self._ip)
            return True
        else:
            self._powered = False
            logger.warning("机械臂上电失败，错误码: %s", ret_power)
            return False
        
    def robot_enable(self):
        # enable
        ret_enable = self._robot.enable_robot()
        if ret_enable[0] == 0:
            self._enabled = True
            logger.info("机械臂使能成功: %s", self._ip)
            return True
        else:
            self._enabled = False
            logger.warning("机械臂使能失败，错误码: %s", ret_enable)
            return False
        
    def _target_to_jaka_pose(self, target) -> list:
        return [
            float(target.x), float(target.y), float(target.z),
            float(np.radians(target.rx)),
            float(np.radians(target.ry)),
            float(np.radians(target.rz)),
        ]

    @staticmethod
    def _extract_motion_flag(status, *names):
        for name in names:
            if hasattr(status, name):
                return getattr(status, name)
            if isinstance(status, dict) and name in status:
                return status[name]
        return None

    def move_linear(self, target) -> int:
        """非阻塞直线运动，兼容 auto_handeye_collect 的轮询流程。"""
        if not self._connected or self._robot is None:
            logger.warning("机械臂未连接，无法执行运动")
            return -1
        end_pos = self._target_to_jaka_pose(target)
        ret = self._robot.linear_move(end_pos, 0, False, self._speed_mmps)
        if ret[0] != 0:
            logger.warning("linear_move 指令下发失败 (ret=%s)", ret)
            return ret[0]
        return 0

    def get_status(self) -> int:
        """读取运动状态，统一映射为 0=空闲/到位, 1=忙碌。"""
        if not self._connected or self._robot is None:
            return 1

        try:
            ret = self._robot.get_motion_status()
            if ret and ret[0] == 0 and len(ret) > 1:
                status = ret[1]
                inpos = self._extract_motion_flag(status, 'inpos', 'in_pos')
                queue = self._extract_motion_flag(status, 'queue', 'queued', 'queue_size')
                active_queue = self._extract_motion_flag(status, 'active_queue', 'active', 'running_queue')
                if queue is not None and int(queue) > 0:
                    return 1
                if active_queue is not None and int(active_queue) > 0:
                    return 1
                if inpos is not None:
                    return 0 if bool(inpos) else 1
        except Exception as exc:
            logger.debug("get_motion_status 异常: %s", exc)

        try:
            ret = self._robot.is_in_pos()
            if ret and ret[0] == 0:
                return 0 if bool(ret[1]) else 1
        except Exception as exc:
            logger.debug("is_in_pos 异常: %s", exc)

        return 1

    def move_and_wait(self, target, timeout: float = 30.0) -> bool:
        """直线运动并等待完成。返回 True=成功到达。"""
        ret = self.move_linear(target)
        if ret != 0:
            return False
        time.sleep(0.05)
        start = time.time()
        while time.time() - start < timeout:
            if self.get_status() == 0:
                return True
            time.sleep(0.05)
        logger.warning("move_and_wait 超时 (%.1fs)", timeout)
        return False

    def set_speed(self, speed_pct: int) -> int:
        """设置全局速度倍率 (0~100%) 并换算单次运动速度上限。"""
        if not self._connected or self._robot is None:
            return -1
        ratio = max(0.0, min(1.0, speed_pct / 100.0))
        # 全局倍率（0~1）
        ret = self._robot.set_rapidrate(ratio)
        # 换算 mm/s：最高 2000 mm/s，最低 10 mm/s
        self._speed_mmps = max(10.0, ratio * 2000.0)
        ok = 0 if (ret[0] == 0) else ret[0]
        logger.info("速度设置 → %d%% (rapidrate=%.2f, speed=%.1f mm/s): %s",
                    speed_pct, ratio, self._speed_mmps, "OK" if ok == 0 else f"失败({ret})")
        return ok

    def set_tool_id(self, tool_id: int) -> int:
        """切换工具坐标系（0=法兰/无工具，N=工具N）。"""
        if not self._connected or self._robot is None:
            return -1
        ret = self._robot.set_tool_id(tool_id)
        ok = 0 if (ret[0] == 0) else ret[0]
        if ok != 0:
            logger.warning("set_tool_id(%d) 失败: %s", tool_id, ret)
        return ok

    def get_tool_id(self) -> int:
        """读取当前工具坐标系编号。"""
        if not self._connected or self._robot is None:
            return None
        try:
            ret = self._robot.get_tool_id()
            if ret[0] == 0:
                return int(ret[1])
            logger.warning("get_tool_id 失败: %s", ret)
            return None
        except Exception as exc:
            logger.debug("get_tool_id 异常: %s", exc)
            return None

    def disconnect(self) -> None:
        """断开机械臂连接。"""
        if self._robot is not None:
            try:
                self._robot.logout()
                logger.info("机械臂已断开连接")
            except Exception:
                pass
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_tcp_pose(self) -> Optional[tuple]:
        """
        获取当前 TCP 位姿。

        Returns:
            (x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg) 或 None（失败时）
            单位：毫米、度，ZYX 内旋欧拉角（RPY）
        """
        if not self._connected or self._robot is None:
            return None
        try:
            ret = self._robot.get_tcp_position()
            if ret[0] == 0:
                tcp = ret[1]
                x = tcp[0]
                y = tcp[1]
                z = tcp[2]
                rx = np.degrees(tcp[3])
                ry = np.degrees(tcp[4])
                rz = np.degrees(tcp[5])
                return (x, y, z, rx, ry, rz)
            else:
                logger.warning("获取 TCP 位姿失败，错误码: %s", ret)
                return None
        except Exception as e:
            logger.debug("获取 TCP 位姿异常: %s", e)
            return None

    def get_tcp_pose_raw_mm(self) -> Optional[list]:
        """
        获取原始 TCP 位姿（JAKA 格式，不做单位转换）。

        Returns:
            [x_mm, y_mm, z_mm, rx_rad, ry_rad, rz_rad] 或 None
        """
        if not self._connected or self._robot is None:
            return None
        try:
            ret = self._robot.get_tcp_position()
            if ret[0] == 0:
                return list(ret[1])
            return None
        except Exception as e:
            logger.debug("获取原始 TCP 位姿异常: %s", e)
            return None

    def __enter__(self) -> 'JAKARobot':
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        status = "connected" if self._connected else "disconnected"
        return f"JAKARobot(ip={self._ip!r}, status={status})"
