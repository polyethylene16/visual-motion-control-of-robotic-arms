"""
CRP 机械臂接口 | CRP Robot Interface (CrobotpOS SDK)

封装 crp_robot SDK，提供与 RobotBase 统一的接口：
- 连接 / 断开管理（支持 with 语句）
- 获取 TCP 位姿（mm, deg）
- 欧拉角约定：ZYX 内旋 / RPY
"""

import logging
import os
import sys
import time
from typing import Optional, Tuple

from robovision.robot.base import RobotBase
from third_party.crp_robot_sdk.crp_robot._enums import ProgramStatus

logger = logging.getLogger(__name__)

GUIDANCE_PROGRAM_START_LINE = 1
INSTRUCTION_READY_TIMEOUT_SEC = 5.0


class CRPRobot(RobotBase):
    """
    CRP 协作机器人接口（CrobotpOS SDK）。

    用法::

        robot = CRPRobot(
            ip='192.168.1.133',
            so_path='third_party/crp_robot_sdk/libRobotService.so',
            sdk_path='third_party/crp_robot_sdk',
        )
        robot.connect()
        pose = robot.get_tcp_pose()
        robot.disconnect()

        # 或者用 with 语句
        with CRPRobot(ip='...', so_path='...', sdk_path='...') as robot:
            pose = robot.get_tcp_pose()
    """

    def __init__(self, ip: str, so_path: str, sdk_path: str,
                 disable_hardware: bool = True):
        self._ip = ip
        # 将相对路径转为绝对路径（相对于项目根目录）
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        self._so_path = so_path if os.path.isabs(so_path) else os.path.join(project_root, so_path)
        self._sdk_path = sdk_path if os.path.isabs(sdk_path) else os.path.join(project_root, sdk_path)
        self._disable_hardware = disable_hardware
        self._robot = None  # crp_robot.Robot 实例
        self._connected = False
        self._guidance_program_name = "guidanceInst.pro"
        self._guidance_program_search_paths = [
            os.path.join(project_root, "third_party", "crp_robot_sdk", "data", "guidanceInst.pro"),
        ]
        self._guidance_program_local_path = self._guidance_program_search_paths[0]
        self._instruction_speed_mmps = 100.0
        self._instruction_pl = 1.0
        self._instruction_acc = 1
        self._instruction_dec = 1

    def _ensure_robot(self):
        """延迟导入 crp_robot 并创建 Robot 实例。"""
        if self._robot is None:
            self._ensure_sdk_path()
            from crp_robot import Robot
            self._robot = Robot(self._so_path)

    def _ensure_sdk_path(self):
        if self._sdk_path not in sys.path:
            sys.path.insert(0, self._sdk_path)

    def connect(self) -> bool:
        """连接机械臂并使能伺服，返回是否成功。"""
        try:
            self._ensure_robot()
            ok = self._robot.connect(self._ip, self._disable_hardware)
            if not ok:
                logger.warning("CRP 机械臂连接失败: %s", self._ip)
                return False
            servo_ok = self._robot.servo_on()
            if not servo_ok:
                logger.warning("CRP 机械臂伺服使能失败: %s", self._ip)
            self._connected = True
            logger.info("CRP 机械臂连接成功: %s (servo=%s)", self._ip, servo_ok)
            return True
        except Exception as e:
            self._connected = False
            logger.error("CRP 机械臂连接异常: %s", e)
            return False

    def disconnect(self) -> None:
        """关闭伺服并断开连接。"""
        if self._robot is not None:
            try:
                self._robot.servo_off()
                self._robot.disconnect()
                logger.info("CRP 机械臂已断开连接")
            except Exception:
                pass
            try:
                self._robot.close()
            except Exception:
                pass
        self._connected = False

    def get_tcp_pose(self) -> Optional[Tuple[float, float, float, float, float, float]]:
        """
        获取当前 TCP 位姿。

        Returns:
            (x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg) 或 None（失败时）
            单位：毫米、度，ZYX 内旋欧拉角（RPY）
        """
        if not self._connected or self._robot is None:
            return None
        try:
            pos = self._robot.get_position()
            return (
                pos.x, pos.y, pos.z,
                pos.Rx, pos.Ry, pos.Rz,
            )
        except Exception as e:
            logger.debug("获取 TCP 位姿异常: %s", e)
            return None

    @property
    def is_connected(self) -> bool:
        return self._connected

    def move_and_wait(self, target, timeout: float = 30.0) -> bool:
        """直线运动到目标位姿并等待完成。"""
        ret = self.move_linear(target)
        if ret != 0:
            return False

        start = time.time()
        while time.time() - start < timeout:
            if self.get_status() == 0:
                return True
            time.sleep(0.05)

        logger.warning("CRP 机械臂 move_and_wait 超时 (%.1fs)", timeout)
        return False

    def move_linear(self, target) -> int:
        """通过 CRP instruction guidance 发送非阻塞直线运动指令，target 单位为 mm/deg。"""
        if not self._connected or self._robot is None:
            logger.warning("CRP 机械臂未连接，无法执行 move_linear")
            return -1

        try:
            self._ensure_sdk_path()
            from crp_robot import MotionParam, MoveStrategy, MotionType, RobotMode, RobotPosition

            cart_target = RobotPosition(
                x=float(target.x),
                y=float(target.y),
                z=float(target.z),
                Rx=float(target.rx),
                Ry=float(target.ry),
                Rz=float(target.rz),
            )

            if not self._robot.motion.is_available():
                logger.warning("CRP motion service 不可用")
                return -1

            if not self._prepare_instruction_motion(RobotMode):
                return -1

            if not self._ensure_guidance_program_uploaded():
                return -1

            if not self._ensure_instruction_program_ready():
                return -1

            ready_deadline = time.time() + INSTRUCTION_READY_TIMEOUT_SEC
            while time.time() < ready_deadline:
                if self._robot.motion.is_ready(MotionType.Instruction):
                    break
                time.sleep(0.05)
            else:
                logger.warning(
                    "CRP instruction motion 未在 %.1fs 内进入 ready 状态",
                    INSTRUCTION_READY_TIMEOUT_SEC,
                )
                return -1

            motion_param = self._build_instruction_motion_param(MotionParam)
            if not self._robot.motion.move_l(0, cart_target, motion_param, MoveStrategy.DistanceFirst):
                logger.warning("CRP instruction move_l 下发失败")
                return -1
            if not self._robot.motion.finalize(MotionType.Instruction):
                logger.warning("CRP instruction finalize 失败")
                return -1
            return 0
        except Exception as e:
            logger.warning("CRP move_linear 异常: %s", e)
            return -1

    def get_status(self) -> int:
        """统一运动状态：0=空闲/到位，1=忙碌。"""
        if not self._connected or self._robot is None:
            return 1
        try:
            return 1 if self._robot.is_moving() else 0
        except Exception as e:
            logger.debug("CRP get_status 异常: %s", e)
            return 1

    def set_speed(self, speed_pct: int) -> int:
        """设置控制器速度比例 0~100%。"""
        if not self._connected or self._robot is None:
            logger.warning("CRP 机械臂未连接，无法设置速度")
            return -1

        speed_pct = max(0, min(100, int(speed_pct)))
        try:
            return 0 if self._robot.set_speed_ratio(speed_pct) else -1
        except Exception as e:
            logger.warning("CRP set_speed 异常: %s", e)
            return -1

    def _prepare_instruction_motion(self, robot_mode_enum) -> bool:
        try:
            get_work_mode = getattr(self._robot, "get_work_mode", None)
            if callable(get_work_mode):
                get_work_mode()
        except Exception as e:
            logger.debug("读取 CRP work mode 异常: %s", e)

        if not self._robot.set_work_mode(robot_mode_enum.Playing):
            logger.warning("CRP 设置 Playing 模式失败")
            return False

        try:
            has_error = bool(self._robot.has_error())
        except Exception as e:
            logger.debug("读取 CRP error 状态异常: %s", e)
            has_error = False

        if has_error:
            if self._robot.has_emergency_error():
                logger.warning("CRP 机械臂存在紧急错误，请先在控制器侧清除")
                return False
            if not self._robot.clear_error():
                logger.warning("CRP 机械臂清错失败")
                return False

        if not self._robot.is_servo_on():
            if not self._robot.servo_on():
                logger.warning("CRP 机械臂伺服上电失败")
                return False
        return True

    def _build_instruction_motion_param(self, motion_param_cls=None):
        """构造 instruction guidance 使用的固定运动参数。"""
        if motion_param_cls is None:
            try:
                from crp_robot import MotionParam as motion_param_cls
            except ModuleNotFoundError:
                from third_party.crp_robot_sdk.crp_robot._types import MotionParam as motion_param_cls
        return motion_param_cls(
            speed=self._instruction_speed_mmps,
            pl=self._instruction_pl,
            smooth=0,
            acc=self._instruction_acc,
            dec=self._instruction_dec,
        )

    def _ensure_instruction_program_ready(self) -> bool:
        """确保 guidance instruction 程序处于可接收指令的运行态。"""
        try:
            status = self._robot.get_program_status()
        except Exception as exc:
            logger.debug("读取 CRP 程序状态异常: %s", exc)
            status = None

        try:
            program_path = self._robot.get_program_path()
        except Exception as exc:
            logger.debug("读取 CRP 程序路径异常: %s", exc)
            program_path = None

        program_name = os.path.basename(program_path) if program_path else None

        if status == ProgramStatus.Running and program_name == self._guidance_program_name:
            return True

        if status == ProgramStatus.Pause and program_name in (None, self._guidance_program_name):
            if self._robot.resume_program(self._guidance_program_name):
                return True
            logger.warning("CRP guidance program 恢复失败: %s", self._guidance_program_name)
            return False

        if not self._robot.start_program(
            self._guidance_program_name,
            line=GUIDANCE_PROGRAM_START_LINE,
        ):
            logger.warning("CRP guidance program 启动失败: %s", self._guidance_program_name)
            return False
        return True

    def _resolve_guidance_program_local_path(self) -> Optional[str]:
        for path in self._guidance_program_search_paths:
            if os.path.exists(path):
                return path
        return None

    def _ensure_guidance_program_uploaded(self) -> bool:
        try:
            if self._robot.file.exists(self._guidance_program_name):
                return True
            local_path = self._resolve_guidance_program_local_path()
            if local_path is None:
                logger.warning("本地 guidance program 不存在: %s", self._guidance_program_search_paths)
                return False
            self._guidance_program_local_path = local_path
            ok = self._robot.file.upload(
                local_path,
                self._guidance_program_name,
            )
            if not ok:
                logger.warning("上传 guidance program 失败: %s", local_path)
            return bool(ok)
        except Exception as e:
            logger.warning("准备 guidance program 异常: %s", e)
            return False

    # ——— 扩展方法（仅 CRP 臂有） ———

    def servo_on(self) -> bool:
        """伺服使能。"""
        self._ensure_robot()
        return self._robot.servo_on()

    def servo_off(self) -> bool:
        """伺服关闭。"""
        self._ensure_robot()
        return self._robot.servo_off()

    def get_joint(self):
        """获取关节角度。"""
        self._ensure_robot()
        return self._robot.get_joint()

    def stop_move(self) -> bool:
        """停止运动。"""
        self._ensure_robot()
        return self._robot.stop_move()

    def is_moving(self) -> bool:
        """是否在运动中。"""
        self._ensure_robot()
        return self._robot.is_moving()

    def has_error(self) -> bool:
        """是否有报警。"""
        self._ensure_robot()
        return self._robot.has_error()

    def clear_error(self) -> bool:
        """清除报警。"""
        self._ensure_robot()
        return self._robot.clear_error()

    @property
    def io(self):
        """IO 子服务。"""
        self._ensure_robot()
        return self._robot.io

    @property
    def motion(self):
        """运动子服务。"""
        self._ensure_robot()
        return self._robot.motion

    @property
    def model(self):
        """模型子服务。"""
        self._ensure_robot()
        return self._robot.model

    def __enter__(self) -> 'CRPRobot':
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        status = "connected" if self._connected else "disconnected"
        return f"CRPRobot(ip={self._ip!r}, status={status})"
