#!/usr/bin/env python3
"""
自动充电主流程 | Auto Charging Main Flow

状态机驱动的全场景自动充电系统：
    IDLE → 取枪（ArUco 定位 + 磁吸） → 粗定位 → 精定位（ArUco）
    → 力控插入 → 充电保持 → 力控回退 → 归枪（预设位 + Z 轴插入） → 回 Home

用法：
    python scripts/auto_charge_main.py
    python scripts/auto_charge_main.py --dry-run
    python scripts/auto_charge_main.py --single-step --skip-vehicle
    python scripts/auto_charge_main.py --start-state MOVE_TO_CHARGE_PRE
"""

import argparse
import enum
import logging
import os
import signal
import sys
import time

import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from robovision.cameras import build_camera
from robovision.config.loader import get_config
from robovision.detection.aruco import (
    ArucoDetector, build_raw_aruco_detector, detect_raw_frame,
)
from robovision.geometry.transforms import (
    rotation_angle_deg,
    pose_to_matrix, matrix_to_pose, compute_new_tool_pose,
    offset_pose_along_tool_axis,
)
from robovision.robot import build_robot
from robovision.robot.force_control import (
    AXIS_FX,
    AXIS_FY,
    AXIS_FZ,
    AXIS_MX,
    AXIS_MY,
    AXIS_MZ,
    FT_FRAME_TOOL,
    apply_ft_ctrl_config,
    prepare_force_control,
)
from robovision.calibration.hand_eye import load_hand_eye_result
from robovision.io.pose_file import load_pose_file
from third_party.robot_driver.robot_driver_interface import CartesianPose

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

BASE_TOOL_ID = 0
MOVE_TIMEOUT = 30.0


# ═══════════════════════════════════════════════════════════════════════════
# 状态定义
# ═══════════════════════════════════════════════════════════════════════════

class ChargeState(enum.Enum):
    IDLE = "IDLE"
    MOVE_TO_GUN_PRE = "MOVE_TO_GUN_PRE"
    ARUCO_GUN_ALIGN = "ARUCO_GUN_ALIGN"
    GUN_PICKUP_INSERT = "GUN_PICKUP_INSERT"
    GUN_PICKUP_RETRACT = "GUN_PICKUP_RETRACT"
    MOVE_TO_CHARGE_PRE = "MOVE_TO_CHARGE_PRE"
    ARUCO_CHARGE_ALIGN = "ARUCO_CHARGE_ALIGN"
    FORCE_INSERT = "FORCE_INSERT"
    WAIT_CHARGING = "WAIT_CHARGING"
    FORCE_RETRACT = "FORCE_RETRACT"
    FORCE_TEARDOWN = "FORCE_TEARDOWN"
    MOVE_TO_GUN_RETURN_PRE = "MOVE_TO_GUN_RETURN_PRE"
    GUN_RETURN_INSERT = "GUN_RETURN_INSERT"
    GUN_RETURN_RETRACT = "GUN_RETURN_RETRACT"
    MOVE_TO_HOME = "MOVE_TO_HOME"
    DONE = "DONE"
    ABORTED = "ABORTED"


# ═══════════════════════════════════════════════════════════════════════════
# Stub 接口（鱼眼 / 双目，待集成）
# ═══════════════════════════════════════════════════════════════════════════

class VehicleDetector:
    """鱼眼相机车辆检测 stub。未来替换为真实检测。"""

    def __init__(self, cfg: dict):
        self._mode = cfg.get('mode', 'preset')
        self._file_path = cfg.get('file_path', '')
        self._preset = bool(cfg.get('preset_value', 1))

    def is_vehicle_present(self) -> bool:
        if self._mode == 'file' and os.path.isfile(self._file_path):
            try:
                with open(self._file_path, 'r') as f:
                    return f.read().strip() == '1'
            except Exception:
                return False
        return self._preset


class StereoPositioner:
    """双目相机粗定位 stub。未来替换为真实双目定位。"""

    def __init__(self, cfg: dict):
        self._mode = cfg.get('mode', 'file')
        self._file_path = cfg.get('file_path', '')

    def get_coarse_pose(self):
        """返回 [x,y,z,rx,ry,rz] 或 None。"""
        if self._mode == 'file' and os.path.isfile(self._file_path):
            try:
                poses = load_pose_file(self._file_path)
                if len(poses) > 0:
                    return list(poses[-1])
            except Exception as exc:
                logger.warning("双目粗��位文件读取失败: %s", exc)
        return None


# ═══════════════════════════════════════════════════════════════════════════
# 力控管理器
# ═══════════════════════════════════════════════════════════════════════════

class ForceController:
    """封装 raw jkrc 力控生命周期。

    力控���穿 FORCE_INSERT → WAIT_CHARGING → FORCE_RETRACT 全程。
    """

    def __init__(self, jkrc_handle, cfg: dict):
        self._rc = jkrc_handle
        self._cfg = cfg
        self._active = False

    def _check(self, ret, label):
        code = ret[0] if isinstance(ret, tuple) else ret
        if code != 0:
            raise RuntimeError(f"力控操作失败 [{label}]: {ret}")
        logger.info("  [FC] %s OK", label)

    def setup(self):
        """初始化力传感器 + 配置柔顺参数 + 开启力控。"""
        logger.info("力控 setup 开始 ...")
        self._check(prepare_force_control(self._rc, frame=FT_FRAME_TOOL), "prepare_force_control")

        damping = self._cfg.get('damping', 80.0)
        target_force = self._cfg.get('target_force_n', 10.0)
        enable_xy = self._cfg.get('enable_xy_compliance', False)
        enable_rot = self._cfg.get('enable_rot_compliance', True)

        # axis: 0=Fx 1=Fy 2=Fz 3=Mx 4=My 5=Mz
        # JAKA Python 绑定要求 6 个位置整数参数，而不是一个 tuple。
        for axis in [AXIS_FX, AXIS_FY]:  # X/Y
            opt = 1 if enable_xy else 0
            self._check(
                apply_ft_ctrl_config(self._rc, axis, opt, damping, 0.0, 0.0, 0.0),
                f"ft_ctrl axis={axis} {'ON' if opt else 'off'}")
        # Z — 恒力柔顺
        self._check(
            apply_ft_ctrl_config(self._rc, AXIS_FZ, 1, damping, 0.0, target_force, 0.0),
            f"ft_ctrl axis={AXIS_FZ}(Z) ON")
        for axis in [AXIS_MX, AXIS_MY]:  # Rx/Ry
            opt = 1 if enable_rot else 0
            self._check(
                apply_ft_ctrl_config(self._rc, axis, opt, damping, 0.0, 0.0, 0.0),
                f"ft_ctrl axis={axis} {'ON' if opt else 'off'}")
        # Rz — 始终刚性（防止枪旋转）
        self._check(
            apply_ft_ctrl_config(self._rc, AXIS_MZ, 0, damping, 0.0, 0.0, 0.0),
            f"ft_ctrl axis={AXIS_MZ}(Rz) off")

        self._check(self._rc.set_ft_ctrl_mode(1), "set_ft_ctrl_mode(1) 开柔顺")
        time.sleep(0.3)
        self._active = True
        logger.info("力控 setup 完成")

    def teardown(self):
        """关闭力控 + 关闭传感器。"""
        if not self._active:
            return
        logger.info("力控 teardown ...")
        try:
            self._rc.set_ft_ctrl_mode(0)
            logger.info("  [FC] set_ft_ctrl_mode(0) 关柔顺")
        except Exception as exc:
            logger.warning("  [FC] 关力控异常: %s", exc)
        try:
            self._rc.set_torque_sensor_mode(0)
            logger.info("  [FC] set_torque_sensor_mode(0) 关传感器")
        except Exception as exc:
            logger.warning("  [FC] 关传感器异常: %s", exc)
        self._active = False
        logger.info("力控 teardown 完成")

    @property
    def is_active(self) -> bool:
        return self._active

    def read_force(self):
        """读当前力/力矩传感器数据。返回 tuple 或 None。"""
        try:
            ret = self._rc.get_torque_sensor_data()
            if ret[0] == 0:
                return ret[1]
        except Exception:
            pass
        return None


# ═══════════════════════════════════════════════════════════════════════════
# 运动辅助函数
# ═══════════════════════════════════════════════════════════════════════════

def execute_move(robot, pose_6dof, timeout=MOVE_TIMEOUT):
    """绝对定位运动（coord 0, ABS 模式）。"""
    cart = CartesianPose(
        x=pose_6dof[0], y=pose_6dof[1], z=pose_6dof[2],
        rx=pose_6dof[3], ry=pose_6dof[4], rz=pose_6dof[5],
    )
    logger.info("  执行运动 → (%.1f, %.1f, %.1f, %.2f, %.2f, %.2f)",
                *pose_6dof[:6])
    ok = robot.move_and_wait(cart, timeout=timeout)
    if ok:
        logger.info("  运动完成")
    else:
        logger.warning("  运动超时或失败")
    return ok


def execute_move_along_tool_z(robot, distance_mm, speed_pct=None, timeout=MOVE_TIMEOUT):
    """沿工具 Z 轴移动（通过 offset_pose_along_tool_axis + ABS 模式）。

    Args:
        distance_mm: 正值=插入方向，负值=后退方向
        speed_pct: 临时速度设置（None=不改变）
    Returns:
        bool: 是否成功
    """
    tcp = robot.get_tcp_pose()
    if tcp is None:
        logger.error("  无法读取当前 TCP")
        return False
    target = offset_pose_along_tool_axis(tcp, float(distance_mm), axis='z')
    logger.info("  沿工具 Z 轴 %+.1f mm: (%.1f,%.1f,%.1f) → (%.1f,%.1f,%.1f)",
                distance_mm, tcp[0], tcp[1], tcp[2], target[0], target[1], target[2])
    if speed_pct is not None and hasattr(robot, 'set_speed'):
        robot.set_speed(speed_pct)
    return execute_move(robot, target, timeout=timeout)


def force_move_along_tool_z(robot, distance_mm, speed_mmps=20.0, timeout=MOVE_TIMEOUT):
    """力控状态下沿工具 Z 轴移动（ABS 模式，用 raw jkrc 指定速度）。

    力控已在外部开启，此函数只负责运动。
    """
    tcp = robot.get_tcp_pose()
    if tcp is None:
        logger.error("  无法读取当前 TCP")
        return False
    target = offset_pose_along_tool_axis(tcp, float(distance_mm), axis='z')
    logger.info("  力控移动 沿工具 Z %+.1f mm @ %.0f mm/s", distance_mm, speed_mmps)
    logger.info("    (%.1f,%.1f,%.1f) → (%.1f,%.1f,%.1f)",
                tcp[0], tcp[1], tcp[2], target[0], target[1], target[2])

    # 力控下直接用 raw jkrc linear_move ABS 模式
    end_pos = [
        float(target[0]), float(target[1]), float(target[2]),
        float(np.radians(target[3])),
        float(np.radians(target[4])),
        float(np.radians(target[5])),
    ]
    ret = robot._robot.linear_move(end_pos, 0, True, speed_mmps)
    code = ret[0] if isinstance(ret, tuple) else ret
    if code != 0:
        logger.warning("  力控运动指令失败: %s", ret)
        return False
    logger.info("  力控运动完成")
    return True


def compute_pose_error(T_a, T_b):
    T_delta = np.linalg.inv(T_a) @ T_b
    trans_err = float(np.linalg.norm(T_delta[:3, 3]))
    rot_err = rotation_angle_deg(np.eye(3), T_delta[:3, :3])
    return trans_err, rot_err


def ensure_tool_id_simple(robot, tool_id):
    """切换并确认工具坐标系（简化版，auto_charge_main 内部用）。"""
    if not hasattr(robot, 'set_tool_id'):
        return True
    try:
        ret = robot.set_tool_id(tool_id)
        ok = (ret == 0 or ret is True)
        if ok:
            time.sleep(0.2)
        return ok
    except Exception as exc:
        logger.warning("工具坐标系切换失败: %s", exc)
        return False


def load_preset_pose(path):
    """从文件加载预设位姿，返回 list[6] 或 None。"""
    if not os.path.isfile(path):
        logger.error("预设位姿文件不存在: %s", path)
        return None
    try:
        poses = load_pose_file(path)
        if len(poses) == 0:
            logger.error("预设位姿文件为空: %s", path)
            return None
        return list(poses[-1])
    except Exception as exc:
        logger.error("加载预设位姿失败 [%s]: %s", path, exc)
        return None


# ═══════════════════════════════════════════════════════════════════════════
# ArUco 一次对准
# ═══════════════════════════════════════════════════════════════════════════

def aruco_to_matrix(data: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = data['R_m2c']
    T[:3, 3] = data['tvec_m2c'].flatten()
    return T


def aruco_oneshot_align(
    robot, camera, detector, T_c2g,
    marker_id: int, aruco_ref_path: str, tcp_ref_path: str,
    max_trans_mm: float, max_rot_deg: float,
    max_attempts: int, settle_frames: int,
    dry_run: bool = False,
    use_raw: bool = False,
    raw_detector=None, valid_ids=None, marker_sizes=None, K=None, dist=None,
) -> bool:
    """ArUco 视觉对准：检测 marker → compute_new_tool_pose → 安全检查 → 运动。

    Returns:
        True 对准成功，False 失败。
    """
    # 加载 reference
    if not os.path.isfile(aruco_ref_path):
        logger.error("ArUco reference 不存在: %s", aruco_ref_path)
        return False
    ref_pose = load_pose_file(aruco_ref_path)[-1]
    T_aruco2cam_ref = pose_to_matrix(ref_pose)

    T_g2b_ref = None
    if os.path.isfile(tcp_ref_path):
        tcp_ref_pose = load_pose_file(tcp_ref_path)[-1]
        T_g2b_ref = pose_to_matrix(tcp_ref_pose)

    # 检测 marker
    logger.info("  开始检测 ArUco ID=%d (最多 %d 帧, 需 %d 帧稳定) ...",
                marker_id, max_attempts, settle_frames)
    good_count = 0
    last_data = None

    for attempt in range(max_attempts):
        ok_f, frame = camera.read_frame()
        if not ok_f or frame is None:
            time.sleep(0.01)
            continue

        if use_raw and raw_detector is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            result = detect_raw_frame(gray, raw_detector, valid_ids, marker_sizes, K, dist)
        else:
            result = detector.detect(frame)

        target_data = result.get(marker_id)
        if target_data is not None:
            good_count += 1
            last_data = target_data
            if good_count >= settle_frames:
                break
        else:
            good_count = 0

    if last_data is None or good_count < settle_frames:
        logger.warning("  ArUco ID=%d 检测失败 (检测到 %d/%d 帧)",
                       marker_id, good_count, settle_frames)
        return False

    # 计算目标位姿
    T_aruco2cam_cur = aruco_to_matrix(last_data)
    tcp = robot.get_tcp_pose()
    if tcp is None:
        logger.error("  无法读取当前 TCP")
        return False
    T_g2b_cur = pose_to_matrix(tcp)

    T_g2b_target = compute_new_tool_pose(
        base_from_tool_old=T_g2b_cur,
        cam_from_target_old=T_aruco2cam_cur,
        tool_from_cam=T_c2g,
        cam_from_target_new=T_aruco2cam_ref,
    )

    trans_err, rot_err = compute_pose_error(T_g2b_cur, T_g2b_target)
    logger.info("  视觉对准误差: 平移=%.2f mm, 旋转=%.2f deg", trans_err, rot_err)

    # 安全检查
    if trans_err > max_trans_mm:
        logger.warning("  平移 %.1f mm 超过阈值 %.1f mm", trans_err, max_trans_mm)
        return False
    if rot_err > max_rot_deg:
        logger.warning("  旋转 %.2f deg 超过阈值 %.1f deg", rot_err, max_rot_deg)
        return False

    target_pose = matrix_to_pose(T_g2b_target)

    if dry_run:
        logger.info("  [DRY RUN] 目标: (%.1f, %.1f, %.1f, %.2f, %.2f, %.2f)",
                    *target_pose)
        return True

    # 执行运动
    ok = execute_move(robot, target_pose)
    if ok and T_g2b_ref is not None:
        new_tcp = robot.get_tcp_pose()
        if new_tcp is not None:
            T_g2b_after = pose_to_matrix(new_tcp)
            res_t, res_r = compute_pose_error(T_g2b_after, T_g2b_target)
            logger.info("  残差(vs target): 平移=%.2f mm, 旋转=%.2f deg", res_t, res_r)
    return ok


# ═══════════════════════════════════════════════════════════════════════════
# 主状态机
# ═══════════════════════════════════════════════════════════════════════════

class AutoChargeStateMachine:
    def __init__(self, cfg: dict, dry_run=False, single_step=False, skip_vehicle=False):
        self.cfg = cfg
        self.dry_run = dry_run
        self.single_step = single_step
        self.skip_vehicle = skip_vehicle

        self.state = ChargeState.IDLE
        self.retry_counts = {}
        self.robot = None
        self.camera = None
        self.detector = None
        self.raw_detector = None
        self.T_c2g = None
        self.force_ctrl = None
        self.vehicle_detector = None
        self.stereo_positioner = None
        self._abort_requested = False

        # raw detection extras
        self._valid_ids = None
        self._marker_sizes = None
        self._K = None
        self._dist = None

    def initialize(self):
        """连接机械臂、开相机、加载标定。"""
        app_cfg = get_config()
        robot_cfg = app_cfg.get_robot(driver=self.cfg.get('robot_driver'))
        marker_cfg = app_cfg.get_marker()
        detection_cfg = app_cfg.get_detection()

        # 手眼标定
        hand_eye_path = self.cfg['hand_eye']
        self.T_c2g = load_hand_eye_result(hand_eye_path)
        logger.info("手眼标定加载: t=[%.2f, %.2f, %.2f]",
                    self.T_c2g[0, 3], self.T_c2g[1, 3], self.T_c2g[2, 3])

        # 机械臂
        if not self.dry_run:
            self.robot = build_robot(robot_cfg)
            if not self.robot.connect():
                raise RuntimeError("机械臂连接失败")
            # 上电 + 使能
            if hasattr(self.robot, 'robot_powered'):
                self.robot.robot_powered()
            if hasattr(self.robot, 'robot_enable'):
                self.robot.robot_enable()
            ensure_tool_id_simple(self.robot, BASE_TOOL_ID)
            logger.info("机械臂已连接")
        else:
            logger.info("[DRY RUN] 不连接机械臂")

        # 相机
        cam_name = self.cfg.get('camera')
        self.camera = build_camera(cam_name, app_cfg)
        self.camera.open()
        intrinsics = self.camera.get_intrinsics()
        self._K = intrinsics.camera_matrix
        self._dist = intrinsics.dist_coeffs

        # ArUco 检测器
        use_raw = self.cfg.get('detection', {}).get('use_raw', False)
        if use_raw:
            self.raw_detector = build_raw_aruco_detector(marker_cfg.dictionary)
            self._valid_ids = set(marker_cfg.valid_ids)
            self._marker_sizes = marker_cfg.marker_sizes
            logger.info("检测模式: RAW")
        else:
            self.detector = ArucoDetector.from_config(intrinsics, marker_cfg, detection_cfg)
            logger.info("检测模式: ArucoDetector")

        # Stub 接口
        self.vehicle_detector = VehicleDetector(self.cfg.get('vehicle_detection', {}))
        self.stereo_positioner = StereoPositioner(self.cfg.get('stereo_camera', {}))

        logger.info("初始化完成")

    def request_abort(self):
        self._abort_requested = True

    def run(self):
        """主循环。"""
        terminal_states = (ChargeState.DONE, ChargeState.ABORTED)
        try:
            while self.state not in terminal_states:
                if self._abort_requested:
                    logger.warning("收到中止请求")
                    self.state = ChargeState.ABORTED
                    break

                logger.info("���━━ 状态: %s ━━━", self.state.value)

                if self.single_step and self.state != ChargeState.IDLE:
                    try:
                        input(f"  [单步] 按 Enter 继续执行 {self.state.value} ...")
                    except (EOFError, KeyboardInterrupt):
                        self.state = ChargeState.ABORTED
                        break

                handler = self._get_handler(self.state)
                try:
                    next_state = handler()
                    self.state = next_state
                except Exception as exc:
                    logger.error("状态 %s 异常: %s", self.state.value, exc,
                                exc_info=True)
                    self.state = self._handle_error()

        finally:
            self._cleanup()

        logger.info("━━━ 最终状态: %s ━━━", self.state.value)
        return self.state

    def _get_handler(self, state):
        handlers = {
            ChargeState.IDLE: self._handle_idle,
            ChargeState.MOVE_TO_GUN_PRE: self._handle_move_to_gun_pre,
            ChargeState.ARUCO_GUN_ALIGN: self._handle_aruco_gun_align,
            ChargeState.GUN_PICKUP_INSERT: self._handle_gun_pickup_insert,
            ChargeState.GUN_PICKUP_RETRACT: self._handle_gun_pickup_retract,
            ChargeState.MOVE_TO_CHARGE_PRE: self._handle_move_to_charge_pre,
            ChargeState.ARUCO_CHARGE_ALIGN: self._handle_aruco_charge_align,
            ChargeState.FORCE_INSERT: self._handle_force_insert,
            ChargeState.WAIT_CHARGING: self._handle_wait_charging,
            ChargeState.FORCE_RETRACT: self._handle_force_retract,
            ChargeState.FORCE_TEARDOWN: self._handle_force_teardown,
            ChargeState.MOVE_TO_GUN_RETURN_PRE: self._handle_move_to_gun_return_pre,
            ChargeState.GUN_RETURN_INSERT: self._handle_gun_return_insert,
            ChargeState.GUN_RETURN_RETRACT: self._handle_gun_return_retract,
            ChargeState.MOVE_TO_HOME: self._handle_move_to_home,
        }
        return handlers[state]

    def _handle_error(self) -> ChargeState:
        current = self.state
        count = self.retry_counts.get(current, 0)
        max_retries = self.cfg.get('retry', {}).get('max_retries_per_step', 2)
        if count < max_retries:
            self.retry_counts[current] = count + 1
            logger.warning("重试 %s (%d/%d)", current.value, count + 1, max_retries)
            return current
        logger.error("重试次数耗尽 %s, 中止", current.value)
        return ChargeState.ABORTED

    def _cleanup(self):
        """安全清理：关力控 → 关相机 → 断连。"""
        if self.force_ctrl and self.force_ctrl.is_active:
            logger.info("清理: 关闭力控")
            try:
                self.force_ctrl.teardown()
            except Exception:
                pass
        if self.camera:
            try:
                self.camera.close()
            except Exception:
                pass
        if self.robot:
            try:
                ensure_tool_id_simple(self.robot, BASE_TOOL_ID)
                self.robot.disconnect()
            except Exception:
                pass

    # ─── 辅助 ───────────────────────────────────────────────────────────

    def _motion_cfg(self):
        return self.cfg.get('motion', {})

    def _distances_cfg(self):
        return self.cfg.get('distances', {})

    def _aruco_cfg(self, name):
        return self.cfg.get('aruco', {}).get(name, {})

    def _set_speed(self, key):
        """设置速度，key 为 motion 配置中的速度键名。"""
        if self.robot and hasattr(self.robot, 'set_speed'):
            spd = self._motion_cfg().get(key, 4)
            self.robot.set_speed(spd)

    def _move_to_preset(self, pose_key, speed_key='speed_fast'):
        """运动到预设位姿。"""
        positions = self.cfg.get('positions', {})
        path = positions.get(pose_key)
        if not path:
            raise RuntimeError(f"配置中缺少 positions.{pose_key}")
        pose = load_preset_pose(path)
        if pose is None:
            raise RuntimeError(f"加载预设位姿失败: {path}")
        self._set_speed(speed_key)
        if self.dry_run:
            logger.info("  [DRY RUN] 运动到 %s: (%.1f, %.1f, %.1f)", pose_key, *pose[:3])
            return True
        return execute_move(self.robot, pose, self._motion_cfg().get('move_timeout_s', MOVE_TIMEOUT))

    def _do_aruco_align(self, aruco_name):
        """执行 ArUco 对准。"""
        acfg = self._aruco_cfg(aruco_name)
        mcfg = self._motion_cfg()
        dcfg = self.cfg.get('detection', {})
        self._set_speed('speed_approach')
        return aruco_oneshot_align(
            robot=self.robot, camera=self.camera,
            detector=self.detector, T_c2g=self.T_c2g,
            marker_id=acfg.get('marker_id', 1),
            aruco_ref_path=acfg.get('aruco_ref', ''),
            tcp_ref_path=acfg.get('tcp_ref', ''),
            max_trans_mm=mcfg.get('max_trans_mm', 350.0),
            max_rot_deg=mcfg.get('max_rot_deg', 35.0),
            max_attempts=dcfg.get('max_attempts', 10),
            settle_frames=dcfg.get('settle_frames', 3),
            dry_run=self.dry_run,
            use_raw=dcfg.get('use_raw', False),
            raw_detector=self.raw_detector,
            valid_ids=self._valid_ids,
            marker_sizes=self._marker_sizes,
            K=self._K, dist=self._dist,
        )

    def _do_tool_z_move(self, distance_mm, speed_key='speed_insert'):
        """沿工具 Z 轴移动（非力控）。"""
        if self.dry_run:
            logger.info("  [DRY RUN] 沿工具 Z %+.1f mm", distance_mm)
            return True
        self._set_speed(speed_key)
        return execute_move_along_tool_z(
            self.robot, distance_mm,
            timeout=self._motion_cfg().get('move_timeout_s', MOVE_TIMEOUT),
        )

    # ─── 状态 handler ───────────────────────────────────────────────────

    def _handle_idle(self) -> ChargeState:
        if self.skip_vehicle:
            logger.info("  跳过车辆检测")
            return ChargeState.MOVE_TO_GUN_PRE
        if self.vehicle_detector.is_vehicle_present():
            logger.info("  检测到车辆，开始充电流程")
            return ChargeState.MOVE_TO_GUN_PRE
        logger.info("  等待车辆 ...")
        time.sleep(1.0)
        return ChargeState.IDLE

    def _handle_move_to_gun_pre(self) -> ChargeState:
        if not self._move_to_preset('gun_pre'):
            raise RuntimeError("运动到取枪预定位失败")
        return ChargeState.ARUCO_GUN_ALIGN

    def _handle_aruco_gun_align(self) -> ChargeState:
        if not self._do_aruco_align('gun_dock'):
            raise RuntimeError("枪座 ArUco 对准失败")
        return ChargeState.GUN_PICKUP_INSERT

    def _handle_gun_pickup_insert(self) -> ChargeState:
        dist = self._distances_cfg().get('gun_pickup_insert_mm', 50.0)
        if not self._do_tool_z_move(dist):
            raise RuntimeError("取枪插入失败")
        logger.info("  磁吸取枪完成")
        return ChargeState.GUN_PICKUP_RETRACT

    def _handle_gun_pickup_retract(self) -> ChargeState:
        dist = self._distances_cfg().get('gun_pickup_retract_mm', 60.0)
        if not self._do_tool_z_move(-dist):
            raise RuntimeError("取枪后退失败")
        return ChargeState.MOVE_TO_CHARGE_PRE

    def _handle_move_to_charge_pre(self) -> ChargeState:
        # 优先用双目粗定位，fallback 到预设位
        coarse = self.stereo_positioner.get_coarse_pose()
        if coarse is not None:
            logger.info("  双目粗定位: (%.1f, %.1f, %.1f)", *coarse[:3])
            self._set_speed('speed_fast')
            if self.dry_run:
                logger.info("  [DRY RUN] 运动到双目粗定位")
            else:
                if not execute_move(self.robot, coarse,
                                   self._motion_cfg().get('move_timeout_s', MOVE_TIMEOUT)):
                    raise RuntimeError("运动到双目粗定位失败")
        else:
            logger.info("  双目无数据，使用预设充电预定位")
            if not self._move_to_preset('charge_pre'):
                raise RuntimeError("运动到充电预定位失败")
        return ChargeState.ARUCO_CHARGE_ALIGN

    def _handle_aruco_charge_align(self) -> ChargeState:
        if not self._do_aruco_align('charge_port'):
            raise RuntimeError("充电口 ArUco 对准失败")
        return ChargeState.FORCE_INSERT

    def _handle_force_insert(self) -> ChargeState:
        fc_cfg = self.cfg.get('force_control', {})
        dist = self._distances_cfg().get('charge_insert_mm', 80.0)

        if self.dry_run:
            logger.info("  [DRY RUN] 力控插入 %+.1f mm", dist)
            return ChargeState.WAIT_CHARGING

        # 初始化力控
        self.force_ctrl = ForceController(self.robot._robot, fc_cfg)
        self.force_ctrl.setup()

        # 力控下沿工具 Z 移动
        speed = fc_cfg.get('speed_mmps', 20.0)
        if not force_move_along_tool_z(self.robot, dist, speed_mmps=speed):
            raise RuntimeError("力控插入运动失败")

        # 检查力读数
        force_data = self.force_ctrl.read_force()
        if force_data is not None:
            logger.info("  插入后力读数: %s", force_data)

        return ChargeState.WAIT_CHARGING

    def _handle_wait_charging(self) -> ChargeState:
        # TODO: 未来接入充电状态检测（BMS 信号等）
        logger.info("  充电中（当前直接跳过）...")
        return ChargeState.FORCE_RETRACT

    def _handle_force_retract(self) -> ChargeState:
        dist = self._distances_cfg().get('charge_retract_mm', 100.0)
        fc_cfg = self.cfg.get('force_control', {})

        if self.dry_run:
            logger.info("  [DRY RUN] 力控回退 %+.1f mm", -dist)
            return ChargeState.FORCE_TEARDOWN

        speed = fc_cfg.get('speed_mmps', 20.0)
        if not force_move_along_tool_z(self.robot, -dist, speed_mmps=speed):
            raise RuntimeError("力控回退失败")
        return ChargeState.FORCE_TEARDOWN

    def _handle_force_teardown(self) -> ChargeState:
        if self.force_ctrl and self.force_ctrl.is_active:
            self.force_ctrl.teardown()
        return ChargeState.MOVE_TO_GUN_RETURN_PRE

    def _handle_move_to_gun_return_pre(self) -> ChargeState:
        if not self._move_to_preset('gun_return_pre'):
            raise RuntimeError("运动到归枪预定位失败")
        return ChargeState.GUN_RETURN_INSERT

    def _handle_gun_return_insert(self) -> ChargeState:
        dist = self._distances_cfg().get('gun_return_insert_mm', 50.0)
        if not self._do_tool_z_move(dist):
            raise RuntimeError("归枪插入失败")
        logger.info("  归枪完成（磁吸释放）")
        return ChargeState.GUN_RETURN_RETRACT

    def _handle_gun_return_retract(self) -> ChargeState:
        dist = self._distances_cfg().get('gun_return_retract_mm', 60.0)
        if not self._do_tool_z_move(-dist):
            raise RuntimeError("归枪后退失败")
        return ChargeState.MOVE_TO_HOME

    def _handle_move_to_home(self) -> ChargeState:
        if not self._move_to_preset('home'):
            raise RuntimeError("回 Home 失败")
        return ChargeState.DONE


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description='自动充电主流程')
    p.add_argument('--config', default='config/auto_charge.yaml',
                   help='流程配置文件路径')
    p.add_argument('--dry-run', action='store_true',
                   help='不执行运动，仅打印日志')
    p.add_argument('--start-state', default='IDLE',
                   help='从指定状态开始（调试用）')
    p.add_argument('--single-step', action='store_true',
                   help='每步暂停确认')
    p.add_argument('--skip-vehicle', action='store_true',
                   help='跳过车辆检测，立即开始')
    p.add_argument('--robot-ip', default=None,
                   help='覆盖机械臂 IP')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # 加载配置
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(_ROOT, config_path)
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 起始状态
    try:
        start_state = ChargeState(args.start_state)
    except ValueError:
        logger.error("无效状态: %s, 可选: %s",
                     args.start_state, [s.value for s in ChargeState])
        sys.exit(1)

    # 构建状态机
    sm = AutoChargeStateMachine(
        cfg, dry_run=args.dry_run,
        single_step=args.single_step,
        skip_vehicle=args.skip_vehicle,
    )
    sm.state = start_state

    # SIGINT 处理
    def _sigint_handler(sig, frame):
        logger.warning("收到 SIGINT，请求中止 ...")
        sm.request_abort()
    signal.signal(signal.SIGINT, _sigint_handler)

    # 初始化 + 运行
    sm.initialize()
    final_state = sm.run()

    sys.exit(0 if final_state == ChargeState.DONE else 1)


if __name__ == '__main__':
    main()
