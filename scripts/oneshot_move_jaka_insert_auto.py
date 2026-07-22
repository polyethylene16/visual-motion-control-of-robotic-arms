#!/usr/bin/env python3
"""
自动取枪 + 粗定位 + 精定位 + 力控插拔 + 归枪。

用法：
    python scripts/oneshot_move_jaka_insert_auto.py --camera hikvision_normal
    python scripts/oneshot_move_jaka_insert_auto.py --camera hikvision_normal --no-robot
"""

import argparse
from dataclasses import dataclass
import logging
import os
import select
import sys
import termios
import threading
import time
import tty

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np
import yaml

from robovision.cameras import build_camera
from robovision.config.loader import get_config
from robovision.detection.aruco import (
    ArucoDetector, build_raw_aruco_detector, detect_raw_frame,
)
from robovision.geometry.transforms import (
    rotmat_to_euler, rotation_angle_deg,
    pose_to_matrix, matrix_to_pose, compute_new_tool_pose,
    offset_pose_along_tool_axis,
)
from robovision.robot import build_robot
from robovision.calibration.hand_eye import load_hand_eye_result
from robovision.io.pose_file import load_pose_file
from third_party.robot_driver.robot_driver_interface import CartesianPose

try:
    from scripts.magnet_interface import magnet_control, magnet_close
except ImportError:
    def magnet_control(enabled):
        logger.warning("magnet_interface 不可用，跳过磁吸%s", "吸合" if enabled else "断开")
        return False

    def magnet_close():
        return None

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

DEFAULT_MAX_TRANS_MM = 600.0
DEFAULT_MAX_ROT_DEG = 35.0
DEFAULT_SPEED = 4
MOVE_TIMEOUT = 30.0
DEFAULT_JOINT_TOLERANCE_DEG = 0.5
DEFAULT_RETURN_JOINT_SAFETY_WAIT_S = 1.0
INSERT_TOOL_ID = 2
BASE_TOOL_ID = 0

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_FONT_THICK = 1
PROMPT_TEXT_COLOR = (255, 255, 255)

MARKER_DISPLAY_NAMES = {
    "插枪": "Insert",
    "取枪": "Take",
}

PREVIEW_STAGE_NAMES = {
    "等待自动流程": "Waiting for auto flow",
    "运动到取枪 TCP 位置": "Move to gun pickup TCP",
    "取枪视觉对准": "Align gun pickup marker",
    "开启磁吸": "Enable magnet",
    "取枪插入": "Gun pickup insert",
    "取枪退出": "Gun pickup retract",
    "双目粗定位/预设粗定位": "Stereo coarse move",
    "插枪视觉对准": "Align charge marker",
    "插枪普通插入": "Charge insert",
    "力控插入": "Force insert",
    "力控拔出": "Force retract",
    "归枪预备关节点": "Return pre joint",
    "归枪最终关节点": "Return final joint",
    "关闭磁吸并归枪退出(保持按1距离)": "Release magnet and return retract",
}

PREVIEW_STATUS_NAMES = {
    "等待": "WAIT",
    "START": "START",
    "DONE": "DONE",
    "FAIL": "FAIL",
    "ABORT": "ABORT",
}

PREVIEW_TARGET_SIZE = (1280, 720)


@dataclass
class AutoFlowConfig:
    gun_pickup_pose: list
    stereo_coarse_pose: list
    gun_pickup_insert_mm: float
    gun_pickup_retract_mm: float
    charge_insert_mm: float
    move_timeout_s: float
    return_pre_joint: list
    return_final_joint: list


class AutoAbortError(RuntimeError):
    """Raised when the operator requests software abort."""


def _resolve_config_path(config_path, path_value):
    if not path_value:
        return None
    if os.path.isabs(path_value):
        return path_value
    root_candidate = os.path.join(_ROOT, path_value)
    if os.path.exists(root_candidate):
        return root_candidate
    return os.path.join(os.path.dirname(os.path.abspath(config_path)), path_value)


def _load_pose_from_config_file(config_path, pose_path, label):
    resolved = _resolve_config_path(config_path, pose_path)
    if not resolved:
        raise ValueError(f"自动流程配置缺少 {label} 位姿文件路径")
    pose = load_pose_file(resolved)[-1].tolist()
    if len(pose) != 6:
        raise ValueError(f"{label} 位姿必须是 6 个数值: {resolved}")
    return [float(v) for v in pose]


def _load_joint_list(values, label):
    if values is None:
        raise ValueError(f"自动流程配置缺少 {label}")
    if len(values) != 6:
        raise ValueError(f"{label} 必须是 6 个关节角")
    return [float(v) for v in values]


def load_auto_flow_config(config_path, fallback_take_retract_mm):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    positions = cfg.get('positions', {})
    stereo_camera = cfg.get('stereo_camera', {})
    distances = cfg.get('distances', {})
    motion = cfg.get('motion', {})
    return_gun = cfg.get('return_gun', {})

    return AutoFlowConfig(
        gun_pickup_pose=_load_pose_from_config_file(
            config_path, positions.get('gun_pre'), "取枪预位"),
        stereo_coarse_pose=_load_pose_from_config_file(
            config_path, stereo_camera.get('file_path'), "双目粗定位"),
        gun_pickup_insert_mm=float(distances.get('gun_pickup_insert_mm', fallback_take_retract_mm)),
        gun_pickup_retract_mm=float(distances.get('gun_pickup_retract_mm', fallback_take_retract_mm)),
        charge_insert_mm=float(distances.get('charge_insert_mm', 0.0)),
        move_timeout_s=float(motion.get('move_timeout_s', MOVE_TIMEOUT)),
        return_pre_joint=_load_joint_list(return_gun.get('pre_joint'), "return_gun.pre_joint"),
        return_final_joint=_load_joint_list(return_gun.get('final_joint'), "return_gun.final_joint"),
    )


def format_stage_log(index, total, name, status):
    return f"[AUTO][{int(index):02d}/{int(total):02d}] {status} {name}"


def handle_abort_key(ch, abort_event):
    if ch in ("q", "Q", "\x1b"):
        abort_event.set()
        return True
    return False


def check_abort(abort_event, context=""):
    if abort_event.is_set():
        suffix = f": {context}" if context else ""
        raise AutoAbortError(f"用户请求软件中止{suffix}")


def sleep_with_abort(duration_s, abort_event, interval_s=0.1, sleep_fn=time.sleep):
    deadline = time.time() + max(0.0, float(duration_s))
    while True:
        check_abort(abort_event)
        remaining = deadline - time.time()
        if remaining <= 0:
            return True
        sleep_fn(min(float(interval_s), remaining))


def _read_keba_motion_status(robot):
    """Return common KEBA motion status: 0 idle/done, 1 busy, None if unreadable."""
    get_status = getattr(robot, 'get_status', None)
    if callable(get_status):
        status = get_status()
        if status is not None:
            return int(status)

    for attr in ('get_keba_motion_done', 'arm_get_motionStatus'):
        read_done = getattr(robot, attr, None)
        if callable(read_done):
            done = read_done()
            if done is not None:
                return 0 if int(done) == 1 else 1

    return None


def wait_keba_motion_done(
    robot,
    abort_event,
    timeout_s=30.0,
    poll_interval_s=0.1,
    sleep_fn=time.sleep,
    context="KEBA 运动完成标志位",
):
    """Wait until KEBA reports the active motion entered busy and returned to done."""
    timeout_s = None if timeout_s is None else float(timeout_s)
    deadline = None if timeout_s is None else time.time() + max(0.0, timeout_s)
    seen_busy = False
    while True:
        check_abort(abort_event, f"等待 {context}")
        status = _read_keba_motion_status(robot)
        if status == 1:
            seen_busy = True
        elif status == 0 and seen_busy:
            logger.info("%s已确认", context)
            return True
        if deadline is not None and time.time() >= deadline:
            raise RuntimeError(f"等待 {context}超时")
        if status is None:
            logger.debug("%s暂不可读，继续等待", context)
        sleep_fn(float(poll_interval_s))


def execute_joint_move_and_wait(
    robot,
    joints,
    label,
    abort_event,
    timeout_s=30.0,
    poll_interval_s=0.1,
    tolerance_deg=DEFAULT_JOINT_TOLERANCE_DEG,
    safety_wait_s=DEFAULT_RETURN_JOINT_SAFETY_WAIT_S,
    sleep_fn=time.sleep,
):
    move_joint = getattr(robot, 'arm_move_joint', None)
    if not callable(move_joint):
        raise RuntimeError("当前机械臂驱动不支持 arm_move_joint，无法执行归枪关节运动")

    if safety_wait_s > 0:
        logger.info("%s执行前安全等待 %.2fs", label, safety_wait_s)
        sleep_with_abort(
            float(safety_wait_s),
            abort_event,
            interval_s=poll_interval_s,
            sleep_fn=sleep_fn,
        )

    try:
        ret = move_joint(
            joints,
            wait=True,
            timeout_s=timeout_s,
            tolerance_deg=tolerance_deg,
            poll_interval_s=poll_interval_s,
        )
    except TypeError as exc:
        raise RuntimeError(
            "当前机械臂驱动 arm_move_joint 不支持阻塞等待参数，"
            "请使用已实现阻塞关节运动的 KEBA 驱动"
        ) from exc
    if ret is False:
        raise RuntimeError(f"{label}失败")

    if safety_wait_s > 0:
        logger.info("%s到位后安全等待 %.2fs", label, safety_wait_s)
        sleep_with_abort(
            float(safety_wait_s),
            abort_event,
            interval_s=poll_interval_s,
            sleep_fn=sleep_fn,
        )
    return True


def run_return_release_and_retract(set_magnet_fn, retract_fn):
    if not set_magnet_fn(False):
        return False
    return bool(retract_fn())


def wait_force_safety_delay(
    abort_event,
    wait_s,
    label,
    poll_interval_s=0.1,
    sleep_fn=time.sleep,
):
    logger.info("%s完成后安全等待 %.2fs", label, wait_s)
    sleep_with_abort(
        float(wait_s),
        abort_event,
        interval_s=poll_interval_s,
        sleep_fn=sleep_fn,
    )
    return True


def pick_stable_alignment_context(contexts, max_spread_mm):
    if not contexts:
        return None, None

    ordered = sorted(contexts, key=lambda item: float(item["aruco_norm"]))
    spread = float(ordered[-1]["aruco_norm"] - ordered[0]["aruco_norm"])
    if spread > float(max_spread_mm):
        return None, spread
    return ordered[len(ordered) // 2], spread


def should_finish_alignment(attempt, aruco_norm_mm, success_mm=1.0, min_attempts=4):
    return int(attempt) >= int(min_attempts) and float(aruco_norm_mm) <= float(success_mm)


def handle_step_key(ch, step_event, step_key):
    if step_event is None:
        return False
    if ch == step_key:
        step_event.set()
        return True
    return False


def wait_manual_step(step_event, abort_event, label, step_key="g",
                     poll_interval_s=0.1, sleep_fn=time.sleep):
    logger.info("[AUTO][STEP] 等待按键 '%s' 执行：%s", step_key, label)
    while not step_event.is_set():
        check_abort(abort_event, f"等待手动单步确认: {label}")
        sleep_fn(float(poll_interval_s))
    step_event.clear()
    check_abort(abort_event, f"手动单步确认后: {label}")
    return True


def run_auto_stage(
    index,
    total,
    name,
    action,
    abort_event,
    stage_state,
    stage_lock,
    manual_step=False,
    step_event=None,
    step_key="g",
    sleep_fn=time.sleep,
):
    if manual_step:
        wait_manual_step(
            step_event,
            abort_event,
            f"阶段 {int(index):02d}/{int(total):02d} {name}",
            step_key=step_key,
            sleep_fn=sleep_fn,
        )
    check_abort(abort_event, name)
    with stage_lock:
        stage_state.update({
            "status": "START",
            "index": int(index),
            "total": int(total),
            "name": name,
            "alignment": None,
        })
    logger.info(format_stage_log(index, total, name, "START"))
    try:
        result = action()
    except AutoAbortError:
        with stage_lock:
            stage_state["status"] = "ABORT"
        logger.warning(format_stage_log(index, total, name, "ABORT"))
        raise
    except Exception:
        with stage_lock:
            stage_state["status"] = "FAIL"
        logger.exception(format_stage_log(index, total, name, "FAIL"))
        raise
    check_abort(abort_event, name)
    with stage_lock:
        stage_state["status"] = "DONE"
    logger.info(format_stage_log(index, total, name, "DONE"))
    return result


def start_abort_key_listener(abort_event, stop_event, step_event=None, step_key="g"):
    def _listen():
        if not sys.stdin.isatty():
            logger.info("[AUTO][ABORT] stdin 不是 TTY，键盘软件中止监听未启用")
            return

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            logger.info("[AUTO][ABORT] 按 q 或 Esc 可请求软件中止（不等同硬件急停）")
            while not stop_event.is_set() and not abort_event.is_set():
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not readable:
                    continue
                ch = sys.stdin.read(1)
                if handle_abort_key(ch, abort_event):
                    logger.warning("[AUTO][ABORT] 收到键盘中止请求")
                    return
                if handle_step_key(ch, step_event, step_key):
                    logger.info("[AUTO][STEP] 收到键盘单步确认")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    thread = threading.Thread(target=_listen, daemon=True)
    thread.start()
    return thread


def aruco_to_matrix(data: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = data['R_m2c']
    T[:3, 3] = data['tvec_m2c'].flatten()
    return T


def compute_pose_error(T_g2b_cur, T_g2b_target):
    T_delta = np.linalg.inv(T_g2b_cur) @ T_g2b_target
    trans_err = float(np.linalg.norm(T_delta[:3, 3]))
    rot_err = rotation_angle_deg(np.eye(3), T_delta[:3, :3])
    return trans_err, rot_err


def compute_pose_error_in_frame(T_g2b_cur, T_g2b_ref):
    R_ref = T_g2b_ref[:3, :3]
    t_diff_base = T_g2b_cur[:3, 3] - T_g2b_ref[:3, 3]
    trans_xyz = R_ref.T @ t_diff_base
    trans_norm = float(np.linalg.norm(trans_xyz))
    R_delta = R_ref.T @ T_g2b_cur[:3, :3]
    rot_err = rotation_angle_deg(np.eye(3), R_delta)
    return trans_xyz, trans_norm, rot_err


def put_text(img, text, y, color=(200, 200, 200)):
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, (0, 0, 0), _FONT_THICK + 2)
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, color, _FONT_THICK)


def marker_display_name(marker_type):
    return MARKER_DISPLAY_NAMES.get(marker_type, "Unknown")


def preview_stage_name(stage_name):
    return PREVIEW_STAGE_NAMES.get(stage_name, stage_name if stage_name.isascii() else "Auto stage")


def preview_status_name(status):
    return PREVIEW_STATUS_NAMES.get(status, status if str(status).isascii() else "WAIT")


def draw_marker_overlay(vis, detections, insert_marker_id, takegun_marker_id):
    marker_labels = {
        insert_marker_id: "Insert",
        takegun_marker_id: "Take",
    }
    for marker_id, data in detections.items():
        corners = data.get('filtered_corners')
        if corners is None:
            corners = data.get('raw_corners')
        if corners is None:
            continue
        pts = np.asarray(corners, dtype=np.int32).reshape(-1, 1, 2)
        color = (0, 255, 0)
        if marker_id == insert_marker_id:
            color = (255, 180, 0)
        elif marker_id == takegun_marker_id:
            color = (0, 200, 255)
        cv2.polylines(vis, [pts], True, color, 2)
        label = marker_labels.get(marker_id, f"ID{marker_id}")
        x, y = pts.reshape(-1, 2)[0]
        cv2.putText(vis, f"{label} ID{marker_id}", (int(x), max(20, int(y) - 8)),
                    _FONT, _FONT_SCALE, (0, 0, 0), _FONT_THICK + 2)
        cv2.putText(vis, f"{label} ID{marker_id}", (int(x), max(20, int(y) - 8)),
                    _FONT, _FONT_SCALE, color, _FONT_THICK)


def make_preview_frame(frame, detections, stage_state, insert_marker_id, takegun_marker_id):
    vis = frame.copy()
    draw_marker_overlay(vis, detections, insert_marker_id, takegun_marker_id)

    h, w = vis.shape[:2]
    target_w, target_h = PREVIEW_TARGET_SIZE
    if w != target_w or h != target_h:
        interpolation = cv2.INTER_AREA if w > target_w or h > target_h else cv2.INTER_LINEAR
        vis = cv2.resize(vis, (target_w, target_h), interpolation=interpolation)
        h, w = vis.shape[:2]

    y = 24
    stage_status = preview_status_name(stage_state.get("status", "WAIT"))
    stage_index = stage_state.get("index", 0)
    stage_total = stage_state.get("total", 0)
    stage_name = preview_stage_name(stage_state.get("name", "等待自动流程"))
    if stage_total:
        put_text(vis, f"AUTO [{stage_index:02d}/{stage_total:02d}] {stage_status} {stage_name}",
                 y, (255, 255, 255))
    else:
        put_text(vis, f"AUTO {stage_status} {stage_name}", y, (255, 255, 255))
    y += 28

    insert_seen = insert_marker_id in detections
    take_seen = takegun_marker_id in detections
    put_text(vis, f"Marker Take(ID{takegun_marker_id}): {'OK' if take_seen else 'MISS'}"
                  f"  Insert(ID{insert_marker_id}): {'OK' if insert_seen else 'MISS'}",
             y, (0, 255, 0) if (insert_seen or take_seen) else (0, 0, 255))
    y += 28

    align = stage_state.get("alignment")
    if align:
        err_color = (0, 255, 0) if align["aruco_norm"] <= 1.0 else (
            (0, 200, 255) if align["aruco_norm"] < 10.0 else (0, 0, 255))
        put_text(vis, f"{marker_display_name(align['marker_type'])} Error:"
                      f" {align['aruco_norm']:.2f} mm  {align['aruco_rot']:.2f} deg",
                 y, err_color)
        y += 28
        xyz = align.get("aruco_xyz")
        if xyz is not None:
            put_text(vis, f"  dX={xyz[0]:+.2f} dY={xyz[1]:+.2f} dZ={xyz[2]:+.2f} mm",
                     y, err_color)

    put_text(vis, "q/Esc: software abort", h - 15, (140, 140, 140))
    return vis


def tcp_pose_to_mm(tcp_pose, robot_cfg):
    """把驱动返回的 TCP 位姿转换为本脚本内部统一使用的 mm/deg。"""
    if tcp_pose is None:
        return None
    pose = [float(v) for v in tcp_pose]
    unit = getattr(robot_cfg, 'tcp_position_unit', 'mm')
    if unit == 'm':
        pose[:3] = [v * 1000.0 for v in pose[:3]]
    elif unit != 'mm':
        raise ValueError(f"不支持的 TCP 位置单位: {unit}")
    return pose


def get_robot_tcp_pose_mm(robot, robot_cfg):
    try:
        return tcp_pose_to_mm(robot.get_tcp_pose(), robot_cfg)
    except Exception as exc:
        logger.debug("读取 TCP 失败: %s", exc)
        return None


def get_tcp_pose_in_tool_mm(robot, robot_cfg, tool_id, label=None):
    try:
        return tcp_pose_to_mm(get_tcp_pose_in_tool(robot, tool_id, label=label), robot_cfg)
    except Exception as exc:
        logger.debug("读取 tool %s TCP 失败: %s", label or tool_id, exc)
        return None


def execute_move(robot, step_pose_6dof, timeout=MOVE_TIMEOUT):
    cart = CartesianPose(
        x=step_pose_6dof[0], y=step_pose_6dof[1], z=step_pose_6dof[2],
        rx=step_pose_6dof[3], ry=step_pose_6dof[4], rz=step_pose_6dof[5],
    )
    logger.info("执行运动...")
    ok = robot.move_and_wait(cart, timeout=timeout)
    if ok:
        logger.info("运动完成")
    else:
        logger.warning("运动超时或失败")
    return ok


def execute_move_and_wait_motion_done(
    robot,
    step_pose_6dof,
    abort_event,
    initial_wait_s=8.0,
    done_timeout_s=30.0,
    poll_interval_s=0.1,
    sleep_fn=time.sleep,
):
    cart = CartesianPose(
        x=step_pose_6dof[0], y=step_pose_6dof[1], z=step_pose_6dof[2],
        rx=step_pose_6dof[3], ry=step_pose_6dof[4], rz=step_pose_6dof[5],
    )
    move_and_wait = getattr(robot, 'move_and_wait', None)
    if not callable(move_and_wait):
        return execute_move(robot, step_pose_6dof, timeout=done_timeout_s)

    logger.info("执行运动...")
    ok = move_and_wait(cart, timeout=done_timeout_s)
    if not ok:
        logger.warning("运动失败或超时")
        return False
    logger.info("运动完成")
    return True


def execute_keba_force_mode(
    robot,
    mode,
    displace_target=0,
    timeout_s=30.0,
    poll_interval_s=0.1,
):
    """执行 KEBA mode_1/mode_3 力控动作。"""
    move_force = getattr(robot, 'move_force', None)
    if not callable(move_force):
        logger.warning("当前机械臂驱动不支持 KEBA 力控模式")
        return False

    logger.info("执行 KEBA 力控模式%d...", int(mode))
    try:
        ok = move_force(
            int(mode),
            displace_target=int(displace_target),
            wait=True,
            timeout_s=float(timeout_s),
            poll_interval_s=float(poll_interval_s),
        )
    except TypeError:
        ok = move_force(int(mode), displace_target=int(displace_target))
    if ok:
        logger.info("KEBA 力控模式%d已下发", int(mode))
    else:
        logger.warning("KEBA 力控模式%d下发失败", int(mode))
    return bool(ok)


from robovision.robot.tool_coord import (
    ensure_tool_id, get_tcp_pose_in_tool, check_oneshot_safety,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='一次性到位 + 工具坐标系插入')
    parser.add_argument('--camera', type=str, default=None,
                        help='cameras.yaml 中的相机名称')
    parser.add_argument('--hand-eye', type=str, default='data/handeye_eye_in_hand/hand_eye_result.txt',
                        help='手眼标定结果文件（4x4 矩阵）')
    parser.add_argument('--aruco-ref', type=str, default='data/aruco/aruco_pose_ref.txt',
                        help='参考插枪 ArUco 位姿文件')
    parser.add_argument('--aruco-ref-takegun', type=str, default='data/aruco/aruco_pose_ref_takegun.txt',
                        help='参考取枪 ArUco 位姿文件')
    parser.add_argument('--target-marker', type=int, default=2,
                        help='ArUco Marker ID（插枪，默认 2）')
    parser.add_argument('--takegun-marker', type=int, default=0,
                        help='取枪 ArUco Marker ID（默认 0）')
    parser.add_argument('--robot-ip', type=str, default=None,
                        help='机械臂 IP（覆盖 config/robot.yaml）')
    parser.add_argument('--robot-driver', type=str, default=None,
                        choices=['jaka', 'modbus', 'crp', 'keba'],
                        help='机械臂驱动类型')
    parser.add_argument('--no-robot', action='store_true',
                        help='不连接机械臂，仅打印计算结果')
    parser.add_argument('--max-trans', type=float, default=DEFAULT_MAX_TRANS_MM,
                        help=f'最大允许平移 mm（默认 {DEFAULT_MAX_TRANS_MM}）')
    parser.add_argument('--max-rot', type=float, default=DEFAULT_MAX_ROT_DEG,
                        help=f'最大允许旋转 deg（默认 {DEFAULT_MAX_ROT_DEG}）')
    parser.add_argument('--speed', type=int, default=DEFAULT_SPEED,
                        help=f'运动速度 %%（默认 {DEFAULT_SPEED}）')
    parser.add_argument('--insert-cm-insert', type=float, default=9.5,
                        help='兼容保留参数；自动流程插枪普通插入距离优先读取配置')
    parser.add_argument('--insert-cm-take', type=float, default=35.2,
                        help='自动流程取枪插入/退出距离的兜底值，单位 cm')
    parser.add_argument('--return-gun-up', type=float, default=0.3,
                        help=argparse.SUPPRESS)
    parser.add_argument('--return-gun-left', type=float, default=0.2,
                        help=argparse.SUPPRESS)
    parser.add_argument('--move-timeout', type=float, default=MOVE_TIMEOUT,
                        help=f'普通运动等待超时秒数（默认 {MOVE_TIMEOUT}）')
    parser.add_argument('--force-retract-target', type=int, default=70,
                        help='KEBA mode_3 力控拔枪目标位移（默认 70）')
    parser.add_argument('--auto', action='store_true', default=True,
                        help=argparse.SUPPRESS)
    parser.add_argument('--auto-config', type=str, default='config/auto_charge.yaml',
                        help='自动流程配置文件')
    parser.add_argument('--align-min-attempts', type=int, default=4,
                        help='自动视觉对准最少次数（默认 4）')
    parser.add_argument('--align-max-attempts', type=int, default=6,
                        help='自动视觉对准最大次数（默认 6）')
    parser.add_argument('--align-success-mm', type=float, default=1.0,
                        help='自动视觉对准成功阈值 mm（默认 1.0）')
    parser.add_argument('--align-settle-s', type=float, default=0.4,
                        help='每次视觉对准取样前等待画面稳定的秒数（默认 0.4）')
    parser.add_argument('--align-stable-samples', type=int, default=5,
                        help='自动视觉对准稳定窗口有效帧数（默认 5）')
    parser.add_argument('--align-stable-timeout-s', type=float, default=5.0,
                        help='等待稳定视觉窗口的超时秒数（默认 5.0）')
    parser.add_argument('--align-stable-spread-mm', type=float, default=0.5,
                        help='稳定窗口内 ArUco 平移误差最大波动 mm（默认 0.5）')
    parser.add_argument('--force-insert-active-wait-s', type=float, default=0.0,
                        help='兼容保留参数；力控插入现已由驱动阻塞等待完成（默认 0.0）')
    parser.add_argument('--force-insert-wait-s', type=float, default=6.0,
                        help='力控插入完成后额外保持再拔出的秒数（默认 6.0）')
    parser.add_argument('--force-insert-done-timeout-s', type=float, default=30.0,
                        help='固定等待后继续等待 KEBA 插枪完成标志位的超时秒数（默认 30.0）')
    parser.add_argument('--force-retract-wait-s', type=float, default=12.0,
                        help='力控拔出完成后安全等待再归枪的秒数（默认 5.0）')
    parser.add_argument('--force-retract-done-timeout-s', type=float, default=30.0,
                        help='固定等待后继续等待 KEBA 拔枪完成标志位的超时秒数（默认 30.0）')
    parser.add_argument('--return-joint-initial-wait-s', type=float, default=8.0,
                        help=argparse.SUPPRESS)
    parser.add_argument('--return-joint-safety-wait-s', type=float,
                        default=DEFAULT_RETURN_JOINT_SAFETY_WAIT_S,
                        help=f'归枪关节运动前后安全等待秒数（默认 {DEFAULT_RETURN_JOINT_SAFETY_WAIT_S}）')
    parser.add_argument('--return-joint-tolerance-deg', type=float,
                        default=DEFAULT_JOINT_TOLERANCE_DEG,
                        help=f'归枪关节运动到位容差，单位 deg（默认 {DEFAULT_JOINT_TOLERANCE_DEG}）')
    parser.add_argument('--manual-step', action='store_true',
                        help='调试模式：每按一次单步键才执行下一个自动流程阶段')
    parser.add_argument('--step-key', type=str, default='g',
                        help="自动流程阶段单步确认按键（默认 'g'）")
    parser.add_argument('--stage14-retract-initial-wait-s', type=float, default=8.0,
                        help='第14步 z 轴退出下发后，读取 KEBA 完成标志前的固定等待秒数（默认 8.0）')
    parser.add_argument('--stage14-retract-done-timeout-s', type=float, default=30.0,
                        help='第14步 z 轴退出固定等待后继续等待 KEBA 完成标志位的超时秒数（默认 30.0）')
    parser.add_argument('--raw', action='store_true',
                        help='使用 RAW 检测模式（固定 IPPE_SQUARE，且不使用时序滤波）')
    parser.add_argument('--no-temporal-filter', action='store_true',
                        help='关闭 Kalman 角点滤波和位姿时序平滑（仅影响标准检测模式）')
    parser.add_argument('--no-show', dest='show', action='store_false',
                        help='关闭相机画面预览窗口')
    parser.set_defaults(show=True)
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    if len(args.step_key) != 1:
        raise ValueError("--step-key 必须是单个字符")

    insert_mm_take = args.insert_cm_take * 10.0

    # 磁吸状态
    magnet_state = False

    cfg = get_config()
    marker_cfg = cfg.get_marker()
    detection_cfg = cfg.get_detection()
    robot_cfg = cfg.get_robot(driver=args.robot_driver)

    T_c2g = load_hand_eye_result(args.hand_eye)
    logger.info("手眼标定加载成功: t=[%.2f, %.2f, %.2f]",
                T_c2g[0, 3], T_c2g[1, 3], T_c2g[2, 3])

    # 插枪参考位姿加载
    T_aruco2cam_ref_insert = None
    if os.path.isfile(args.aruco_ref):
        ref_pose = load_pose_file(args.aruco_ref)[-1]
        T_aruco2cam_ref_insert = pose_to_matrix(ref_pose)
        logger.info("插枪参考位姿已加载: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.aruco_ref, *ref_pose[:3])
    else:
        logger.info("插枪参考位姿文件不存在，请先用 v3 手动标定并保存")

    # 取枪参考位姿加载
    T_aruco2cam_ref_takegun = None
    if os.path.isfile(args.aruco_ref_takegun):
        ref_pose_take = load_pose_file(args.aruco_ref_takegun)[-1]
        T_aruco2cam_ref_takegun = pose_to_matrix(ref_pose_take)
        logger.info("取枪参考位姿已加载: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.aruco_ref_takegun, *ref_pose_take[:3])
    else:
        logger.info("取枪参考位姿文件不存在，请先用 v3 手动标定并保存")

    # 插枪TCP参考路径
    tcp_ref_path_insert = args.aruco_ref.replace('aruco_pose_ref', 'tcp_ref')
    T_g2b_ref_insert = None
    if os.path.isfile(tcp_ref_path_insert):
        tcp_ref_pose = load_pose_file(tcp_ref_path_insert)[-1]
        T_g2b_ref_insert = pose_to_matrix(tcp_ref_pose)
        logger.info("插枪参考 TCP(坐标系0) 已加载: t=[%.2f, %.2f, %.2f] mm", *tcp_ref_pose[:3])

    # 取枪TCP参考路径
    tcp_ref_path_takegun = args.aruco_ref_takegun.replace('aruco_pose_ref_takegun', 'tcp_ref_takegun')
    T_g2b_ref_takegun = None
    if os.path.isfile(tcp_ref_path_takegun):
        tcp_ref_pose_take = load_pose_file(tcp_ref_path_takegun)[-1]
        T_g2b_ref_takegun = pose_to_matrix(tcp_ref_pose_take)
        logger.info("取枪参考 TCP(坐标系0) 已加载: t=[%.2f, %.2f, %.2f] mm", *tcp_ref_pose_take[:3])

    robot = None
    robot_connected = False
    if not args.no_robot:
        if args.robot_ip:
            robot_cfg.ip = args.robot_ip
        robot = build_robot(robot_cfg)
        robot_connected = robot.connect()
        if robot_connected:
            if hasattr(robot, 'set_speed'):
                ret = robot.set_speed(args.speed)
                logger.info("速度设置 → %d%%: %s", args.speed,
                            "OK" if ret == 0 else f"失败({ret})")
            else:
                logger.info("当前机械臂驱动不支持速度设置（KEBA 等）")
            ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(法兰)")
        else:
            logger.warning("机械臂连接失败")
    else:
        logger.info("--no-robot 模式：不连接机械臂，仅计算")

    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    K = intrinsics.camera_matrix
    dist = intrinsics.dist_coeffs

    use_raw = args.raw
    use_temporal_filter = not args.no_temporal_filter
    if use_raw:
        raw_detector = build_raw_aruco_detector(marker_cfg.dictionary)
        valid_ids = set(marker_cfg.valid_ids)
        marker_sizes = marker_cfg.marker_sizes
        detector = None
        logger.info("检测模式: RAW (IPPE_SQUARE, 无滤波)")
    else:
        detector = ArucoDetector.from_config(intrinsics, marker_cfg, detection_cfg)
        detector.set_temporal_filter(use_temporal_filter)
        raw_detector = None
        logger.info("检测模式: ArucoDetector (%s, 多方法 PnP)",
                    "时序滤波开启" if use_temporal_filter else "无时序滤波")

    # 标记ID配置
    insert_marker_id = args.target_marker
    takegun_marker_id = args.takegun_marker
    det_lock = threading.Lock()
    latest_det = {}
    latest_det_frame = None
    stop_event = threading.Event()
    abort_event = threading.Event()
    abort_listener_stop = threading.Event()
    stage_lock = threading.Lock()
    stage_state = {
        "status": "WAIT",
        "index": 0,
        "total": 0,
        "name": "等待自动流程",
        "alignment": None,
    }

    def _detection_loop():
        nonlocal latest_det, latest_det_frame
        while not stop_event.is_set():
            ok_d, frm = camera.read_frame()
            if not ok_d or frm is None:
                time.sleep(0.005)
                continue
            frm = frm.copy()
            if use_raw:
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY) if frm.ndim == 3 else frm
                result = detect_raw_frame(gray, raw_detector, valid_ids, marker_sizes, K, dist)
            else:
                result = detector.detect(frm)
            with det_lock:
                latest_det = result
                latest_det_frame = frm

    manual_step_enabled = bool(args.manual_step)
    step_event = threading.Event() if manual_step_enabled else None
    active_step_event = step_event
    active_step_key = args.step_key
    det_thread = threading.Thread(target=_detection_loop, daemon=True)
    det_thread.start()
    abort_thread = start_abort_key_listener(
        abort_event,
        abort_listener_stop,
        step_event=active_step_event,
        step_key=active_step_key,
    )
    preview_thread = None

    def _preview_loop():
        win = "JAKA Auto Insert Preview"
        try:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, *PREVIEW_TARGET_SIZE)
        except cv2.error as exc:
            logger.warning("画面预览窗口创建失败，已关闭预览: %s", exc)
            return

        logger.info("[AUTO][PREVIEW] 画面预览已开启，窗口内按 q 或 Esc 可请求软件中止")
        while not stop_event.is_set() and not abort_event.is_set():
            with det_lock:
                frame = None if latest_det_frame is None else latest_det_frame.copy()
                det = dict(latest_det)
            if frame is None:
                time.sleep(0.02)
                continue
            with stage_lock:
                state = dict(stage_state)
                if stage_state.get("alignment") is not None:
                    state["alignment"] = dict(stage_state["alignment"])
            vis = make_preview_frame(
                frame, det, state, insert_marker_id, takegun_marker_id)
            try:
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as exc:
                logger.warning("画面预览刷新失败，已关闭预览: %s", exc)
                return
            if key in (ord('q'), 27):
                abort_event.set()
                logger.warning("[AUTO][ABORT] 收到预览窗口中止请求")
                return
            if key != 255 and handle_step_key(chr(key), active_step_event, active_step_key):
                logger.info("[AUTO][STEP] 收到预览窗口单步确认")
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass

    if args.show:
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            logger.warning("未检测到 DISPLAY，画面预览未开启；如需无窗口运行可显式使用 --no-show")
        else:
            preview_thread = threading.Thread(target=_preview_loop, daemon=True)
            preview_thread.start()
    else:
        logger.info("画面预览已通过 --no-show 关闭")

    logger.info("自动流程就绪：磁吸取枪 → 双目粗定位 → 单目细定位 → 力控插拔 → 归枪 (检测线程已启动)")

    auto_config_path = args.auto_config
    if not os.path.isabs(auto_config_path):
        auto_config_path = os.path.join(_ROOT, auto_config_path)
    auto_cfg = load_auto_flow_config(
        auto_config_path,
        fallback_take_retract_mm=insert_mm_take,
    )
    logger.info("自动流程配置已加载: %s", auto_config_path)

    def _read_alignment_context(marker_type):
        check_abort(abort_event, f"读取{marker_type}对准上下文")
        marker_id = takegun_marker_id if marker_type == "取枪" else insert_marker_id
        T_ref = T_aruco2cam_ref_takegun if marker_type == "取枪" else T_aruco2cam_ref_insert
        if T_ref is None:
            return None

        with det_lock:
            det = dict(latest_det)
        target = det.get(marker_id)
        if target is None:
            return None

        tcp_now = get_robot_tcp_pose_mm(robot, robot_cfg) if robot_connected else None
        if tcp_now is None:
            return None

        T_g2b_now = pose_to_matrix(tcp_now)
        T_cur = aruco_to_matrix(target)
        T_target = compute_new_tool_pose(
            base_from_tool_old=T_g2b_now,
            cam_from_target_old=T_cur,
            tool_from_cam=T_c2g,
            cam_from_target_new=T_ref,
        )
        trans, rot = compute_pose_error(T_g2b_now, T_target)
        aruco_xyz, aruco_norm, aruco_rot = compute_pose_error_in_frame(T_cur, T_ref)
        return {
            "target_pose": matrix_to_pose(T_target),
            "trans_err": trans,
            "rot_err": rot,
            "aruco_norm": aruco_norm,
            "aruco_rot": aruco_rot,
            "aruco_xyz": aruco_xyz,
        }

    def _wait_alignment_context(marker_type, timeout_s=None):
        sample_count = max(1, int(args.align_stable_samples))
        timeout_s = args.align_stable_timeout_s if timeout_s is None else timeout_s
        if args.align_settle_s > 0:
            sleep_with_abort(args.align_settle_s, abort_event, interval_s=0.05)

        deadline = time.time() + float(timeout_s)
        samples = []
        last_spread = None
        while time.time() < deadline:
            check_abort(abort_event, f"等待{marker_type}视觉检测")
            ctx = _read_alignment_context(marker_type)
            if ctx is not None:
                samples.append(ctx)
                if len(samples) > sample_count:
                    samples.pop(0)
                if len(samples) >= sample_count:
                    chosen, spread = pick_stable_alignment_context(
                        samples, args.align_stable_spread_mm)
                    last_spread = spread
                    if chosen is not None:
                        chosen = dict(chosen)
                        chosen["stable_samples"] = len(samples)
                        chosen["stable_spread_mm"] = spread
                        return chosen
            sleep_with_abort(0.05, abort_event, interval_s=0.05)
        if last_spread is not None:
            logger.warning(
                "等待%s视觉稳定超时: 最近%d帧 ArUco误差波动=%.2f mm > %.2f mm",
                marker_type, len(samples), last_spread, args.align_stable_spread_mm,
            )
        return None

    def _auto_align(marker_type):
        check_abort(abort_event, f"{marker_type}视觉对准")
        if args.align_min_attempts <= 0:
            raise RuntimeError("--align-min-attempts 必须大于 0")
        if args.align_max_attempts <= 0:
            raise RuntimeError("--align-max-attempts 必须大于 0")
        if args.align_min_attempts > args.align_max_attempts:
            raise RuntimeError("--align-min-attempts 不能大于 --align-max-attempts")

        for attempt in range(1, args.align_max_attempts + 1):
            check_abort(abort_event, f"{marker_type}视觉对准第 {attempt} 次")
            ctx = _wait_alignment_context(marker_type)
            if ctx is None:
                raise RuntimeError(f"自动{marker_type}对准失败：未检测到 marker 或无法读取 TCP")
            logger.info(
                "自动%s对准 #%d/%d: ArUco误差=%.2f mm %.2f deg, 运动误差=%.2f mm %.2f deg, 稳定窗口=%d帧 %.2f mm",
                marker_type, attempt, args.align_max_attempts,
                ctx["aruco_norm"], ctx["aruco_rot"], ctx["trans_err"], ctx["rot_err"],
                ctx.get("stable_samples", 1), ctx.get("stable_spread_mm", 0.0),
            )
            with stage_lock:
                stage_state["alignment"] = {
                    "marker_type": marker_type,
                    "aruco_norm": ctx["aruco_norm"],
                    "aruco_rot": ctx["aruco_rot"],
                    "aruco_xyz": ctx["aruco_xyz"],
                }
            if should_finish_alignment(
                attempt,
                ctx["aruco_norm"],
                success_mm=args.align_success_mm,
                min_attempts=args.align_min_attempts,
            ):
                logger.info(
                    "自动%s对准已达阈值 %.2f mm，已完成最少 %d 次对准",
                    marker_type, args.align_success_mm, args.align_min_attempts,
                )
                return True

            safe, reason = check_oneshot_safety(
                ctx["trans_err"], ctx["rot_err"], args.max_trans, args.max_rot)
            if not safe:
                raise RuntimeError(reason)
            if args.no_robot:
                logger.info("[DRY RUN] 不执行自动%s对准运动", marker_type)
                return True
            if not ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(法兰)"):
                raise RuntimeError("切换到法兰工具坐标系失败")
            if not execute_move(robot, ctx["target_pose"], timeout=args.move_timeout):
                raise RuntimeError(f"自动{marker_type}对准运动失败")

        ctx = _wait_alignment_context(marker_type)
        if ctx is not None and ctx["aruco_norm"] <= args.align_success_mm:
            logger.info("自动%s对准已达阈值 %.2f mm", marker_type, args.align_success_mm)
            return True
        last_err = "unknown" if ctx is None else f"{ctx['aruco_norm']:.2f} mm"
        raise RuntimeError(f"自动{marker_type}对准超过次数仍未达标，最后误差={last_err}")

    def _auto_move_pose(pose, label, timeout=None):
        check_abort(abort_event, label)
        logger.info("%s: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", label, *pose)
        if args.no_robot:
            logger.info("[DRY RUN] 不执行%s", label)
            return True
        if not robot_connected:
            raise RuntimeError(f"{label}失败：机械臂未连接")
        if not ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(法兰)"):
            raise RuntimeError("切换到法兰工具坐标系失败")
        if not execute_move(robot, pose, timeout=timeout or args.move_timeout):
            raise RuntimeError(f"{label}运动失败")
        return True

    def _auto_tool_z_move(distance_mm, label, wait_motion_done=False):
        check_abort(abort_event, label)
        if args.no_robot:
            logger.info("[DRY RUN] 不执行%s: %.2f mm", label, distance_mm)
            return True
        if not robot_connected:
            raise RuntimeError(f"{label}失败：机械臂未连接")
        current_tool_pose = get_tcp_pose_in_tool_mm(
            robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(插入工具)")
        if current_tool_pose is None:
            raise RuntimeError(f"{label}失败：无法读取当前 2 号工具坐标系 TCP")
        target_pose_tool = offset_pose_along_tool_axis(current_tool_pose, float(distance_mm), axis='z')
        safe, reason = check_oneshot_safety(abs(distance_mm), 0.0, args.max_trans, args.max_rot)
        if not safe:
            raise RuntimeError(reason)
        logger.info("%s: 沿工具 z 轴移动 %.2f mm", label, distance_mm)
        logger.info("  坐标系2当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                    *current_tool_pose)
        logger.info("  坐标系2目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                    *target_pose_tool)
        if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(插入工具)"):
            raise RuntimeError("切换到插入工具坐标系失败")
        if wait_motion_done:
            ok = execute_move_and_wait_motion_done(
                robot,
                target_pose_tool,
                abort_event,
                initial_wait_s=args.stage14_retract_initial_wait_s,
                done_timeout_s=args.stage14_retract_done_timeout_s,
                poll_interval_s=0.1,
            )
        else:
            ok = execute_move(robot, target_pose_tool, timeout=args.move_timeout)
        ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(法兰)")
        if not ok:
            raise RuntimeError(f"{label}运动失败")
        return True

    def _auto_set_magnet(enabled):
        nonlocal magnet_state
        check_abort(abort_event, "磁吸控制")
        logger.info("自动%s磁吸装置...", "吸合" if enabled else "断开")
        if args.no_robot:
            logger.info("[DRY RUN] 不执行磁吸%s", "吸合" if enabled else "断开")
            magnet_state = enabled
            return True
        if not magnet_control(enabled):
            raise RuntimeError("磁吸装置%s失败" % ("吸合" if enabled else "断开"))
        magnet_state = enabled
        return True

    def _auto_joint_move(joints, label):
        check_abort(abort_event, label)
        logger.info("%s: %s", label, ", ".join(f"{v:.3f}" for v in joints))
        if args.no_robot:
            logger.info("[DRY RUN] 不执行%s", label)
            return True
        if not robot_connected:
            raise RuntimeError(f"{label}失败：机械臂未连接")
        return execute_joint_move_and_wait(
            robot,
            joints,
            label,
            abort_event,
            timeout_s=auto_cfg.move_timeout_s,
            poll_interval_s=0.1,
            tolerance_deg=args.return_joint_tolerance_deg,
            safety_wait_s=args.return_joint_safety_wait_s,
        )

    def _auto_force_insert():
        check_abort(abort_event, "力控插入")
        if args.no_robot:
            logger.info("[DRY RUN] 不执行 KEBA 力控插入")
            return True
        if not execute_keba_force_mode(
            robot,
            1,
            timeout_s=args.force_insert_done_timeout_s,
            poll_interval_s=0.1,
        ):
            raise RuntimeError("4.1 力控插入下发失败")
        return True

    def _auto_force_insert_safety_wait():
        check_abort(abort_event, "力控插入完成后安全等待")
        if args.no_robot:
            logger.info("[DRY RUN] 不执行 KEBA 力控插入完成后安全等待")
            return True
        return wait_force_safety_delay(
            abort_event,
            wait_s=args.force_insert_wait_s,
            label="力控插入",
            poll_interval_s=0.1,
        )

    def _auto_force_retract():
        check_abort(abort_event, "力控拔出")
        if args.no_robot:
            logger.info("[DRY RUN] 不执行 KEBA 力控拔出")
            return True
        if not execute_keba_force_mode(
            robot,
            3,
            displace_target=args.force_retract_target,
            timeout_s=args.force_retract_done_timeout_s,
            poll_interval_s=0.1,
        ):
            raise RuntimeError("4.3 力控拔出下发失败")
        return True  # 移除内置等待，等待由单独步骤完成

    def _auto_force_retract_safety_wait():
        check_abort(abort_event, "力控拔出完成后安全等待")
        if args.no_robot:
            logger.info("[DRY RUN] 不执行力控拔出完成后安全等待")
            return True
        return wait_force_safety_delay(
            abort_event,
            wait_s=args.force_retract_wait_s,
            label="力控拔出",
            poll_interval_s=0.1,
        )

    def _auto_release_and_retract():
        check_abort(abort_event, "关闭磁吸并归枪退出")
        if not _auto_set_magnet(False):
            return False
        return _auto_tool_z_move(
            -auto_cfg.gun_pickup_retract_mm,
            "5.4 归枪退出(保持按1距离)",
            wait_motion_done=True,
        )

    def _stage(index, total, name, action):
        return run_auto_stage(
            index,
            total,
            name,
            action,
            abort_event,
            stage_state,
            stage_lock,
            manual_step=manual_step_enabled,
            step_event=step_event,
            step_key=args.step_key,
        )

    def _run_auto_flow():
        total = 15  # 增加力控拔出后等待步骤
        logger.info("========== 自动流程开始，共 %d 个阶段 ==========", total)
        _stage(1, total, "运动到取枪 TCP 位置",
               lambda: _auto_move_pose(auto_cfg.gun_pickup_pose, "1.1 运动到取枪 TCP 位置",
                                       timeout=auto_cfg.move_timeout_s))
        _stage(2, total, "取枪视觉对准",
               lambda: _auto_align("取枪"))
        _stage(3, total, "开启磁吸",
               lambda: _auto_set_magnet(True))
        _stage(4, total, "取枪插入",
               lambda: _auto_tool_z_move(auto_cfg.gun_pickup_insert_mm, "1.4 取枪插入"))
        _stage(5, total, "取枪退出",
               lambda: _auto_tool_z_move(-auto_cfg.gun_pickup_retract_mm, "1.5 取枪退出"))
        _stage(6, total, "双目粗定位/预设粗定位",
               lambda: _auto_move_pose(auto_cfg.stereo_coarse_pose, "2 双目粗定位/预设粗定位",
                                       timeout=auto_cfg.move_timeout_s))
        _stage(7, total, "插枪视觉对准",
               lambda: _auto_align("插枪"))
        _stage(8, total, "插枪普通插入",
               lambda: _auto_tool_z_move(auto_cfg.charge_insert_mm, "3.2 插枪普通插入"))
        _stage(9, total, "力控插入",
               _auto_force_insert)
        _stage(10, total, f"力控插入完成后保持 {args.force_insert_wait_s:.2f}s",
               _auto_force_insert_safety_wait)
        _stage(11, total, "力控拔出",
               _auto_force_retract)
        _stage(12, total, f"力控拔出完成后保持 {args.force_retract_wait_s:.2f}s",
               _auto_force_retract_safety_wait)
        _stage(13, total, "归枪预备关节点",
               lambda: _auto_joint_move(auto_cfg.return_pre_joint, "5.1 归枪预备关节点"))
        _stage(14, total, "归枪最终关节点",
               lambda: _auto_joint_move(auto_cfg.return_final_joint, "5.2 归枪最终关节点"))
        _stage(15, total, "关闭磁吸并归枪退出(保持按1距离)",
               _auto_release_and_retract)
        logger.info("========== 自动流程完成，共 %d 个阶段 ==========", total)

    try:
        _run_auto_flow()
    except AutoAbortError as exc:
        logger.warning("[AUTO][ABORT] %s，已停止后续阶段", exc)
    finally:
        stop_event.set()
        abort_listener_stop.set()
        det_thread.join(timeout=2.0)
        abort_thread.join(timeout=1.0)
        if preview_thread is not None:
            preview_thread.join(timeout=1.0)
        cv2.destroyAllWindows()
        if camera is not None:
            camera.close()
        if robot is not None:
            robot.disconnect()


if __name__ == '__main__':
    main()
