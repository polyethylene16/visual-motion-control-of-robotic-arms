#!/usr/bin/env python3
"""
自动手眼标定数据采集 | Automatic Hand-Eye Calibration Data Collection

围绕给定的起始 TCP 位姿自动生成一组采样位姿，每到一个位姿自动拍照检测棋盘格并保存。
替代手动示教器操作 + 按键保存的流程。

用法：
    python scripts/auto_handeye_collect.py --mode eye-to-hand
    python scripts/auto_handeye_collect.py --mode eye-to-hand --dry-run
    python scripts/auto_handeye_collect.py --mode eye-to-hand --start-pose -350 750 350 -177.5 -1.6 89.5

⚠️ 单位约定：
    - move_linear() 输入：mm, deg
    - get_tcp_pose() 输出：mm, deg
    - 起始位姿/轨迹点定义：mm, deg
"""

import argparse
import logging
import os
import signal
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np

from robovision.cameras import build_camera
from robovision.calibration.hand_eye import HAND_EYE_MODES
from robovision.config.loader import get_config
from robovision.detection.chessboard import ChessboardDetector
from robovision.geometry.transforms import pose_to_matrix, matrix_to_pose
from robovision.robot import build_robot
from robovision.io.pose_file import PoseFileWriter

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# ---------------------------------------------------------------------------
# 采样策略定义（单位：毫米, 度）
# ---------------------------------------------------------------------------

DEFAULT_XY_SPAN_MM = 105.0
DEFAULT_Z_DOWN_MM = 40.0
DEFAULT_Z_UP_MM = 75.0
DEFAULT_ROT_DEG = 8
DEFAULT_ROT_Z_DEG = 8
DEFAULT_ROBOT_SPEED_PCT = 35
MAX_DIRECT_STEP_TRANS_MM = 200.0
MAX_DIRECT_STEP_ROT_DEG = 20.0


def _supports_robot_method(robot, method_name):
    method = getattr(robot, method_name, None)
    if not callable(method):
        return False
    if type(robot).__name__ == "KebaRobot" and method_name == "set_speed":
        return False

    from robovision.robot.base import RobotBase

    cls_method = getattr(type(robot), method_name, None)
    if cls_method is None:
        return True

    base_method = getattr(RobotBase, method_name, None)
    return cls_method is not base_method


def robot_supports_auto_handeye_collect(robot):
    required_methods = ("move_linear", "get_status", "get_tcp_pose")
    return all(_supports_robot_method(robot, name) for name in required_methods)


def apply_robot_speed(robot, speed_pct):
    if not _supports_robot_method(robot, "set_speed"):
        logger.info("当前机械臂驱动不支持速度设置，跳过 --robot-speed")
        return 0

    speed_pct = max(0, min(100, int(speed_pct)))
    ret = robot.set_speed(speed_pct)
    if ret != 0:
        logger.warning("设置机械臂速度失败(ret=%s)，继续使用驱动当前速度", ret)
    else:
        logger.info("机械臂速度设置为 %d%%", speed_pct)
    return ret


def tcp_pose_to_mm(tcp_pose, robot_cfg):
    """把 RobotBase TCP 位姿转换为本脚本内部使用的 mm/deg。"""
    if tcp_pose is None:
        return None
    pose = [float(v) for v in tcp_pose]
    unit = getattr(robot_cfg, 'tcp_position_unit', 'mm')
    if unit == 'm':
        pose[:3] = [v * 1000.0 for v in pose[:3]]
    elif unit != 'mm':
        raise ValueError(f"不支持的 TCP 位置单位: {unit}")
    return pose


def _pose_key(pose):
    return tuple(round(float(v), 4) for v in pose)


def build_waypoints(center_pose,
                    xy_span=DEFAULT_XY_SPAN_MM,
                    z_down=DEFAULT_Z_DOWN_MM,
                    z_up=DEFAULT_Z_UP_MM,
                    rot_delta=DEFAULT_ROT_DEG,
                    rot_z_delta=DEFAULT_ROT_Z_DEG,
                    motion_frame="base"):
    """围绕中心 TCP 生成采样位姿列表。"""
    motion_frame = str(motion_frame).lower()
    if motion_frame not in ("base", "tool"):
        raise ValueError(f"motion_frame must be 'base' or 'tool', got {motion_frame!r}")
    cx, cy, cz, crx, cry, crz = [float(v) for v in center_pose]
    center_T = pose_to_matrix(center_pose)

    offsets = [
        (0.0, 0.0, 0.0),
        (xy_span, 0.0, 0.0),
        (-xy_span, 0.0, 0.0),
        (0.0, xy_span, 0.0),
        (0.0, -xy_span, 0.0),
        (0.0, 0.0, z_up),
        (0.0, 0.0, -z_down),
        (xy_span, xy_span, 0.0),
        (xy_span, -xy_span, 0.0),
        (-xy_span, xy_span, 0.0),
        (-xy_span, -xy_span, 0.0),
        (xy_span, 0.0, z_up * 0.5),
        (-xy_span, 0.0, z_up * 0.5),
        (0.0, xy_span, -z_down * 0.5),
        (0.0, -xy_span, -z_down * 0.5),
    ]

    orientation_variants = [
        (0.0, 0.0, 0.0),
        (rot_delta, 0.0, 0.0),
        (-rot_delta, 0.0, 0.0),
        (0.0, rot_delta, 0.0),
        (0.0, 0.0, -rot_z_delta),
    ]

    rotate_indices = {0, 1, 2, 3, 4, 7, 8, 9, 10}
    waypoints = []
    seen = set()

    for idx, (dx, dy, dz) in enumerate(offsets):
        base_pose = [cx + dx, cy + dy, cz + dz, crx, cry, crz]
        candidates = orientation_variants if idx in rotate_indices else [(0.0, 0.0, 0.0)]
        for drx, dry, drz in candidates:
            if motion_frame == "base":
                if drx == 0.0 and dry == 0.0 and drz == 0.0:
                    pose = base_pose
                else:
                    target_T = center_T.copy()
                    target_T[:3, 3] = [cx + dx, cy + dy, cz + dz]
                    rot_pose = [0.0, 0.0, 0.0, crx + drx, cry + dry, crz + drz]
                    target_T[:3, :3] = pose_to_matrix(rot_pose)[:3, :3]
                    pose = matrix_to_pose(target_T)
            else:
                offset_T = np.eye(4)
                offset_T[:3, 3] = [dx, dy, dz]
                local_rot_T = pose_to_matrix([0.0, 0.0, 0.0, drx, dry, drz])
                target_T = center_T @ offset_T
                target_T[:3, :3] = center_T[:3, :3] @ local_rot_T[:3, :3]
                pose = matrix_to_pose(target_T)
            key = _pose_key(pose)
            if key not in seen:
                seen.add(key)
                waypoints.append([float(v) for v in pose])
    return waypoints


def sort_waypoints_nearest(waypoints):
    """最近邻贪心排序，减少连续 waypoint 间的运动距离。"""
    if len(waypoints) <= 2:
        return waypoints
    remaining = list(range(1, len(waypoints)))  # 第 0 个（中心）固定为起点
    ordered = [0]
    while remaining:
        last = waypoints[ordered[-1]]
        best_idx, best_dist = None, float('inf')
        for idx in remaining:
            wp = waypoints[idx]
            dt = sum((a - b)**2 for a, b in zip(last[:3], wp[:3])) ** 0.5
            dr = sum((a - b)**2 for a, b in zip(last[3:], wp[3:])) ** 0.5
            d = dt + dr * 5.0  # 1° ≈ 5mm 权重
            if d < best_dist:
                best_dist, best_idx = d, idx
        ordered.append(best_idx)
        remaining.remove(best_idx)
    return [waypoints[i] for i in ordered]


# ---------------------------------------------------------------------------
# 主逻辑
# ---------------------------------------------------------------------------

_stop_requested = False


def _signal_handler(signum, frame):
    global _stop_requested
    _stop_requested = True
    logger.warning("收到中断信号，将在当前动作完成后安全停止...")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='自动手眼标定数据采集')
    parser.add_argument('--camera', type=str, default=None,
                        help='相机名称（默认使用 cameras.yaml 中的 default_camera）')
    parser.add_argument('--robot-driver', type=str, default=None,
                        choices=['jaka', 'modbus', 'crp', 'keba'],
                        help='机械臂驱动类型（覆盖 config/robot.yaml）')
    parser.add_argument('--mode', type=str, required=True,
                        choices=HAND_EYE_MODES,
                        help='标定模式：eye-in-hand 保存到 data/handeye_eye_in_hand；eye-to-hand 保存到 data/handeye_eye_to_hand')
    parser.add_argument('--board-output', type=str, default=None,
                        help='棋盘格位姿输出文件；不传时按 --mode 选择默认目录')
    parser.add_argument('--robot-output', type=str, default=None,
                        help='机械臂位姿输出文件；不传时按 --mode 选择默认目录')
    parser.add_argument('--start-pose', type=float, nargs=6, metavar=('X', 'Y', 'Z', 'RX', 'RY', 'RZ'),
                        default=None,
                        help='采样中心位姿，单位 mm/deg；不传则读取当前 TCP 作为中心')
    parser.add_argument('--xy-span', type=float, default=DEFAULT_XY_SPAN_MM,
                        help=f'中心点两侧的 X/Y 采样范围，默认 {DEFAULT_XY_SPAN_MM:.0f} mm')
    parser.add_argument('--z-down', type=float, default=DEFAULT_Z_DOWN_MM,
                        help=f'相对中心向下采样范围，默认 {DEFAULT_Z_DOWN_MM:.0f} mm')
    parser.add_argument('--z-up', type=float, default=DEFAULT_Z_UP_MM,
                        help=f'相对中心向上采样范围，默认 {DEFAULT_Z_UP_MM:.0f} mm')
    parser.add_argument('--rot-delta', type=float, default=DEFAULT_ROT_DEG,
                        help=f'每个位置附加的小角度旋转幅度，默认 {DEFAULT_ROT_DEG:.0f} deg')
    parser.add_argument('--rot-z-delta', type=float, default=DEFAULT_ROT_Z_DEG,
                        help=f'每个位置附加的 Rz 旋转幅度，默认 {DEFAULT_ROT_Z_DEG:.0f} deg')
    parser.add_argument('--motion-frame', choices=['base', 'tool'], default='base',
                        help='采样偏移解释坐标系：base=基坐标，tool=中心 TCP 工具坐标（默认 base）')
    parser.add_argument('--dry-run', action='store_true',
                        help='只打印轨迹点，不实际运动')
    parser.add_argument('--robot-speed', type=int, default=DEFAULT_ROBOT_SPEED_PCT,
                        help=f'机械臂速度百分比 0~100，默认 {DEFAULT_ROBOT_SPEED_PCT}')
    parser.add_argument('--settle-time', type=float, default=0.5,
                        help='运动后稳定等待时间（秒）')
    parser.add_argument('--move-timeout', type=float, default=30.0,
                        help='单次运动超时（秒）')
    parser.add_argument('--reproj-threshold', type=float, default=1.0,
                        help='重投影误差阈值（像素），超过则跳过')
    parser.add_argument('--no-display', action='store_true',
                        help='不显示画面（SSH 无头模式）')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args(argv)


def resolve_default_paths(args):
    """按手眼模式补齐自动采集输出路径，避免两种模式数据混写。"""
    default_dir = 'data/handeye_eye_in_hand' if args.mode == 'eye-in-hand' else 'data/handeye_eye_to_hand'
    if args.board_output is None:
        args.board_output = os.path.join(default_dir, 'board_to_cam.txt')
    if args.robot_output is None:
        args.robot_output = os.path.join(default_dir, 'robot_tcp.txt')
    return args


def dry_run(waypoints):
    """只打印轨迹点，不执行。"""
    logger.info("=== DRY RUN: %d 个轨迹点 ===", len(waypoints))
    for i, wp in enumerate(waypoints):
        x, y, z, rx, ry, rz = wp
        logger.info("[%02d] pos=(%.1f, %.1f, %.1f)mm  ori=(%.1f, %.1f, %.1f)°",
                    i + 1, x, y, z, rx, ry, rz)
    logger.info("=== DRY RUN 完成 ===")


def pose_delta(cur_pose, target_pose):
    cur_T = pose_to_matrix(cur_pose)
    target_T = pose_to_matrix(target_pose)
    delta_T = np.linalg.inv(cur_T) @ target_T
    trans_mm = float(np.linalg.norm(delta_T[:3, 3]))
    from robovision.geometry.transforms import rotation_angle_deg
    rot_deg = rotation_angle_deg(np.eye(3), delta_T[:3, :3])
    return trans_mm, rot_deg


def move_with_display(robot, target_pose, timeout, camera=None,
                      show_display=False, win=None, disp_scale=0.4, font_scale=0.5,
                      info_text="", stop_flag_fn=None):
    """发送运动指令，轮询等待完成，期间持续刷新相机画面避免冻结。"""
    from third_party.robot_driver.robot_driver_interface import CartesianPose
    target = CartesianPose(
        x=target_pose[0], y=target_pose[1], z=target_pose[2],
        rx=target_pose[3], ry=target_pose[4], rz=target_pose[5],
    )
    if type(robot).__name__ == "KebaRobot":
        return robot.move_and_wait(target, timeout=timeout)

    ret = robot.move_linear(target)
    time.sleep(1)
    if ret != 0:
        logger.warning("move_linear 指令下发失败 (ret=%d)", ret)
        return False

    time.sleep(0.1)  # 等运动启动
    start = time.time()
    while time.time() - start < timeout:
        if stop_flag_fn and stop_flag_fn():
            return False
        status = robot.get_status()
        if status == 0:
            return True
        # 运动中：读帧刷新显示
        if show_display and camera is not None:
            ok_f, frame = camera.read_frame()
            if frame is not None:
                small = cv2.resize(frame, (int(frame.shape[1] * disp_scale),
                                           int(frame.shape[0] * disp_scale)))
                cv2.putText(small, info_text, (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 200, 255), 1, cv2.LINE_AA)
                cv2.imshow(win, small)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), 27):
                global _stop_requested
                _stop_requested = True
                return False
        else:
            time.sleep(0.05)
    logger.warning("move_with_display 超时 (%.1fs)", timeout)
    return False


def main():
    global _stop_requested
    args = parse_args()
    resolve_default_paths(args)
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # 注册信号处理
    signal.signal(signal.SIGINT, _signal_handler)

    cfg = get_config()
    robot_cfg = cfg.get_robot(driver=args.robot_driver)
    chess_cfg = cfg.get_chessboard()

    # 连接机械臂
    robot = build_robot(robot_cfg)
    logger.info("正在连接机械臂: %s", robot_cfg.ip)
    if not robot.connect():
        logger.error("机械臂连接失败，退出")
        return
    if not robot_supports_auto_handeye_collect(robot):
        logger.error("当前机械臂驱动未实现 auto_handeye_collect 所需接口：move_linear()/get_status()/get_tcp_pose()")
        robot.disconnect()
        return

    apply_robot_speed(robot, args.robot_speed)

    # 连接相机
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    w, h = intrinsics.width, intrinsics.height
    detect_scale = 0.25 if (w * h > 2_000_000) else 1.0
    detector = ChessboardDetector.from_config(intrinsics, chess_cfg, detect_scale=detect_scale)
    logger.info("棋盘格检测缩放: %.2f (图像 %dx%d)", detect_scale, w, h)

    # 可视化窗口
    show_display = not args.no_display
    disp_scale = 0.4
    if show_display:
        win = "auto_handeye_collect"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)
        # 预算缩放后的内参，用于在小图上画坐标轴
        K_small = intrinsics.camera_matrix.copy()
        K_small[0, :] *= disp_scale  # fx, cx
        K_small[1, :] *= disp_scale  # fy, cy
        # 自适应字体大小：基于目标显示宽度
        target_width = w * disp_scale
        font_scale = 0.3 * (640 / target_width)  # 基准：640px 宽时字体 0.3
        font_scale = max(0.18, min(font_scale, 0.4))  # 限制范围

    # 记录 home 位姿
    home_pose_raw = robot.get_tcp_pose()
    home_pose = tcp_pose_to_mm(home_pose_raw, robot_cfg)
    if home_pose is None:
        logger.error("无法读取当前位姿，退出")
        camera.close()
        robot.disconnect()
        return
    logger.info("当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *home_pose)

    center_pose = [float(v) for v in (args.start_pose if args.start_pose is not None else home_pose)]
    logger.info("采样中心: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *center_pose)

    waypoints = build_waypoints(
        center_pose=center_pose,
        xy_span=args.xy_span,
        z_down=args.z_down,
        z_up=args.z_up,
        rot_delta=args.rot_delta,
        rot_z_delta=args.rot_z_delta,
        motion_frame=args.motion_frame,
    )
    waypoints = sort_waypoints_nearest(waypoints)
    logger.info("已对 %d 个 waypoints 做最近邻排序", len(waypoints))

    if args.dry_run:
        dry_run(waypoints)
        camera.close()
        robot.disconnect()
        return

    # 准备输出文件
    os.makedirs(os.path.dirname(args.board_output), exist_ok=True)
    os.makedirs(os.path.dirname(args.robot_output), exist_ok=True)
    board_writer = PoseFileWriter(args.board_output, append=False)
    robot_writer = PoseFileWriter(args.robot_output, append=False)
    board_writer.open()
    robot_writer.open()

    saved_count = 0
    skipped_detect = 0
    skipped_reproj = 0
    skipped_move = 0
    total = len(waypoints)

    logger.info("开始自动采集，共 %d 个轨迹点...", total)

    try:
        for i, wp in enumerate(waypoints):
            if _stop_requested:
                logger.warning("用户中断，已完成 %d/%d", i, total)
                break

            x, y, z, rx, ry, rz = wp
            logger.info("[%02d/%02d] 移动到 pos=(%.1f,%.1f,%.1f)mm ori=(%.1f,%.1f,%.1f)°",
                        i + 1, total, x, y, z, rx, ry, rz)

            current_pose_raw = robot.get_tcp_pose()
            current_pose = tcp_pose_to_mm(current_pose_raw, robot_cfg)
            if current_pose is None:
                logger.warning("[%02d] 无法读取当前 TCP，跳过", i + 1)
                skipped_move += 1
                continue
            step_trans, step_rot = pose_delta(current_pose, wp)
            if step_trans > MAX_DIRECT_STEP_TRANS_MM or step_rot > MAX_DIRECT_STEP_ROT_DEG:
                logger.warning("[%02d] 单次运动过大: %.1f mm / %.1f deg，跳过",
                               i + 1, step_trans, step_rot)
                skipped_move += 1
                continue

            ok = move_with_display(
                robot, wp, timeout=args.move_timeout,
                camera=camera, show_display=show_display,
                win=win if show_display else None, disp_scale=disp_scale, font_scale=font_scale,
                info_text=f"[{i+1}/{total}] moving...",
                stop_flag_fn=lambda: _stop_requested,
            )
            if not ok:
                logger.warning("[%02d] 运动失败或超时，跳过", i + 1)
                skipped_move += 1
                continue

            # 稳定等待 + 持续取流显示（丢弃运动中的缓冲帧）
            t_end = time.monotonic() + args.settle_time
            frame = None
            while time.monotonic() < t_end:
                ok_frame, frame = camera.read_frame()
                if show_display and frame is not None:
                    small = cv2.resize(frame, (int(frame.shape[1]*disp_scale), int(frame.shape[0]*disp_scale)))
                    cv2.putText(small, f"[{i+1}/{total}] settling...",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 200, 255), 1, cv2.LINE_AA)
                    cv2.imshow(win, small)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        _stop_requested = True
                        break
            if _stop_requested:
                logger.warning("用户按 q 退出")
                break

            # 最终拍照（settle 后的新帧）
            ok_frame, frame = camera.read_frame()
            if frame is None:
                logger.warning("[%02d] 拍照失败，跳过", i + 1)
                skipped_detect += 1
                continue

            # 检测棋盘格
            result = detector.detect(frame)

            # --- 可视化（先缩放再绘制，避免在 6MP 图上操作卡顿） ---
            if show_display and frame is not None:
                small = cv2.resize(frame, (int(frame.shape[1]*disp_scale), int(frame.shape[0]*disp_scale)))
                if result is not None:
                    # 角点（用小圆点绘制）
                    corners_s = result['corners'] * disp_scale
                    for pt in corners_s.reshape(-1, 2):
                        cv2.circle(small, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)
                    # 文字叠加（带抗锯齿，自适应字体）
                    t = result['tvec'].flatten()
                    e = result['euler_zyx']
                    err = result['reproj_err']
                    err_color = (0, 255, 0) if err < 1.0 else (0, 200, 255) if err < args.reproj_threshold else (0, 0, 255)
                    cv2.putText(small, f"t(mm): X={t[0]:.1f} Y={t[1]:.1f} Z={t[2]:.1f}",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.putText(small, f"Euler(ZYX): {e[0]:.2f} {e[1]:.2f} {e[2]:.2f}",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.putText(small, f"reproj={err:.2f}px {'OK' if err < args.reproj_threshold else 'TOO HIGH'}",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, font_scale, err_color, 1, cv2.LINE_AA)
                else:
                    cv2.putText(small, "NO CHESSBOARD", (10, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.2, (0, 0, 255), 2, cv2.LINE_AA)
                tcp_str = f"TCP: {wp[0]:.1f},{wp[1]:.1f},{wp[2]:.1f}"
                cv2.putText(small, f"[{i+1}/{total}] saved:{saved_count} skip:{skipped_detect+skipped_reproj+skipped_move} | {tcp_str}",
                            (10, small.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow(win, small)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    _stop_requested = True
                    logger.warning("用户按 q 退出")
                    break

            if result is None:
                logger.warning("[%02d] 棋盘格未检测到，跳过", i + 1)
                skipped_detect += 1
                continue

            # 检查重投影误差
            if result['reproj_err'] > args.reproj_threshold:
                logger.warning("[%02d] 重投影误差 %.2fpx > %.1fpx，跳过",
                               i + 1, result['reproj_err'], args.reproj_threshold)
                skipped_reproj += 1
                continue

            # 读取并保存拍照后的实际 TCP 位姿，保证它与当前估计到的棋盘格结果一一对应。
            tcp_raw = robot.get_tcp_pose()
            tcp = tcp_pose_to_mm(tcp_raw, robot_cfg)
            if tcp is None:
                logger.warning("[%02d] 机械臂位姿读取失败，跳过", i + 1)
                skipped_move += 1
                continue

            # 保存
            board_writer.write(result['pose_mm'])
            robot_writer.write(tcp)
            saved_count += 1

            t = result['tvec'].flatten()
            logger.info("[%02d] ✓ 保存 #%d  board_t=(%.4f,%.4f,%.4f)  reproj=%.2fpx  tcp=(%.4f,%.4f,%.4f)",
                        i + 1, saved_count,
                        t[0], t[1], t[2], result['reproj_err'],
                        tcp[0], tcp[1], tcp[2])

    finally:
        board_writer.close()
        robot_writer.close()

        # 回 home
        if not _stop_requested and home_pose is not None:
            logger.info("返回 Home 位姿...")
            if show_display:
                move_with_display(robot, home_pose, timeout=args.move_timeout,
                                 show_display=True, win=win, disp_scale=disp_scale, font_scale=font_scale)
            else:
                move_with_display(robot, home_pose, timeout=args.move_timeout)

        if show_display:
            cv2.destroyAllWindows()
        camera.close()
        robot.disconnect()

        logger.info("=" * 50)
        logger.info("采集完成统计:")
        logger.info("  总轨迹点:     %d", total)
        logger.info("  成功保存:     %d", saved_count)
        logger.info("  运动失败:     %d", skipped_move)
        logger.info("  检测失败:     %d", skipped_detect)
        logger.info("  重投影过大:   %d", skipped_reproj)
        logger.info("  输出文件:     %s, %s", args.board_output, args.robot_output)
        logger.info("=" * 50)


if __name__ == '__main__':
    main()
