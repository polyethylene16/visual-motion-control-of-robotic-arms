#!/usr/bin/env python3
"""
自动手眼标定数据采集 | Automatic Hand-Eye Calibration Data Collection

自动遍历预设轨迹点，每到一个位姿自动拍照检测棋盘格并保存。
替代手动示教器操作 + 按键保存的流程。

用法：
    python scripts/auto_handeye_collect.py               # 实际运行
    python scripts/auto_handeye_collect.py --dry-run      # 只打印轨迹，不运动

⚠️ 单位约定：
    - move_linear() 输入：mm, deg
    - get_tcp_pose() 输出：m, deg
    - 轨迹点定义：m, deg（脚本内部转 mm 发送）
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
from robovision.config.loader import get_config
from robovision.detection.chessboard import ChessboardDetector
from robovision.robot import build_robot
from robovision.io.pose_file import PoseFileWriter

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# ---------------------------------------------------------------------------
# 轨迹定义（单位：米, 度）
# ---------------------------------------------------------------------------

# 基准姿态（纯平移段的典型姿态）
BASE_ORIENTATION = (-177.5, -1.6, 89.5)  # rx, ry, rz

# 旋转变化姿态（增加旋转多样性）
ROTATED_ORIENTATIONS = [
    (179.7, -3.4, 90.2),
    (174.3, -5.5, 106.8),
    (175.7, -11.7, 120.8),
    (172.5, -7.9, 140.8),
    (168.8, -5.7, 179.3),
    (168.9, -5.7, -142.8),
    (-175.5, 2.1, -112.9),
    (-170.6, 7.7, -117.1),
]

# 位置网格（米）
POSITIONS = [
    # 第一层 Z≈0.35m（中间高度，棋盘格最容易拍到）
    (-0.35, 0.70, 0.35),
    (-0.35, 0.80, 0.35),
    (-0.28, 0.70, 0.35),
    (-0.28, 0.80, 0.35),
    (-0.42, 0.70, 0.35),
    # 第二层 Z≈0.40m
    (-0.35, 0.75, 0.40),
    (-0.28, 0.75, 0.40),
    (-0.42, 0.75, 0.40),
    # 低位 Z≈0.20m（更近，视角不同）
    (-0.35, 0.75, 0.20),
    (-0.28, 0.70, 0.20),
]

# 旋转段使用的位置子集（索引）
ROTATION_POSITION_INDICES = [0, 2, 5, 8]


def build_waypoints():
    """生成轨迹点列表，每个元素 (x_m, y_m, z_m, rx_deg, ry_deg, rz_deg)。"""
    waypoints = []
    # 纯平移段：所有位置 × 基准姿态
    for pos in POSITIONS:
        wp = (*pos, *BASE_ORIENTATION)
        waypoints.append(wp)
    # 旋转段：部分位置 × 所有旋转姿态
    for idx in ROTATION_POSITION_INDICES:
        pos = POSITIONS[idx]
        for ori in ROTATED_ORIENTATIONS:
            wp = (*pos, *ori)
            waypoints.append(wp)
    return waypoints


def pose_to_cartesian(wp):
    """轨迹点 (m, deg) → CartesianPose (mm, deg)。"""
    from third_party.robot_driver.robot_driver_interface import CartesianPose
    x_m, y_m, z_m, rx, ry, rz = wp
    return CartesianPose(
        x=x_m * 1000.0,
        y=y_m * 1000.0,
        z=z_m * 1000.0,
        rx=rx, ry=ry, rz=rz,
    )


# ---------------------------------------------------------------------------
# 主逻辑
# ---------------------------------------------------------------------------

_stop_requested = False


def _signal_handler(signum, frame):
    global _stop_requested
    _stop_requested = True
    logger.warning("收到中断信号，将在当前动作完成后安全停止...")


def parse_args():
    parser = argparse.ArgumentParser(description='自动手眼标定数据采集')
    parser.add_argument('--camera', type=str, default=None,
                        help='相机名称（默认使用 cameras.yaml 中的 default_camera）')
    parser.add_argument('--robot-driver', type=str, default=None,
                        choices=['jaka', 'modbus', 'crp'],
                        help='机械臂驱动类型（覆盖 config/robot.yaml）')
    parser.add_argument('--board-output', type=str, default='data/handeye/board_to_cam.txt',
                        help='棋盘格位姿输出文件')
    parser.add_argument('--robot-output', type=str, default='data/handeye/robot_tcp.txt',
                        help='机械臂位姿输出文件')
    parser.add_argument('--dry-run', action='store_true',
                        help='只打印轨迹点，不实际运动')
    parser.add_argument('--settle-time', type=float, default=0.5,
                        help='运动后稳定等待时间（秒）')
    parser.add_argument('--move-timeout', type=float, default=30.0,
                        help='单次运动超时（秒）')
    parser.add_argument('--reproj-threshold', type=float, default=2.0,
                        help='重投影误差阈值（像素），超过则跳过')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()


def dry_run(waypoints):
    """只打印轨迹点，不执行。"""
    logger.info("=== DRY RUN: %d 个轨迹点 ===", len(waypoints))
    for i, wp in enumerate(waypoints):
        x, y, z, rx, ry, rz = wp
        logger.info("[%02d] pos=(%.3f, %.3f, %.3f)m  ori=(%.1f, %.1f, %.1f)°",
                    i + 1, x, y, z, rx, ry, rz)
    logger.info("=== DRY RUN 完成 ===")


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    waypoints = build_waypoints()

    if args.dry_run:
        dry_run(waypoints)
        return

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

    # 连接相机
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    w, h = intrinsics.width, intrinsics.height
    detect_scale = 0.25 if (w * h > 2_000_000) else 1.0
    detector = ChessboardDetector.from_config(intrinsics, chess_cfg, detect_scale=detect_scale)
    logger.info("棋盘格检测缩放: %.2f (图像 %dx%d)", detect_scale, w, h)

    # 记录 home 位姿
    home_pose = robot.get_tcp_pose()
    if home_pose is None:
        logger.error("无法读取当前位姿，退出")
        camera.close()
        robot.disconnect()
        return
    logger.info("Home 位姿: X=%.4f Y=%.4f Z=%.4f", *home_pose[:3])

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
            logger.info("[%02d/%02d] 移动到 pos=(%.3f,%.3f,%.3f)m ori=(%.1f,%.1f,%.1f)°",
                        i + 1, total, x, y, z, rx, ry, rz)

            # 发送运动指令（mm, deg）
            target = pose_to_cartesian(wp)
            ok = robot.move_and_wait(target, timeout=args.move_timeout)
            if not ok:
                logger.warning("[%02d] 运动失败或超时，跳过", i + 1)
                skipped_move += 1
                continue

            # 稳定等待
            time.sleep(args.settle_time)

            # 拍照
            frame = None
            for _ in range(3):  # 丢弃缓冲帧
                ok_frame, frame = camera.read_frame(timeout=1.0)
            if frame is None:
                logger.warning("[%02d] 拍照失败，跳过", i + 1)
                skipped_detect += 1
                continue

            # 检测棋盘格
            result = detector.detect(frame)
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

            # 读取 TCP 位姿
            tcp = robot.get_tcp_pose()
            if tcp is None:
                logger.warning("[%02d] 机械臂位姿读取失败，跳过", i + 1)
                skipped_move += 1
                continue

            # 保存
            board_writer.write(result['pose_m'])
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
            home_target = pose_to_cartesian((*home_pose[:3], *home_pose[3:]))
            robot.move_and_wait(home_target, timeout=args.move_timeout)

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
