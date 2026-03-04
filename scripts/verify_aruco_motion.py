#!/usr/bin/env python3
"""
ArUco 检测运动一致性验证 | ArUco Motion Consistency Verification

原理：比较相邻两帧的运动量大小——机械臂运动了多少，ArUco 应当反映出同等变化。
与手眼标定解耦，单独验证 ArUco 检测精度。

误差定义（每对相邻帧）：
    平移：|‖tcp_j[:3] - tcp_i[:3]‖ - ‖arc_j[:3] - arc_i[:3]‖|  （mm）
    旋转：|rotation_angle(R_tcp_i, R_tcp_j) - rotation_angle(R_arc_i, R_arc_j)|  （°）

用法：
    python scripts/verify_aruco_motion.py
    python scripts/verify_aruco_motion.py \
        --aruco-file aruco_pose_id0.txt \
        --tcp-file robot_tcp_id0.txt \
        --mode both
"""

import argparse
import logging
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from robovision.io.pose_file import load_pose_file
from robovision.geometry.transforms import pose_to_matrix, rotation_angle_deg

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='ArUco 检测运动一致性验证')
    parser.add_argument('--aruco-file', type=str, default='aruco_pose_id0.txt',
                        help='ArUco 位姿文件（米，XYZ内旋，默认 aruco_pose_id0.txt）')
    parser.add_argument('--tcp-file', type=str, default='robot_tcp_id0.txt',
                        help='机械臂 TCP 文件，与 aruco-file 行对行（默认 robot_tcp_id0.txt）')
    parser.add_argument('--mode', type=str, default='both',
                        choices=['translation', 'rotation', 'both'],
                        help='验证模式：translation / rotation / both（默认 both）')
    parser.add_argument('--marker-id', type=int, default=0,
                        help='Marker ID，仅用于日志提示（默认 0）')
    return parser.parse_args()


def print_stats(label: str, unit: str, errors: np.ndarray) -> None:
    print(f"【{label} ({unit})】")
    print(f"  均值:   {errors.mean():>8.3f}")
    print(f"  中位数: {np.median(errors):>8.3f}")
    print(f"  最大值: {errors.max():>8.3f}")
    print(f"  标准差: {errors.std():>8.3f}")
    print()


def main():
    args = parse_args()

    # ——— 加载数据 ———
    logger.info("加载 ArUco 位姿: %s", args.aruco_file)
    aruco_poses = load_pose_file(args.aruco_file)   # (N, 6)，米，XYZ内旋

    logger.info("加载 TCP 位姿:   %s", args.tcp_file)
    tcp_poses = load_pose_file(args.tcp_file)        # (N, 6)，米，XYZ内旋

    if len(aruco_poses) != len(tcp_poses):
        logger.error(
            "aruco (%d 行) 与 tcp (%d 行) 行数不一致，请检查数据对齐",
            len(aruco_poses), len(tcp_poses)
        )
        sys.exit(1)

    N = len(aruco_poses)
    if N < 2:
        logger.error("至少需要 2 组数据，当前只有 %d 组", N)
        sys.exit(1)

    logger.info("数据量：%d 组，将生成 %d 对相邻对", N, N - 1)

    # ——— 相邻对误差 ———
    trans_errors = []   # mm
    rot_errors = []     # deg

    for i in range(N - 1):
        j = i + 1

        t_tcp_i = tcp_poses[i, :3]
        t_tcp_j = tcp_poses[j, :3]
        t_arc_i = aruco_poses[i, :3]
        t_arc_j = aruco_poses[j, :3]

        delta_t_tcp = np.linalg.norm(t_tcp_j - t_tcp_i) * 1000.0   # mm
        delta_t_arc = np.linalg.norm(t_arc_j - t_arc_i) * 1000.0   # mm
        trans_errors.append(abs(delta_t_tcp - delta_t_arc))

        R_tcp_i = pose_to_matrix(tcp_poses[i])[:3, :3]
        R_tcp_j = pose_to_matrix(tcp_poses[j])[:3, :3]
        R_arc_i = pose_to_matrix(aruco_poses[i])[:3, :3]
        R_arc_j = pose_to_matrix(aruco_poses[j])[:3, :3]

        delta_r_tcp = rotation_angle_deg(R_tcp_i, R_tcp_j)
        delta_r_arc = rotation_angle_deg(R_arc_i, R_arc_j)
        rot_errors.append(abs(delta_r_tcp - delta_r_arc))

    trans_errors = np.array(trans_errors)
    rot_errors = np.array(rot_errors)
    n_pairs = N - 1

    # ——— 输出统计 ———
    print()
    print("=" * 60)
    print(f"  ArUco 运动一致性验证 — Marker ID {args.marker_id}")
    print(f"  数据量: {N} 组  |  相邻对数: {n_pairs}")
    print("=" * 60)
    print()
    print("说明：误差 = |机械臂运动量 - ArUco 观测运动量|，与手眼标定解耦")
    print()

    if args.mode in ('translation', 'both'):
        print_stats("平移运动误差", "mm", trans_errors)

    if args.mode in ('rotation', 'both'):
        print_stats("旋转运动误差", "°", rot_errors)

    print("=" * 60)


if __name__ == '__main__':
    main()
