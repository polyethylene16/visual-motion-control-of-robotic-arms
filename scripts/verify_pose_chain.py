#!/usr/bin/env python3
"""
离线全链路精度验证 | Offline Full-Chain Pose Verification

原理：已知配对 (aruco_i, tcp_i) 及手眼标定结果，利用坐标链预测 tcp_j，
与真值 tcp_j 对比，反映手眼标定 + ArUco 检测的**联合误差**。

公式：
    T_base_target = T_base_tool_i @ T_tool_cam @ T_cam_target_i
    T_base_tool_j_pred = T_base_target @ inv(T_cam_target_j) @ inv(T_tool_cam)

配对方式：全组合 N*(N-1)/2（i < j），充分利用所有数据点。

用法：
    python scripts/verify_pose_chain.py
    python scripts/verify_pose_chain.py \
        --aruco-file aruco_pose_id0.txt \
        --tcp-file robot_tcp_id0.txt \
        --hand-eye Handeyecalib/hand_eye_result.txt
"""

import argparse
import logging
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from robovision.calibration.hand_eye import load_hand_eye_result
from robovision.io.pose_file import load_pose_file
from robovision.geometry.transforms import (
    pose_to_matrix,
    matrix_to_pose,
    compute_new_tool_pose,
    rotation_angle_deg,
)

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='离线全链路精度验证')
    parser.add_argument('--aruco-file', type=str, default='aruco_pose_id0.txt',
                        help='ArUco 位姿文件（米，XYZ内旋，默认 aruco_pose_id0.txt）')
    parser.add_argument('--tcp-file', type=str, default='robot_tcp_id0.txt',
                        help='机械臂 TCP 文件，与 aruco-file 行对行（默认 robot_tcp_id0.txt）')
    parser.add_argument('--hand-eye', type=str,
                        default='Handeyecalib/hand_eye_result.txt',
                        help='手眼标定结果文件（4x4 矩阵，cam2gripper）')
    parser.add_argument('--marker-id', type=int, default=0,
                        help='Marker ID，仅用于日志提示（默认 0）')
    return parser.parse_args()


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

    logger.info("加载手眼标定: %s", args.hand_eye)
    T_tool_cam = load_hand_eye_result(args.hand_eye)  # cam2gripper (tool_from_cam)
    # hand_eye_result.txt 存储 cam2gripper，即 T_tool_cam
    # 注意：t_cam2gripper 单位为毫米，需换算为米以匹配 TCP 单位
    T_tool_cam_m = T_tool_cam.copy()
    T_tool_cam_m[:3, 3] /= 1000.0  # mm -> m

    logger.info("数据量：%d 组，将生成 %d 对全组合", N, N * (N - 1) // 2)

    # ——— 全组合验证 ———
    trans_errors = []   # mm
    rot_errors = []     # deg

    for i in range(N):
        T_tcp_i = pose_to_matrix(tcp_poses[i])
        T_arc_i = pose_to_matrix(aruco_poses[i])

        for j in range(i + 1, N):
            T_arc_j = pose_to_matrix(aruco_poses[j])
            T_tcp_j_actual = pose_to_matrix(tcp_poses[j])

            T_tcp_j_pred = compute_new_tool_pose(
                base_from_tool_old=T_tcp_i,
                cam_from_target_old=T_arc_i,
                tool_from_cam=T_tool_cam_m,
                cam_from_target_new=T_arc_j,
            )

            t_err = np.linalg.norm(T_tcp_j_pred[:3, 3] - T_tcp_j_actual[:3, 3]) * 1000.0
            r_err = rotation_angle_deg(T_tcp_j_pred[:3, :3], T_tcp_j_actual[:3, :3])
            trans_errors.append(t_err)
            rot_errors.append(r_err)

    trans_errors = np.array(trans_errors)
    rot_errors = np.array(rot_errors)
    n_pairs = len(trans_errors)

    # ——— 输出统计 ———
    lines = [
        "=" * 60,
        f"  全链路精度验证 — Marker ID {args.marker_id}",
        f"  数据量: {N} 组  |  配对数: {n_pairs}",
        "=" * 60,
        "",
        "【平移误差 (mm)】",
        f"  均值:   {trans_errors.mean():>8.3f}",
        f"  中位数: {np.median(trans_errors):>8.3f}",
        f"  最大值: {trans_errors.max():>8.3f}",
        f"  标准差: {trans_errors.std():>8.3f}",
        "",
        "【旋转误差 (°)】",
        f"  均值:   {rot_errors.mean():>8.4f}",
        f"  中位数: {np.median(rot_errors):>8.4f}",
        f"  最大值: {rot_errors.max():>8.4f}",
        f"  标准差: {rot_errors.std():>8.4f}",
        "",
        "说明：误差反映手眼标定 + ArUco 检测的联合精度",
        "=" * 60,
    ]
    print("\n".join(lines))


if __name__ == '__main__':
    main()
