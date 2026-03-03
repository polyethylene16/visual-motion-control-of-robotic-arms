#!/usr/bin/env python3
"""
手眼标定计算入口脚本 | Run Hand-Eye Calibration

替代 Handeyecalib/hand_eye_calib.py 的 main() 函数。
从文件加载数据，执行 TSAI 手眼标定，保存结果。

用法：
    python scripts/run_handeye_calib.py
    python scripts/run_handeye_calib.py \\
        --board Handeyecalib/board_to_cam.txt \\
        --robot Handeyecalib/robot_tcp.txt \\
        --output Handeyecalib/hand_eye_result.txt
"""

import argparse
import logging
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from robovision.calibration.hand_eye import run_calibration, print_results, save_hand_eye_result
from robovision.io.pose_file import load_pose_file

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='手眼标定计算')
    parser.add_argument('--board', type=str, default='Handeyecalib/board_to_cam.txt',
                        help='棋盘格位姿文件（board2cam，单位：米）')
    parser.add_argument('--robot', type=str, default='Handeyecalib/robot_tcp.txt',
                        help='机械臂位姿文件（end2base，单位：毫米）')
    parser.add_argument('--output', type=str, default='Handeyecalib/hand_eye_result.txt',
                        help='输出结果文件（4x4 矩阵）')
    parser.add_argument('--no-save', action='store_true', help='仅计算，不保存结果')
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("加载棋盘格位姿文件: %s", args.board)
    cam_data_arr = load_pose_file(args.board)
    logger.info("加载机械臂位姿文件: %s", args.robot)
    robot_data_arr = load_pose_file(args.robot)

    if len(cam_data_arr) != len(robot_data_arr):
        logger.error("位姿数量不匹配: board=%d, robot=%d",
                     len(cam_data_arr), len(robot_data_arr))
        sys.exit(1)

    logger.info("共 %d 组标定数据，开始计算...", len(cam_data_arr))

    result = run_calibration(
        cam_data=cam_data_arr.tolist(),
        robot_data=robot_data_arr.tolist(),
    )

    # 打印结果
    print_results(result)

    # 保存结果
    if not args.no_save:
        save_hand_eye_result(args.output, result)
        logger.info("结果已保存到: %s", args.output)

    return result


if __name__ == '__main__':
    main()
