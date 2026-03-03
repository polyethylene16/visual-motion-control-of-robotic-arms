#!/usr/bin/env python3
"""
内参标定验证入口脚本 | Verify Intrinsic Calibration

替代 intrinsic_calib/verifyintrin.py。
用法：
    python scripts/verify_intrinsic.py --intrinsic intrinsic_calib/intrinsic.txt
"""

import argparse
import logging
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np

from robovision.cameras import build_camera
from robovision.config.loader import get_config
from robovision.calibration.intrinsic import load_intrinsic_txt
from robovision.detection.chessboard import ChessboardDetector

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='内参标定验证')
    parser.add_argument('--camera', type=str, default='hikvision_normal')
    parser.add_argument('--intrinsic', type=str, default='intrinsic_calib/intrinsic.txt',
                        help='内参文件路径')
    parser.add_argument('--intrinsic-index', type=int, default=0,
                        help='使用第几组内参（文件中可能有多组）')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    chess_cfg = cfg.get_chessboard()

    # 加载内参
    results = load_intrinsic_txt(args.intrinsic)
    if not results:
        logger.error("内参文件加载失败")
        sys.exit(1)
    idx = min(args.intrinsic_index, len(results) - 1)
    intr = results[idx]
    logger.info("使用第 %d 组内参: fx=%.2f fy=%.2f",
                idx, intr.camera_matrix[0, 0], intr.camera_matrix[1, 1])

    # 构建相机（使用 YAML 内参）
    camera = build_camera(args.camera, cfg)
    camera.open()
    cam_intrinsics = camera.get_intrinsics()

    # 使用文件内参覆盖（验证用）
    cam_intrinsics.camera_matrix = intr.camera_matrix
    cam_intrinsics.dist_coeffs = intr.dist_coeffs

    detector = ChessboardDetector.from_config(cam_intrinsics, chess_cfg)
    errors = []

    win = "内参验证"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    logger.info("就绪。s=采集误差样本 q=退出")

    try:
        while True:
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                    break
                continue

            result = detector.detect(frame)
            vis = detector.draw_result(frame, result)

            if result:
                cv2.putText(vis, f"reproj={result['reproj_err']:.2f}px",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            h = vis.shape[0]
            mean_err = float(np.mean(errors)) if errors else 0.0
            cv2.putText(vis, f"样本={len(errors)} 均值reproj={mean_err:.2f}px | s=采集 q=退出",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

            scale = 0.4
            disp = cv2.resize(vis, (int(vis.shape[1]*scale), int(vis.shape[0]*scale)))
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            elif key == ord('s') and result:
                errors.append(result['reproj_err'])
                logger.info("[%d] reproj=%.2f px", len(errors), result['reproj_err'])
    finally:
        cv2.destroyAllWindows()
        camera.close()

        if errors:
            print(f"\n========== 内参验证结果 ==========")
            print(f"样本数: {len(errors)}")
            print(f"均值重投影误差: {np.mean(errors):.4f} px")
            print(f"标准差: {np.std(errors):.4f} px")
            print(f"最大值: {np.max(errors):.4f} px")


if __name__ == '__main__':
    main()
