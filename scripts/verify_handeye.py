#!/usr/bin/env python3
"""
手眼标定精度验证入口脚本 | Verify Hand-Eye Calibration

替代以下旧脚本：
- verification_hkws_cam_0225.py
- verification_hkws_cam_rotation_0226.py
- verification_hkws_cam_translation_0226.py
- verification_hkws_cam_without_handeye_0226.py
- verification_web_cam_0212.py
- verification_mech_0208.py / verification_mech_0209.py

用法：
    # 完整验证（平移 + 旋转）
    python scripts/verify_handeye.py --camera hikvision_normal --mode full

    # 仅旋转验证
    python scripts/verify_handeye.py --camera hikvision_normal --mode rotation-only

    # 仅平移验证
    python scripts/verify_handeye.py --camera hikvision_normal --mode translation-only

操作键：
    空格: 采集参考帧（first pose）
    s: 采集当前帧并计算误差
    q/ESC: 退出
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
from robovision.detection.aruco import ArucoDetector
from robovision.robot.jaka import JAKARobot
from robovision.calibration.hand_eye import load_hand_eye_result
from robovision.geometry.transforms import (
    pose_to_matrix, matrix_to_pose, compute_new_tool_pose,
)

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)


def parse_args():
    parser = argparse.ArgumentParser(description='手眼标定精度验证')
    parser.add_argument('--camera', type=str, default='hikvision_normal')
    parser.add_argument('--mode', choices=['full', 'rotation-only', 'translation-only'],
                        default='full', help='验证模式')
    parser.add_argument('--hand-eye', type=str, default='Handeyecalib/hand_eye_result.txt',
                        help='手眼标定结果文件（4x4 矩阵）')
    parser.add_argument('--robot-ip', type=str, default=None)
    parser.add_argument('--target-marker', type=int, default=0,
                        help='用于验证的 ArUco Marker ID')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    cfg = get_config()
    marker_cfg = cfg.get_marker()
    detection_cfg = cfg.get_detection()
    robot_cfg = cfg.get_robot()

    # ——— 加载手眼标定结果 ———
    logger.info("加载手眼标定结果: %s", args.hand_eye)
    T_tool_from_cam = load_hand_eye_result(args.hand_eye)
    logger.info("cam2gripper 平移: %.2f %.2f %.2f mm",
                T_tool_from_cam[0, 3], T_tool_from_cam[1, 3], T_tool_from_cam[2, 3])

    # ——— 构建相机和检测器 ———
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    detector = ArucoDetector.from_config(intrinsics, marker_cfg, detection_cfg)

    # ——— 连接机械臂 ———
    ip = args.robot_ip or robot_cfg.ip
    robot = JAKARobot(ip=ip, sdk_path=robot_cfg.sdk_path)
    robot_connected = robot.connect()
    if not robot_connected:
        logger.warning("机械臂连接失败，部分验证功能不可用")

    # ——— 参考帧数据 ———
    ref_robot_pose = None   # 参考位置机械臂 TCP 位姿
    ref_cam_from_target = None  # 参考位置 cam_from_target
    measurements = []

    win = f"精度验证 [{args.camera}] 模式={args.mode}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    logger.info("就绪。空格=设置参考帧 s=采集验证帧 q=退出")

    try:
        while True:
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                key = cv2.waitKey(10) & 0xFF
                if key in (ord('q'), 27):
                    break
                continue

            aruco_result = detector.detect(frame)
            target_id = args.target_marker
            target_data = aruco_result.get(target_id)

            vis = frame.copy()
            h = vis.shape[0]

            if target_data:
                t = target_data['tvec_m2c'].flatten()
                e = target_data['euler_m2c_xyz']
                cv2.putText(vis, f"ID{target_id} M->C: X={t[0]:.4f} Y={t[1]:.4f} Z={t[2]:.4f}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(vis, f"Euler(XYZ): {e[0]:.2f} {e[1]:.2f} {e[2]:.2f}",
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(vis, f"ID{target_id} 未检测到", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            ref_str = "参考帧: 已设置" if ref_robot_pose is not None else "参考帧: 未设置（按空格）"
            cv2.putText(vis, ref_str, (20, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.putText(vis, f"验证次数: {len(measurements)} | 空格=参考帧 s=验证 q=退出",
                        (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

            scale = 0.4
            disp = cv2.resize(vis, (int(vis.shape[1]*scale), int(vis.shape[0]*scale)))
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            elif key == ord(' '):
                # 设置参考帧
                if target_data is None:
                    logger.warning("未检测到 ID%d，无法设置参考帧", target_id)
                    continue
                tcp = robot.get_tcp_pose() if robot_connected else None
                if tcp is None and robot_connected:
                    logger.warning("机械臂位姿无效")
                    continue
                ref_cam_from_target = _build_T_from_aruco(target_data)
                if tcp is not None:
                    # 将 mm 转为 m 用于矩阵计算
                    tcp_m = [tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5]]
                    ref_robot_pose = pose_to_matrix(tcp_m, euler_order='XYZ')
                logger.info("参考帧已设置: t=%.4f %.4f %.4f", *target_data['tvec_m2c'].flatten())

            elif key == ord('s'):
                # 验证当前帧
                if ref_cam_from_target is None:
                    logger.warning("请先按空格设置参考帧")
                    continue
                if target_data is None:
                    logger.warning("未检测到 ID%d", target_id)
                    continue
                tcp = robot.get_tcp_pose() if robot_connected else None

                cam_from_target_new = _build_T_from_aruco(target_data)

                if args.mode == 'full' and ref_robot_pose is not None and tcp is not None:
                    tcp_m = [tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5]]
                    T_tool_new = pose_to_matrix(tcp_m, euler_order='XYZ')
                    T_tool_pred = compute_new_tool_pose(
                        ref_robot_pose, ref_cam_from_target,
                        T_tool_from_cam, cam_from_target_new,
                    )
                    pred_pose = matrix_to_pose(T_tool_pred, euler_order='XYZ')
                    trans_err = np.linalg.norm(
                        np.array(pred_pose[:3]) - np.array(tcp_m[:3])
                    )
                    measurements.append(trans_err)
                    logger.info("[%d] 预测 TCP: %.4f %.4f %.4f | 实际: %.4f %.4f %.4f | 误差=%.4f m",
                                len(measurements),
                                pred_pose[0], pred_pose[1], pred_pose[2],
                                tcp_m[0], tcp_m[1], tcp_m[2], trans_err)

                elif args.mode == 'rotation-only':
                    # 旋转独立验证：标定板在基座下的旋转应固定
                    t = target_data['euler_m2c_xyz']
                    logger.info("[%d] Euler(XYZ): %.4f %.4f %.4f", len(measurements)+1, *t)
                    measurements.append(list(t))

                elif args.mode == 'translation-only':
                    t = target_data['tvec_m2c'].flatten()
                    logger.info("[%d] t(m): %.4f %.4f %.4f", len(measurements)+1, *t)
                    measurements.append(list(t))

    finally:
        cv2.destroyAllWindows()
        camera.close()
        robot.disconnect()

        if measurements:
            print("\n========== 验证总结 ==========")
            print(f"验证次数: {len(measurements)}")
            if args.mode == 'full':
                errs = np.array(measurements)
                print(f"平均平移误差: {np.mean(errs)*1000:.2f} mm")
                print(f"最大平移误差: {np.max(errs)*1000:.2f} mm")
                print(f"标准差: {np.std(errs)*1000:.2f} mm")
            else:
                arr = np.array(measurements)
                print(f"均值: {np.mean(arr, axis=0)}")
                print(f"标准差: {np.std(arr, axis=0)}")


def _build_T_from_aruco(data: dict) -> np.ndarray:
    """从 ArUco 检测结果构建 4x4 cam_from_target 矩阵。"""
    T = np.eye(4)
    T[:3, :3] = data['R_m2c']
    T[:3, 3] = data['tvec_m2c'].flatten()
    return T


if __name__ == '__main__':
    main()
