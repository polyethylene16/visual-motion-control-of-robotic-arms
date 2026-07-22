#!/usr/bin/env python3
"""
双目相机车辆口盖位姿估计 | Stereo Camera Cover Pose Estimation

使用 Orbbec 双目相机 + YOLOv5 检测车辆口盖，结合手眼标定外参，估计口盖在机械臂基座坐标系下的位姿。

原理：
    1. YOLOv5 检测口盖边界框
    2. 取边界框中心点的深度值
    3. 像素坐标 + 深度 → 相机坐标系 3D 点
    4. 相机坐标系 → 基座坐标系（使用手眼标定外参）
    5. 应用补偿偏移

用法：
    python scripts/stereo_cover_pose.py --camera orbbec
    python scripts/stereo_cover_pose.py --camera orbbec --l-offset 10 --h-offset 5
"""

import argparse
import logging
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from robovision.cameras import build_camera
from robovision.config.loader import get_config
from robovision.calibration.hand_eye import load_hand_eye_result

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# 默认模型路径（项目内）
_DEFAULT_MODEL = os.path.join(_ROOT, 'models/cover_depth_best.onnx')


# ---------------------------------------------------------------------------
# YOLOv5 ONNX 推理
# ---------------------------------------------------------------------------

class YOLOv5:
    """YOLOv5 ONNX 模型推理"""

    def __init__(self, onnx_path: str):
        import onnxruntime as ort
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def inference(self, img: np.ndarray):
        """
        Args:
            img: BGR 图像
        Returns:
            output: 原始模型输出 (1, 25200, 6)
        """
        # BGR → RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Resize to 640x640
        input_img = cv2.resize(img_rgb, (640, 640))
        # Normalize 0-255 → 0-1
        input_img = input_img.astype(np.float32) / 255.0
        # HWC → CHW
        input_img = input_img.transpose(2, 0, 1)
        # Add batch dimension
        input_img = np.expand_dims(input_img, axis=0)

        output = self.session.run(self.output_names, {self.input_name: input_img})[0]
        return output


def filter_box(output, conf_thres=0.5):
    """过滤 YOLOv5 输出"""
    boxes = output[0]
    if boxes.ndim == 3:
        boxes = boxes.squeeze(0)  # 去掉 batch 维度

    scores = boxes[:, 4]
    keep = scores >= conf_thres
    boxes = boxes[keep]

    if boxes.shape[0] == 0:
        return boxes

    # 确保是二维数组
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)

    x_center = boxes[:, 0]
    y_center = boxes[:, 1]
    width = boxes[:, 2]
    height = boxes[:, 3]
    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    scores = boxes[:, 4]  # 重新获取过滤后的 scores
    filtered = np.stack([x1, y1, x2, y2, scores], axis=1)
    return filtered


# ---------------------------------------------------------------------------
# 坐标转换
# ---------------------------------------------------------------------------

def pix_to_base(u: float, v: float, depth_mm: float, K: np.ndarray,
                dist_coeffs: np.ndarray, R_c2b: np.ndarray, t_c2b: np.ndarray,
                l_offset: float = 0, h_offset: float = 0, d_offset: float = 0) -> np.ndarray:
    """
    像素坐标 + 深度 → 基座坐标系 3D 点

    Args:
        u, v: 像素坐标
        depth_mm: 深度值（毫米）
        K: 相机内参矩阵 (3,3)
        dist_coeffs: 畸变系数
        R_c2b: 相机到基座旋转矩阵 (3,3)
        t_c2b: 相机到基座平移向量 (3,1)
        l_offset: 水平补偿（相机坐标系 X）
        h_offset: 高度补偿（基座坐标系 Z）
        d_offset: 深度补偿（相机坐标系 Z）

    Returns:
        pos_base: 基座坐标系下的位置 (3,1)
    """
    # 去畸变，得到归一化坐标
    points = np.array([[[u, v]]], dtype=np.float32)
    undistorted = cv2.undistortPoints(points, K, dist_coeffs)
    x_norm = undistorted[0, 0, 0]
    y_norm = undistorted[0, 0, 1]

    # 相机坐标系 3D 点
    X_cam = x_norm * depth_mm
    Y_cam = y_norm * depth_mm
    Z_cam = depth_mm
    pt_cam = np.array([[X_cam + l_offset], [Y_cam], [Z_cam + d_offset]])

    # 转换到基座坐标系
    pos_base = R_c2b @ pt_cam + t_c2b
    pos_base[2] += h_offset  # 高度补偿

    return pos_base


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='双目相机车辆口盖位姿估计')
    parser.add_argument('--camera', type=str, default='orbbec_335lg',
                        help='cameras.yaml 中的相机名称')
    parser.add_argument('--hand-eye', type=str, default='data/handeye_eye_to_hand/base_from_cam_result.txt',
                        help='手眼标定结果文件（eye-to-hand 外参）')
    parser.add_argument('--model', type=str, default=_DEFAULT_MODEL,
                        help=f'YOLOv5 ONNX 模型路径（默认: models/cover_depth_best.onnx）')
    parser.add_argument('--l-offset', type=float, default=0,
                        help='水平补偿（mm，相机坐标系 X）')
    parser.add_argument('--h-offset', type=float, default=0,
                        help='高度补偿（mm，基座坐标系 Z）')
    parser.add_argument('--d-offset', type=float, default=0,
                        help='深度补偿（mm，相机坐标系 Z）')
    parser.add_argument('--conf-thres', type=float, default=0.5,
                        help='YOLO 检测置信度阈值')
    parser.add_argument('--fixed-euler', type=float, nargs=3,
                        default=[-173.11, 68.93, -87.13],
                        help='固定欧拉角（单点模式使用，Rx Ry Rz）')
    parser.add_argument('--no-display', action='store_true',
                        help='不显示可视化窗口')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    cfg = get_config()

    # 加载手眼标定外参
    T_c2b = load_hand_eye_result(args.hand_eye)
    R_c2b = T_c2b[:3, :3]
    t_c2b = T_c2b[:3, 3:]
    logger.info("手眼标定加载成功")
    logger.info("  R_c2b =\n%s", R_c2b)
    logger.info("  t_c2b = [%s, %s, %s] mm", t_c2b[0,0], t_c2b[1,0], t_c2b[2,0])

    # 加载 YOLOv5 模型
    if not os.path.isfile(args.model):
        logger.error("模型文件不存在: %s", args.model)
        logger.info("提示: 可将模型放到 models/cover_depth_best.onnx")
        return
    logger.info("加载 YOLOv5 模型: %s", args.model)
    model = YOLOv5(args.model)

    # 初始化相机
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()

    K = intrinsics.camera_matrix
    dist_coeffs = intrinsics.dist_coeffs

    logger.info("相机内参: fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
                K[0,0], K[1,1], K[0,2], K[1,2])

    # 获取深度图的方法（Orbbec 相机）
    if hasattr(camera, 'read_rgbd'):
        get_depth = lambda: camera.read_rgbd()
    else:
        logger.error("相机 %s 不支持深度图读取", args.camera)
        camera.close()
        return

    win = "口盖位姿估计"
    if not args.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)

    logger.info("就绪。q=退出")

    try:
        while True:
            # 读取 RGB + Depth
            ok, color, depth = get_depth()
            if not ok or color is None or depth is None:
                if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                    break
                continue

            h, w = color.shape[:2]
            vis = color.copy()

            # YOLOv5 检测
            output = model.inference(color)
            boxes = filter_box(output, args.conf_thres)

            scale_h = h / 640
            scale_w = w / 640

            if boxes.shape[0] > 0:
                box = boxes[0]  # 取第一个检测框
                left, top, right, bottom = box[:4].astype(int)

                # 缩放到原图尺寸
                _left = int(left * scale_w)
                _right = int(right * scale_w)
                _top = int(top * scale_h)
                _bottom = int(bottom * scale_h)

                # 边界检查
                _left = max(0, min(_left, w - 1))
                _right = max(0, min(_right, w - 1))
                _top = max(0, min(_top, h - 1))
                _bottom = max(0, min(_bottom, h - 1))

                cv2.rectangle(vis, (_left, _top), (_right, _bottom), (0, 255, 0), 2)

                # 中心点深度（使用中值滤波减少噪声）
                center_x = (_left + _right) / 2
                center_y = (_top + _bottom) / 2

                patch_size = 5
                x0 = max(0, int(center_x) - patch_size)
                x1 = min(w, int(center_x) + patch_size)
                y0 = max(0, int(center_y) - patch_size)
                y1 = min(h, int(center_y) + patch_size)
                depth_patch = depth[y0:y1, x0:x1]
                depth_val = np.median(depth_patch[depth_patch > 0])

                if depth_val > 0:
                    # 计算位姿（单点 + 固定角度）
                    pos_base = pix_to_base(
                        center_x, center_y, depth_val,
                        K, dist_coeffs, R_c2b, t_c2b,
                        args.l_offset, args.h_offset, args.d_offset
                    )
                    pose = [pos_base[0,0], pos_base[1,0], pos_base[2,0],
                            args.fixed_euler[0], args.fixed_euler[1], args.fixed_euler[2]]

                    # 显示结果（统一样式风格）
                    cv2.putText(vis, f"Pos(mm): X={pose[0]:.1f} Y={pose[1]:.1f} Z={pose[2]:.1f}",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.putText(vis, f"Euler: Rx={pose[3]:.2f} Ry={pose[4]:.2f} Rz={pose[5]:.2f}",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.putText(vis, f"Depth: {depth_val:.1f} mm",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                    # 控制台输出
                    logger.info("Pose: [%.4f, %.4f, %.4f, %.2f, %.2f, %.2f]",
                                pose[0], pose[1], pose[2], pose[3], pose[4], pose[5])

                    # 绘制检测框
                    cv2.rectangle(vis, (_left, _top), (_right, _bottom), (0, 255, 0), 2)
                    # 绘制中心点
                    cv2.circle(vis, (int(center_x), int(center_y)), 3, (0, 0, 255), -1)
                else:
                    cv2.putText(vis, "Invalid depth", (10, 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            else:
                cv2.putText(vis, "No cover detected", (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

            # 底部状态栏
            cv2.putText(vis, "q=Quit", (10, vis.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

            if not args.no_display:
                cv2.imshow(win, vis)

            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

    except KeyboardInterrupt:
        logger.info("用户中断")
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()
        camera.close()
        logger.info("相机已关闭")


if __name__ == '__main__':
    main()
