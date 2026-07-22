"""
ArUco 检测结果可视化 | ArUco Result Overlay

整合自 aruco_pose_from_hkws_cam_multi_aruco.py 的 draw_aruco()。
"""

import cv2
import copy
import numpy as np
from typing import Optional

from robovision.cameras.base import CameraIntrinsics


FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_SMALL = 0.5
FONT_SCALE_MID = 0.58
CORNER_RADIUS = 4
LINE_THICKNESS = 1
DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720


def _put_text(vis, text, org, scale=FONT_SCALE_SMALL, color=(220, 220, 220),
              thickness=LINE_THICKNESS):
    cv2.putText(vis, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _clamp_label_origin(x, y, text_lines, image_width, image_height, scale=FONT_SCALE_SMALL):
    line_h = int(round(18 * (scale / 0.5)))
    max_w = 0
    for text in text_lines:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, LINE_THICKNESS)
        max_w = max(max_w, tw)
    x = max(8, min(int(x), image_width - max_w - 8))
    y = max(line_h + 4, min(int(y), image_height - line_h * (len(text_lines) - 1) - 8))
    return x, y, line_h


def _scale_intrinsics(
    intrinsics: CameraIntrinsics,
    scale_x: float,
    scale_y: float,
    width: int,
    height: int,
) -> CameraIntrinsics:
    K = intrinsics.camera_matrix.copy()
    K[0, :] *= scale_x
    K[1, :] *= scale_y
    return CameraIntrinsics(
        camera_matrix=K,
        dist_coeffs=intrinsics.dist_coeffs,
        width=width,
        height=height,
        name=intrinsics.name,
    )


def _scale_aruco_result(aruco_result: dict, scale_x: float, scale_y: float) -> dict:
    scaled = {}
    xy_scale = np.array([scale_x, scale_y], dtype=np.float64)
    for marker_id, data in aruco_result.items():
        item = copy.copy(data)
        for key in ("raw_corners", "filtered_corners"):
            if key in item:
                item[key] = np.asarray(item[key], dtype=np.float64) * xy_scale
        scaled[marker_id] = item
    return scaled


def _scale_ellipse_result(ellipse_result: dict, scale_x: float, scale_y: float) -> dict:
    ellipse_scaled = {}
    xy_scale = np.array([scale_x, scale_y], dtype=np.float64)
    for key in ellipse_result.keys():
        if key in ("raw_corners", "filtered_corners"):
            if ellipse_result[key] is not None:
                ellipse_scaled[key] = np.asarray(ellipse_result[key].squeeze(), dtype=np.float64) * xy_scale
        elif key in ("rectangle"):
            ellipse_scaled[key] = np.asarray(ellipse_result[key], dtype=np.float64) * xy_scale
        else:
            ellipse_scaled[key] = ellipse_result[key]
    return ellipse_scaled


def draw_aruco_result_for_display(
    frame: np.ndarray,
    aruco_result: dict,
    intrinsics: CameraIntrinsics,
    ellipse_data: dict = None,
    robot_pose: Optional[tuple] = None,
    use_kalman: bool = True,
    robot_connected: bool = False,
    saved_counts: Optional[dict] = None,
    saved_images: int = 0,
    max_width: int = DISPLAY_MAX_WIDTH,
    max_height: int = DISPLAY_MAX_HEIGHT,
) -> np.ndarray:
    """
    缩放到最终显示尺寸后再绘制 overlay。

    高分辨率相机预览时，文字如果先画在原图上再整体 resize，会被插值模糊。
    这个函数同步缩放图像、内参和角点，然后调用统一的 draw_aruco_result()。
    """
    h, w = frame.shape[:2]
    scale = min(float(max_width) / float(w), float(max_height) / float(h), 1.0)
    disp_w = max(1, int(round(w * scale)))
    disp_h = max(1, int(round(h * scale)))

    if scale < 1.0:
        display_frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        display_frame = frame.copy()

    display_intrinsics = _scale_intrinsics(intrinsics, scale, scale, disp_w, disp_h)
    display_result = _scale_aruco_result(aruco_result, scale, scale)
    if ellipse_data:
        display_ellipse = _scale_ellipse_result(ellipse_data, scale, scale)
    else:
        display_ellipse = None

    return draw_aruco_result(
        display_frame,
        display_result,
        display_intrinsics,
        display_ellipse,
        robot_pose=robot_pose,
        use_kalman=use_kalman,
        robot_connected=robot_connected,
        saved_counts=saved_counts,
        saved_images=saved_images,
    )


def draw_aruco_result(
    frame: np.ndarray,
    aruco_result: dict,
    intrinsics: CameraIntrinsics,
    ellipse_data: dict = None,
    robot_pose: Optional[tuple] = None,
    use_kalman: bool = True,
    robot_connected: bool = False,
    saved_counts: Optional[dict] = None,
    saved_images: int = 0,
) -> np.ndarray:
    """
    在图像上绘制 ArUco 检测结果。

    Args:
        frame: 原始 BGR 图像
        aruco_result: ArucoDetector.detect() 的返回值
        intrinsics: 相机内参（用于绘制坐标轴）
        ellipse_data: 轮廓检测结果，含 rectangle/filtered_corners 等
        robot_pose: (x, y, z, rx, ry, rz) 机械臂 TCP 位姿，None 表示未连接
        use_kalman: 是否启用卡尔曼滤波（用于状态显示）
        robot_connected: 机械臂是否已连接
        saved_counts: {marker_id: count} 已保存位姿计数
        saved_images: 已保存图片数量

    Returns:
        绘制后的 BGR 图像
    """
    K = intrinsics.camera_matrix
    dist = intrinsics.dist_coeffs
    # 灰度输入转 BGR（mono 相机直接输出 gray）
    if frame.ndim == 2:
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        vis = frame.copy()
    h, w = vis.shape[:2]
    info_y = 40

    # --- 绘制 Contour / YOLO 检测结果: 矩形框 + 椭圆采样点 ---
    if ellipse_data:
        rect = ellipse_data.get('rectangle')
        if rect is not None:
            cv2.rectangle(vis, rect[0].astype(int), rect[1].astype(int),
                          (255, 0, 0), LINE_THICKNESS)
        corners = ellipse_data.get('filtered_corners')
        if corners is not None:
            for (u, v) in corners.astype(int):
                cv2.circle(vis, (u, v), 1, (255, 0, 0), -1)

    for marker_id, data in aruco_result.items():
        corners = data['filtered_corners'].astype(int)
        rvec = data['rvec_m2c']
        tvec = data['tvec_m2c']
        euler = data['euler_m2c_zyx']
        reproj = data['reproj_err']
        method = data.get('method', '')
        marker_length = data.get('marker_length', 100.0)

        # 颜色：HOLD=红，WARN=橙，正常=青
        if 'HOLD' in method:
            box_color = (0, 0, 255)
        elif '!' in method:
            box_color = (0, 165, 255)
        else:
            box_color = (255, 255, 0)

        cv2.polylines(vis, [corners], True, box_color, LINE_THICKNESS, cv2.LINE_AA)
        for j, (cx, cy) in enumerate(corners):
            cv2.circle(vis, (cx, cy), CORNER_RADIUS, (0, 255, 0), -1)
            _put_text(vis, str(j + 1), (cx + 4, cy - 4), scale=0.48, color=(0, 255, 0))

        center = (int(np.mean(corners[:, 0])), int(np.mean(corners[:, 1])))
        size_cm = marker_length / 10
        min_x = int(np.min(corners[:, 0]))
        max_x = int(np.max(corners[:, 0]))
        min_y = int(np.min(corners[:, 1]))
        max_y = int(np.max(corners[:, 1]))
        label_lines = [f"ID:{marker_id} {size_cm:.1f}cm"] + [
            f"{idx + 1}:({int(cx)},{int(cy)})"
            for idx, (cx, cy) in enumerate(corners)
        ]
        label_x, label_y, label_line_h = _clamp_label_origin(
            max_x + 8,
            min_y + 4,
            label_lines,
            w,
            h,
            scale=0.48,
        )
        for idx, text in enumerate(label_lines):
            color = box_color if idx == 0 else (0, 255, 0)
            _put_text(vis, text, (label_x, label_y + idx * label_line_h),
                      scale=0.48, color=color)
        cv2.drawFrameAxes(vis, K, dist, rvec, tvec, marker_length / 2, LINE_THICKNESS)

        t = tvec.flatten()
        _put_text(vis, f"ID{marker_id} {size_cm:.1f}cm {method} reproj={reproj:.2f}px",
                  (16, info_y), color=(220, 220, 220))
        _put_text(vis, f"M-C t: {t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f} mm",
                  (16, info_y + 18), color=(255, 80, 80))
        _put_text(vis, f"M-C r: {euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f} deg",
                  (16, info_y + 36), color=(255, 80, 80))
        info_y += 58

    # 机械臂位姿信息
    if robot_pose is not None:
        _put_text(vis, f"TCP t: {robot_pose[0]*1000:.1f}, {robot_pose[1]*1000:.1f}, {robot_pose[2]*1000:.1f} mm",
                  (16, info_y), color=(255, 255, 0))
        _put_text(vis, f"TCP r: {robot_pose[3]:.1f}, {robot_pose[4]:.1f}, {robot_pose[5]:.1f} deg",
                  (16, info_y + 18), color=(255, 255, 0))
    else:
        _put_text(vis, "TCP: NOT CONNECTED", (16, info_y), color=(0, 0, 255))

    # 状态栏
    kalman_str = "ON" if use_kalman else "OFF"
    conn_str = "Connected" if robot_connected else "Disconnected"
    total_saved = sum(saved_counts.values()) if saved_counts else 0
    _put_text(
        vis,
        f"K:{kalman_str} | A:{len(aruco_result)} | R:{conn_str} | Saved:{total_saved} | Img:{saved_images}",
        (16, h - 38), scale=FONT_SCALE_MID, color=(255, 255, 255),
    )
    _put_text(vis, "s=Save | c=Clear | r=Reconnect | p=Print | q=Quit",
              (16, h - 14), scale=FONT_SCALE_MID, color=(230, 230, 230))

    return vis
