"""
奥比中光双目相机封装 | Orbbec Stereo Camera (Gemini 335LG etc.)

提供 RGB + Depth 对齐帧对，用于基于深度的 ArUco 位姿估计。
使用 pyorbbecsdk (Orbbec SDK v2) 接口。
"""

import logging
from typing import Optional, Tuple

import numpy as np

from .base import CameraInterface, CameraIntrinsics

logger = logging.getLogger(__name__)


class OrbbecCamera(CameraInterface):
    """
    奥比中光双目相机（Gemini 335LG / 335L / Femto 等）。

    同时输出对齐后的 RGB 帧和深度帧，支持现有单目流程（read_frame）
    以及新的 RGBD 流程（read_rgbd）。

    Args:
        intrinsics: 相机内参（RGB 相机）
        device_index: 设备索引（多相机时指定）
        align_to_color: 是否将深度对齐到 RGB 坐标系
        min_depth_mm: 最小有效深度（mm），低于此值视为无效
        max_depth_mm: 最大有效深度（mm），高于此值视为无效
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        device_index: int = 0,
        align_to_color: bool = True,
        min_depth_mm: int = 100,
        max_depth_mm: int = 600,
    ):
        self._intrinsics = intrinsics
        self._device_index = device_index
        self._align_to_color = align_to_color
        self._min_depth_mm = min_depth_mm
        self._max_depth_mm = max_depth_mm

        self._pipeline = None
        self._config = None
        self._align_filter = None
        self._latest_color = None
        self._latest_depth = None

    def open(self) -> None:
        try:
            from pyorbbecsdk import (
                Pipeline, Config, OBSensorType, OBFormat,
                OBAlignMode, AlignFilter,
            )
        except ImportError as e:
            raise RuntimeError(
                f"pyorbbecsdk 未安装。请参考 Orbbec SDK 文档安装: {e}"
            )

        try:
            self._pipeline = Pipeline()
            self._config = Config()

            # 配置 Color 流
            color_profiles = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            color_profile = color_profiles.get_default_video_stream_profile()
            self._config.enable_stream(color_profile)

            # 配置 Depth 流
            depth_profiles = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            depth_profile = depth_profiles.get_default_video_stream_profile()
            self._config.enable_stream(depth_profile)

            # Depth 对齐到 Color
            if self._align_to_color:
                self._align_filter = AlignFilter(OBAlignMode.HW_MODE)

            self._pipeline.start(self._config)
            logger.info("Orbbec 相机已打开 (device_index=%d, align=%s)",
                        self._device_index, self._align_to_color)

        except Exception as e:
            self._pipeline = None
            raise RuntimeError(f"Orbbec 相机初始化失败: {e}")

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取一帧 RGB 图像（兼容现有单目接口）。"""
        ok, color, _ = self.read_rgbd()
        return ok, color

    def read_rgbd(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        读取一帧对齐的 RGB + Depth 图像。

        Returns:
            (success, color_bgr, depth_mm):
            - color_bgr: BGR uint8 (H, W, 3)
            - depth_mm: uint16 深度图 (H, W)，单位毫米，0 表示无效
        """
        if self._pipeline is None:
            return False, None, None

        try:
            frameset = self._pipeline.wait_for_frames(200)
            if frameset is None:
                return False, None, None

            # 对齐
            if self._align_filter is not None:
                frameset = self._align_filter.process(frameset)

            # Color
            color_frame = frameset.get_color_frame()
            if color_frame is None:
                return False, None, None

            import cv2
            color_data = np.asarray(color_frame.get_data())

            # 处理不同颜色格式
            from pyorbbecsdk import OBFormat
            fmt = color_frame.get_format()
            if fmt == OBFormat.RGB:
                color_bgr = cv2.cvtColor(
                    color_data.reshape(color_frame.get_height(), color_frame.get_width(), 3),
                    cv2.COLOR_RGB2BGR,
                )
            elif fmt == OBFormat.MJPG:
                color_bgr = cv2.imdecode(color_data, cv2.IMREAD_COLOR)
            else:
                # BGR 或其他格式，尝试直接 reshape
                color_bgr = color_data.reshape(
                    color_frame.get_height(), color_frame.get_width(), 3
                )

            # Depth
            depth_frame = frameset.get_depth_frame()
            if depth_frame is None:
                return True, color_bgr, None

            depth_data = np.asarray(depth_frame.get_data()).reshape(
                depth_frame.get_height(), depth_frame.get_width()
            ).astype(np.uint16)

            # 深度范围过滤
            depth_data[depth_data < self._min_depth_mm] = 0
            depth_data[depth_data > self._max_depth_mm] = 0

            return True, color_bgr, depth_data

        except Exception as e:
            logger.warning("Orbbec 读帧异常: %s", e)
            return False, None, None

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
        logger.info("Orbbec 相机已释放")

    def get_intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics
