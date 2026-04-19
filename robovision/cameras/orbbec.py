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


def _parse_ob_format(ob_module, name):
    """把 YAML 中的格式名映射到 pyorbbecsdk.OBFormat 枚举。"""
    if not name:
        return None
    fmt_name = str(name).upper()
    fmt = getattr(ob_module.OBFormat, fmt_name, None)
    if fmt is None:
        raise ValueError(f"不支持的 Orbbec 图像格式: {name}")
    return fmt


def _find_stream_profile(profiles, width=0, height=0, fmt=None, fps=0):
    """按分辨率/格式/FPS 查找 profile，找不到时回退默认 profile。"""
    if profiles is None:
        return None
    if width and height:
        for i in range(len(profiles)):
            profile = profiles.get_stream_profile_by_index(i)
            if profile.get_width() != width or profile.get_height() != height:
                continue
            if fps and profile.get_fps() != fps:
                continue
            if fmt is not None and profile.get_format() != fmt:
                continue
            return profile
    return profiles.get_default_video_stream_profile()


def _decode_depth_frame(depth_frame):
    """把 Orbbec depth frame 的 byte buffer 解码成 uint16 毫米深度图。"""
    height = depth_frame.get_height()
    width = depth_frame.get_width()
    data = depth_frame.get_data()
    depth_data = np.frombuffer(data, dtype=np.uint16, count=height * width).reshape(
        height, width
    )

    depth_scale = 1.0
    if hasattr(depth_frame, "get_depth_scale"):
        depth_scale = float(depth_frame.get_depth_scale())

    if depth_scale != 1.0:
        depth_data = np.rint(depth_data.astype(np.float32) * depth_scale).astype(np.uint16)
    else:
        depth_data = depth_data.copy()

    return depth_data


def _decode_color_frame(color_frame, ob_module):
    """把 Orbbec color frame 的 byte buffer 解码成 BGR 图像。"""
    import cv2

    height = color_frame.get_height()
    width = color_frame.get_width()
    color_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
    fmt = color_frame.get_format()
    ob_format = ob_module.OBFormat

    if fmt == ob_format.MJPG:
        color_bgr = cv2.imdecode(color_data, cv2.IMREAD_COLOR)
        if color_bgr is None:
            raise ValueError("Orbbec MJPG 彩色帧解码失败")
        return color_bgr
    if fmt == ob_format.YUYV:
        yuyv = color_data.reshape((height, width, 2))
        return cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUYV)
    if fmt == ob_format.RGB:
        rgb = color_data.reshape((height, width, 3))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == ob_format.BGR:
        return color_data.reshape((height, width, 3)).copy()
    if fmt == ob_format.UYVY:
        uyvy = color_data.reshape((height, width, 2))
        return cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)
    if fmt == ob_format.NV12:
        nv12 = color_data.reshape((height * 3 // 2, width))
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

    raise ValueError(f"不支持的 Orbbec 彩色格式: {fmt}")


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
        align_mode: str = "HW_MODE",
        min_depth_mm: int = 100,
        max_depth_mm: int = 600,
        color_width: int = 0,
        color_height: int = 0,
        color_format: Optional[str] = None,
        color_fps: int = 0,
        depth_width: int = 0,
        depth_height: int = 0,
        depth_format: Optional[str] = None,
        depth_fps: int = 0,
    ):
        self._intrinsics = intrinsics
        self._device_index = device_index
        self._align_to_color = align_to_color
        self._align_mode = align_mode
        self._min_depth_mm = min_depth_mm
        self._max_depth_mm = max_depth_mm
        self._color_width = color_width
        self._color_height = color_height
        self._color_format = color_format
        self._color_fps = color_fps
        self._depth_width = depth_width
        self._depth_height = depth_height
        self._depth_format = depth_format
        self._depth_fps = depth_fps

        self._pipeline = None
        self._config = None
        self._align_filter = None
        self._latest_color = None
        self._latest_depth = None

    def open(self) -> None:
        try:
            import pyorbbecsdk as ob
            Pipeline = ob.Pipeline
            Config = ob.Config
            OBSensorType = ob.OBSensorType
            OBAlignMode = ob.OBAlignMode
            AlignFilter = ob.AlignFilter
        except ImportError as e:
            raise RuntimeError(
                f"pyorbbecsdk 未安装。请参考 Orbbec SDK 文档安装: {e}"
            )

        try:
            self._pipeline = Pipeline()
            self._config = Config()

            # 配置 Color 流
            color_profiles = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            color_fmt = _parse_ob_format(ob, self._color_format)
            color_profile = _find_stream_profile(
                color_profiles,
                width=self._color_width,
                height=self._color_height,
                fmt=color_fmt,
                fps=self._color_fps,
            )
            self._config.enable_stream(color_profile)

            # 配置 Depth 流
            depth_profiles = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            depth_fmt = _parse_ob_format(ob, self._depth_format)
            depth_profile = _find_stream_profile(
                depth_profiles,
                width=self._depth_width,
                height=self._depth_height,
                fmt=depth_fmt,
                fps=self._depth_fps,
            )
            self._config.enable_stream(depth_profile)

            # Depth 对齐到 Color。新 SDK 支持 config.set_align_mode，旧 SDK 用 AlignFilter。
            if self._align_to_color:
                align_enum = getattr(OBAlignMode, self._align_mode, OBAlignMode.HW_MODE)
                if hasattr(self._config, "set_align_mode"):
                    self._config.set_align_mode(align_enum)
                else:
                    self._align_filter = AlignFilter(align_enum)

            self._pipeline.start(self._config)
            logger.info(
                "Orbbec 相机已打开 (device_index=%d, color=%dx%d/%s@%s, depth=%dx%d/%s@%s, align=%s/%s)",
                self._device_index,
                color_profile.get_width(), color_profile.get_height(),
                color_profile.get_format(), color_profile.get_fps(),
                depth_profile.get_width(), depth_profile.get_height(),
                depth_profile.get_format(), depth_profile.get_fps(),
                self._align_to_color, self._align_mode,
            )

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

            import pyorbbecsdk as ob
            color_bgr = _decode_color_frame(color_frame, ob)

            # Depth
            depth_frame = frameset.get_depth_frame()
            if depth_frame is None:
                return True, color_bgr, None

            depth_data = _decode_depth_frame(depth_frame)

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
