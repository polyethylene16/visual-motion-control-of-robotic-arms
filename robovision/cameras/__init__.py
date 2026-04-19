"""相机抽象层 | Camera Abstraction Layer"""

from .base import CameraInterface, CameraIntrinsics
from .hikvision import HikvisionCamera
from .usb import USBCamera
from .rtsp import RTSPCamera
from .mecheye import MechEyeCamera, MechEyeImageFolderCamera
from .orbbec import OrbbecCamera

__all__ = [
    'CameraInterface',
    'CameraIntrinsics',
    'HikvisionCamera',
    'USBCamera',
    'RTSPCamera',
    'MechEyeCamera',
    'MechEyeImageFolderCamera',
    'OrbbecCamera',
]


def build_camera(camera_name=None, config=None) -> CameraInterface:
    """
    工厂函数：根据配置名称创建相机实例。

    Args:
        camera_name: config/cameras.yaml 中的相机名称，None 时使用 default_camera
        config: Config 实例，None 时使用默认配置

    Returns:
        对应的 CameraInterface 实现
    """
    from robovision.config.loader import get_config
    cfg = config or get_config()
    cam_cfg = cfg.get_camera(camera_name)
    intrinsics = CameraIntrinsics.from_config(cam_cfg.intrinsics, name=cam_cfg.name)

    # 自动配置网络接口
    if cam_cfg.network:
        from robovision.network import ensure_interface
        n = cam_cfg.network
        ensure_interface(n.iface, n.local_ip, n.target_ip, n.delete_default_route)

    if cam_cfg.type == 'hikvision':
        return HikvisionCamera(intrinsics=intrinsics)
    elif cam_cfg.type == 'usb':
        conn = cam_cfg.connection
        return USBCamera(
            intrinsics=intrinsics,
            device_id=conn.device_id or 0,
            width=conn.width,
            height=conn.height,
            fps=conn.fps,
        )
    elif cam_cfg.type == 'rtsp':
        conn = cam_cfg.connection
        return RTSPCamera(
            intrinsics=intrinsics,
            url=conn.url,
            buffer_size=conn.buffer_size,
        )
    elif cam_cfg.type == 'mecheye':
        conn = cam_cfg.connection
        return MechEyeCamera(
            intrinsics=intrinsics,
            ip=conn.ip or "",
        )
    elif cam_cfg.type == 'orbbec':
        conn = cam_cfg.connection
        color_cfg = getattr(cam_cfg, 'color', None)
        depth_cfg = getattr(cam_cfg, 'depth', None)
        return OrbbecCamera(
            intrinsics=intrinsics,
            device_index=conn.device_id or 0 if conn else 0,
            align_to_color=depth_cfg.align_to_color if depth_cfg else True,
            align_mode=depth_cfg.align_mode if depth_cfg else "HW_MODE",
            min_depth_mm=depth_cfg.min_depth_mm if depth_cfg else 100,
            max_depth_mm=depth_cfg.max_depth_mm if depth_cfg else 600,
            color_width=color_cfg.width if color_cfg else 0,
            color_height=color_cfg.height if color_cfg else 0,
            color_format=color_cfg.format if color_cfg else None,
            color_fps=color_cfg.fps if color_cfg else 0,
            depth_width=depth_cfg.width if depth_cfg else 0,
            depth_height=depth_cfg.height if depth_cfg else 0,
            depth_format=depth_cfg.format if depth_cfg else None,
            depth_fps=depth_cfg.fps if depth_cfg else 0,
        )
    else:
        raise ValueError(f"未知相机类型: {cam_cfg.type!r}")
