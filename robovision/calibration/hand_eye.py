"""
手眼标定算法 | Hand-Eye Calibration

从 Handeyecalib/hand_eye_calib.py 提升的核心算法，
转换为无副作用的纯函数接口。
支持文件读写、误差计算、结果格式化。
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from robovision.geometry.transforms import euler_to_rotmat, rotmat_to_euler

logger = logging.getLogger(__name__)


@dataclass
class HandEyeResult:
    """手眼标定结果。"""
    R_cam2gripper: np.ndarray  # (3, 3) 旋转矩阵
    t_cam2gripper: np.ndarray  # (3, 1) 平移向量（毫米）
    mean_pos: np.ndarray       # 标定板在基座下的平均位置（毫米）
    std_pos: np.ndarray        # 标准差（毫米）
    avg_error: float           # 平均误差（毫米）

    @property
    def euler_xyz_deg(self) -> np.ndarray:
        """旋转矩阵转 XYZ 内旋欧拉角（度）。"""
        return rotmat_to_euler(self.R_cam2gripper, order='XYZ')

    @property
    def translation_mm(self) -> np.ndarray:
        return self.t_cam2gripper.flatten()

    def to_matrix_4x4(self) -> np.ndarray:
        """转换为 4x4 齐次变换矩阵（cam2gripper）。"""
        T = np.eye(4)
        T[:3, :3] = self.R_cam2gripper
        T[:3, 3:4] = self.t_cam2gripper
        return T

    def quality_label(self) -> str:
        if self.avg_error < 2:
            return "优秀"
        elif self.avg_error < 5:
            return "良好"
        elif self.avg_error < 10:
            return "一般"
        else:
            return "较差"


def hand_eye_calibration(
    cam_data: list,
    robot_data: list,
    method: int = cv2.CALIB_HAND_EYE_TSAI,
) -> tuple:
    """
    手眼标定主函数（Eye-in-Hand 配置）。

    Args:
        cam_data: 相机数据列表，每项 [tx(m), ty(m), tz(m), rx(°), ry(°), rz(°)]
                  含义：board2cam，平移单位米，ZYX 内旋欧拉角（度），即 R = Rz(rz)@Ry(ry)@Rx(rx)
        robot_data: 机器人数据列表，每项 [tx(m), ty(m), tz(m), rx(°), ry(°), rz(°)]
                    含义：end2base，平移单位米（由 JAKARobot.get_tcp_pose() 写入），ZYX 内旋欧拉角（度，JAKA SDK 格式，R=Rz@Ry@Rx）
        method: OpenCV 手眼标定方法，默认 TSAI

    Returns:
        (R_cam2gripper, t_cam2gripper,
         R_gripper2base_list, t_gripper2base_list,
         R_target2cam_list, t_target2cam_list)
    """
    R_g2b_list, t_g2b_list = [], []
    R_t2c_list, t_t2c_list = [], []

    for cam, robot in zip(cam_data, robot_data):
        # 解析相机数据 (board2cam)，平移米 -> 毫米，欧拉角 ZYX（与旧脚本 euler_from_rotmat 一致）
        t_cam = np.array([[cam[0] * 1000], [cam[1] * 1000], [cam[2] * 1000]])
        R_cam = euler_to_rotmat(cam[3], cam[4], cam[5], order='ZYX')
        R_t2c_list.append(R_cam)
        t_t2c_list.append(t_cam)

        # 解析机器人数据 (end2base)，平移米 -> 毫米，欧拉角 ZYX（与旧脚本 euler_xyz_to_rotation 一致: R=Rz@Ry@Rx）
        t_robot = np.array([[robot[0] * 1000], [robot[1] * 1000], [robot[2] * 1000]])
        R_robot = euler_to_rotmat(robot[3], robot[4], robot[5], order='ZYX')
        R_g2b_list.append(R_robot)
        t_g2b_list.append(t_robot)

    R_c2g, t_c2g = cv2.calibrateHandEye(
        R_g2b_list, t_g2b_list,
        R_t2c_list, t_t2c_list,
        method=method,
    )
    return R_c2g, t_c2g, R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list


def compute_reprojection_error(
    R_cam2gripper: np.ndarray,
    t_cam2gripper: np.ndarray,
    R_gripper2base_list: list,
    t_gripper2base_list: list,
    R_target2cam_list: list,
    t_target2cam_list: list,
) -> tuple:
    """
    计算手眼标定重投影误差。

    原理：标定板在基座坐标系下的位置应固定不变。
    T_base_target = T_gripper2base @ T_cam2gripper @ T_target2cam

    Returns:
        (mean_pos, std_pos, avg_error, target_positions)
        单位：毫米
    """
    T_c2g = np.eye(4)
    T_c2g[:3, :3] = R_cam2gripper
    T_c2g[:3, 3:4] = t_cam2gripper

    target_positions = []
    for R_g2b, t_g2b, R_t2c, t_t2c in zip(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
    ):
        T_g2b = np.eye(4)
        T_g2b[:3, :3] = R_g2b
        T_g2b[:3, 3:4] = t_g2b

        T_t2c = np.eye(4)
        T_t2c[:3, :3] = R_t2c
        T_t2c[:3, 3:4] = t_t2c

        T_base_target = T_g2b @ T_c2g @ T_t2c
        target_positions.append(T_base_target[:3, 3])

    target_positions = np.array(target_positions)
    mean_pos = np.mean(target_positions, axis=0)
    std_pos = np.std(target_positions, axis=0)
    avg_error = float(np.mean(std_pos))
    return mean_pos, std_pos, avg_error, target_positions


def run_calibration(cam_data: list, robot_data: list) -> HandEyeResult:
    """
    完整手眼标定流程（标定 + 误差计算）。

    Args:
        cam_data: board2cam 数据
        robot_data: end2base 数据

    Returns:
        HandEyeResult 数据类
    """
    R_c2g, t_c2g, R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list = hand_eye_calibration(
        cam_data, robot_data
    )
    mean_pos, std_pos, avg_error, _ = compute_reprojection_error(
        R_c2g, t_c2g, R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list
    )
    return HandEyeResult(
        R_cam2gripper=R_c2g,
        t_cam2gripper=t_c2g,
        mean_pos=mean_pos,
        std_pos=std_pos,
        avg_error=avg_error,
    )


def load_hand_eye_result(path: str) -> np.ndarray:
    """
    从 hand_eye_result.txt 加载 cam2gripper 变换矩阵。

    文件格式（来自 Handeyecalib/hand_eye_result.txt）。

    Returns:
        4x4 numpy 矩阵
    """
    T = np.loadtxt(path)
    if T.shape == (3, 4):
        mat = np.eye(4)
        mat[:3, :] = T
        return mat
    elif T.shape == (4, 4):
        return T
    else:
        raise ValueError(f"不支持的矩阵格式: shape={T.shape}")


def save_hand_eye_result(path: str, result: HandEyeResult) -> None:
    """
    将手眼标定结果保存到文件（4x4 矩阵格式）。
    """
    T = result.to_matrix_4x4()
    np.savetxt(path, T, fmt='%.8f')
    logger.info("手眼标定结果已保存到 %s", path)


def print_results(result: HandEyeResult, target_positions: Optional[np.ndarray] = None) -> None:
    """输出手眼标定结果到日志。"""
    t = result.translation_mm
    euler = result.euler_xyz_deg
    p = result.mean_pos
    s = result.std_pos
    lines = [
        "=" * 60,
        "           手眼标定结果 (cam2gripper)",
        "=" * 60,
        "",
        "【平移向量】",
        f"  X: {t[0]:>10.2f} mm",
        f"  Y: {t[1]:>10.2f} mm",
        f"  Z: {t[2]:>10.2f} mm",
        f"  总距离: {np.linalg.norm(t):>7.2f} mm",
        "",
        "【欧拉角 (XYZ内旋)】",
        f"  Rx: {euler[0]:>10.2f} 度",
        f"  Ry: {euler[1]:>10.2f} 度",
        f"  Rz: {euler[2]:>10.2f} 度",
        "",
        "【旋转矩阵】",
    ]
    for row in result.R_cam2gripper:
        lines.append(f"  [{row[0]:>10.6f}, {row[1]:>10.6f}, {row[2]:>10.6f}]")
    lines += [
        "",
        "=" * 60,
        "           误差分析",
        "=" * 60,
        "",
        "【标定板在基座下的平均位置】",
        f"  平均位置: [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}] mm",
        f"  位置标准差: [{s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f}] mm",
        "",
        f"  平均误差: {result.avg_error:.2f} mm",
        f"  标定质量: {result.quality_label()}",
        "=" * 60,
    ]
    logger.info("\n%s", "\n".join(lines))
