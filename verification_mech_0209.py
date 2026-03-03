"""
视觉伺服位置计算脚本

配置:
    - 所有位姿格式: [x, y, z, rx, ry, rz]
    - 旋转约定: ZYX内旋 (Rz @ Ry @ Rx) 或 XYZ内旋 (Rx @ Ry @ Rz)
    - 手眼标定输出: tool_from_cam
    - 相机输出: cam_from_target (相机坐标系下看到的标定板位姿)
"""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_matrix(pose, euler_order='ZYX'):
    """
    位姿转齐次变换矩阵
    
    参数:
        pose: [x, y, z, rx, ry, rz]
        euler_order: 'ZYX' (内旋 Rz @ Ry @ Rx) 或 'XYZ' (内旋 Rx @ Ry @ Rz)
    
    返回:
        4x4 齐次变换矩阵
    """
    x, y, z, rx, ry, rz = pose
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    if euler_order == 'ZYX':
        T[:3, :3] = Rotation.from_euler('ZYX', [rz, ry, rx], degrees=True).as_matrix()
    elif euler_order == 'XYZ':
        T[:3, :3] = Rotation.from_euler('XYZ', [rx, ry, rz], degrees=True).as_matrix()
    else:
        raise ValueError(f"不支持的欧拉角顺序: {euler_order}")
    return T


def matrix_to_pose(T, euler_order='ZYX'):
    """
    齐次变换矩阵转位姿
    
    参数:
        T: 4x4 齐次变换矩阵
        euler_order: 'ZYX' (内旋 Rz @ Ry @ Rx) 或 'XYZ' (内旋 Rx @ Ry @ Rz)
    
    返回:
        [x, y, z, rx, ry, rz]
    """
    x, y, z = T[:3, 3]
    if euler_order == 'ZYX':
        rz, ry, rx = Rotation.from_matrix(T[:3, :3]).as_euler('ZYX', degrees=True)
    elif euler_order == 'XYZ':
        rx, ry, rz = Rotation.from_matrix(T[:3, :3]).as_euler('XYZ', degrees=True)
    else:
        raise ValueError(f"不支持的欧拉角顺序: {euler_order}")
    return [x, y, z, rx, ry, rz]


def compute_new_tool_pose(base_from_tool_old_mat, cam_from_target_old_mat, tool_from_cam_mat, cam_from_target_new_mat):
    """
    计算新位置的机器人位姿
    
    原理:
        1. 标定板在基座坐标系下的位置是固定的
        2. base_from_target = base_from_tool @ tool_from_cam @ cam_from_target
        3. 由新的 cam_from_target_new 反推 base_from_tool_new
    
    参数:
        base_from_tool_old_mat: 4x4 旧位置机器人位姿矩阵
        cam_from_target_old_mat: 4x4 旧位置相机看到的标定板位姿矩阵
        tool_from_cam_mat: 4x4 手眼标定结果矩阵
        cam_from_target_new_mat: 4x4 新位置相机看到的标定板位姿矩阵
    
    返回:
        base_from_tool_new_mat: 4x4 新位置机器人位姿矩阵
    """
    # 计算标定板在基座坐标系下的固定位置
    # base_from_target = base_from_tool_old @ tool_from_cam @ cam_from_target_old
    base_from_target_mat = base_from_tool_old_mat @ tool_from_cam_mat @ cam_from_target_old_mat
    
    # 计算新位置的机器人位姿
    # base_from_target = base_from_tool_new @ tool_from_cam @ cam_from_target_new
    # => base_from_tool_new = base_from_target @ inv(cam_from_target_new) @ inv(tool_from_cam)
    target_from_cam_new_mat = np.linalg.inv(cam_from_target_new_mat)
    cam_from_tool_mat = np.linalg.inv(tool_from_cam_mat)
    base_from_tool_new_mat = base_from_target_mat @ target_from_cam_new_mat @ cam_from_tool_mat
    
    return base_from_tool_new_mat


def compute_tool_delta_in_base(base_from_tool_old_mat, base_from_tool_new_mat, euler_order='ZYX'):
    """
    计算tool位姿变化量（在base坐标系下）
    
    参数:
        base_from_tool_old_mat: 4x4 旧位置机器人位姿矩阵
        base_from_tool_new_mat: 4x4 新位置机器人位姿矩阵
        euler_order: 'ZYX' 或 'XYZ'，用于输出旋转变化的欧拉角表示
    
    返回:
        delta_pose_in_base: [dx, dy, dz, drx, dry, drz] 在base坐标系下的位姿变化
    """
    # 在base坐标系下的平移变化：直接做差
    dx = base_from_tool_new_mat[0, 3] - base_from_tool_old_mat[0, 3]
    dy = base_from_tool_new_mat[1, 3] - base_from_tool_old_mat[1, 3]
    dz = base_from_tool_new_mat[2, 3] - base_from_tool_old_mat[2, 3]
    
    # 在base坐标系下的旋转变化：R_delta = R_new @ R_old^T
    R_old = base_from_tool_old_mat[:3, :3]
    R_new = base_from_tool_new_mat[:3, :3]
    R_delta = R_new @ R_old.T
    
    # 提取旋转变化的欧拉角
    if euler_order == 'ZYX':
        drz, dry, drx = Rotation.from_matrix(R_delta).as_euler('ZYX', degrees=True)
    elif euler_order == 'XYZ':
        drx, dry, drz = Rotation.from_matrix(R_delta).as_euler('XYZ', degrees=True)
    else:
        raise ValueError(f"不支持的欧拉角顺序: {euler_order}")
    
    return [dx, dy, dz, drx, dry, drz]


def verify_calibration(base_from_tool_mat, tool_from_cam_mat, cam_from_target_mat):
    """
    计算标定板在基座坐标系下的位置，用于验证标定精度
    
    参数:
        base_from_tool_mat: 机器人位姿矩阵
        tool_from_cam_mat: 手眼标定结果矩阵
        cam_from_target_mat: 相机看到的标定板位姿矩阵
    
    返回:
        base_from_target 的平移部分 [x, y, z]
    """
    base_from_target = base_from_tool_mat @ tool_from_cam_mat @ cam_from_target_mat
    return base_from_target[:3, 3]


if __name__ == "__main__":
    # ============================================================
    #                       输入数据
    # ============================================================
    # 所有数据格式: [x, y, z, rx, ry, rz]
    # 机器人位姿单位: mm, deg
    # 相机位姿单位: mm, deg
    
    # 当前位姿
    base_from_tool_old = [-0.549601, -0.258706, 0.186881, -179.489, 3.606, -9.108]
    cam_from_target_old = [0.019362, -0.009624, 0.351656, -176.234, -7.259, -178.590]
    
    # 手眼标定结果
    tool_from_cam = [-0.070828, 0.015558, 0.150199, 0.785, -7.33, -91.427]
    
    # 目标位姿（相机看到的标定板位姿）
    base_from_tool_new = [-0.549601, -0.258706, 0.206881, -179.489, 3.606, -9.108]
    cam_from_target_new = [0.022099, -0.008702, 0.381313, -176.033, -7.104, -178.783]
    
    
    # ============================================================
    #                     历史数据记录
    # ============================================================
    # base_from_end 
    # [-0.549601, -0.258706, 0.166881, -179.489, 3.606, -9.108]
    # [-0.549601, -0.258706, 0.186881, -179.489, 3.606, -9.108]
    # [-0.549601, -0.258706, 0.206881, -179.489, 3.606, -9.108]
    # [-0.549601, -0.258706, 0.226881, -179.489, 3.606, -9.108]
    # [-0.569601, -0.258706, 0.226881, -179.489, 3.606, -9.108]


    # ID=0 array (10cm):
    # [
    #   [0.017253, -0.011044, 0.332700, -176.134, -6.961, -178.574],
    #   [0.019362, -0.009624, 0.351656, -176.234, -7.259, -178.590],
    #   [0.022099, -0.008702, 0.381313, -176.033, -7.104, -178.783],
    #   [0.024386, -0.007101, 0.401101, -176.238, -6.993, -178.753],
    #   [0.026743, 0.012617, 0.392187, 176.219, -5.638, -178.577],
    # ]

    # ID=1 array (1.5cm):
    # [
    #   [0.098334, 0.032943, 0.329990, -176.362, 0.277, -177.874],
    #   [0.101055, 0.034584, 0.351290, -174.993, -1.028, -177.897],
    #   [0.102295, 0.035615, 0.367332, -176.827, 1.959, -177.864],
    #   [0.105761, 0.037570, 0.391415, -175.397, -2.714, -178.588],
    #   [0.109219, 0.058113, 0.392849, -175.568, -5.695, -178.371],
    # ]

    # ID=2 array (4cm):
    # [
    #   [-0.063163, 0.016411, 0.330234, -172.237, 4.242, 92.173],
    #   [-0.060141, 0.017492, 0.342314, -172.531, 4.098, 92.224],
    #   [-0.058064, 0.018863, 0.361921, -174.413, 3.545, 92.316],
    #   [-0.055724, 0.020323, 0.379857, -173.700, 3.777, 91.863],
    #   [-0.054779, 0.039713, 0.387425, -172.036, 4.963, 91.890],
    # ]

    




    # ============================================================
    #                       计算
    # ============================================================
    # 欧拉角约定
    robot_euler_order = 'ZYX'  # 机器人使用ZYX内旋 
    cam_euler_order = 'ZYX'    # 相机位姿使用ZYX内旋
    
    # 转换为矩阵
    base_from_tool_old_mat = pose_to_matrix(base_from_tool_old, robot_euler_order)
    tool_from_cam_mat = pose_to_matrix(tool_from_cam, robot_euler_order)
    cam_from_target_old_mat = pose_to_matrix(cam_from_target_old, cam_euler_order)
    cam_from_target_new_mat = pose_to_matrix(cam_from_target_new, cam_euler_order)
    
    # 计算新位姿矩阵
    base_from_tool_new_mat = compute_new_tool_pose(
        base_from_tool_old_mat, cam_from_target_old_mat, tool_from_cam_mat, cam_from_target_new_mat
    )
    
    # 转换回位姿
    result = matrix_to_pose(base_from_tool_new_mat, robot_euler_order)
    
    # 计算在base坐标系下的位姿变化
    delta_in_base = compute_tool_delta_in_base(base_from_tool_old_mat, base_from_tool_new_mat, robot_euler_order)
    
    # ============================================================
    #                       输出结果
    # ============================================================
    print("=" * 60)
    print(f"【机器人欧拉角约定: {robot_euler_order}内旋】")
    print(f"【相机欧拉角约定: {cam_euler_order}内旋】")
    print("=" * 60)
    print("【旧位姿】")
    print(f"base_from_tool_old: [x={base_from_tool_old[0]:.3f}, y={base_from_tool_old[1]:.3f}, z={base_from_tool_old[2]:.3f}, rx={base_from_tool_old[3]:.3f}, ry={base_from_tool_old[4]:.3f}, rz={base_from_tool_old[5]:.3f}]")
    
    print("\n" + "=" * 60)
    print("【新位姿】")
    print(f"base_from_tool_new: [x={result[0]:.3f}, y={result[1]:.3f}, z={result[2]:.3f}, rx={result[3]:.3f}, ry={result[4]:.3f}, rz={result[5]:.3f}]")
    
    print("\n" + "=" * 60)
    print("【位姿变化量 (base坐标系下)】")
    print(f"平移变化 (dx, dy, dz): [{delta_in_base[0]:.3f}, {delta_in_base[1]:.3f}, {delta_in_base[2]:.3f}] m")
    print(f"旋转变化 (drx, dry, drz): [{delta_in_base[3]:.3f}, {delta_in_base[4]:.3f}, {delta_in_base[5]:.3f}] deg")
    
    # 计算平移总距离
    total_distance = np.sqrt(delta_in_base[0]**2 + delta_in_base[1]**2 + delta_in_base[2]**2)
    print(f"平移总距离: {total_distance:.3f} m")
    
    # ============================================================
    #                     标定验证
    # ============================================================
    print("\n" + "=" * 60)
    print("【标定验证】")
    print("标定板在基座坐标系下的位置 (理论上应该一致):")
    
    # 使用旧数据计算
    target_pos_old = verify_calibration(base_from_tool_old_mat, tool_from_cam_mat, cam_from_target_old_mat)
    print(f"  旧位置计算: [{target_pos_old[0]:.2f}, {target_pos_old[1]:.2f}, {target_pos_old[2]:.2f}] mm")
    
    # 使用新数据计算 (如果有真实的新位姿可以验证)
    target_pos_new = verify_calibration(base_from_tool_new_mat, tool_from_cam_mat, cam_from_target_new_mat)
    print(f"  新位置计算: [{target_pos_new[0]:.2f}, {target_pos_new[1]:.2f}, {target_pos_new[2]:.2f}] mm")
    
    diff = np.linalg.norm(target_pos_old - target_pos_new)
    print(f"  位置差异: {diff:.2f} mm")
    if diff < 5:
        print("  ✅ 标定结果一致性良好")
    else:
        print("  ⚠️ 存在较大差异，请检查数据或标定")
