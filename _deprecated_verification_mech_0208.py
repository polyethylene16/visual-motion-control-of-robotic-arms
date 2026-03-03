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
    base_from_tool_old = [-0.762993, -0.333745, 0.425513, -174.856, 54.608, 3.450]
    cam_from_target_old = [0.055215, 0.056281, 0.306035, -176.970, 5.852, 97.315]
    
    # 手眼标定结果
    tool_from_cam = [-0.070828, 0.015558, 0.150199, 0.785, -7.33, -91.427]
    
    # 目标位姿（相机看到的标定板位姿）
    cam_from_target_new = [0.055366, 0.041419, 0.297067, -174.187, 6.351, 97.232]
    base_from_tool_new = [-0.762993, -0.333745, 0.405513, -174.856, 54.608, 3.450]
    
    # ============================================================
    #                     历史数据记录
    # ============================================================
    # 4 cm 
    # base_from_end 
    # [-0.762993, -0.333745, 0.425513, -174.856, 54.608, 3.450]
    # [-0.762993, -0.333745, 0.405513, -174.856, 54.608, 3.450]
    # [-0.762993, -0.313745, 0.405513, -174.856, 54.608, 3.450]
    # [-0.762993, -0.313745, 0.405513, -179.740, 54.628, -1.572]
    # [-0.721447, -0.315117, 0.435023, -179.740, 54.628, -1.572]
    # [-0.719547, -0.316057, 0.449001, -172.890, 52.222, 9.412]


    # [0.055215, 0.056281, 0.306035, -176.970, 5.852, 97.315]
    # [0.055366, 0.041419, 0.297067, -174.187, 6.351, 97.232]
    # [0.037106, 0.040410, 0.298154, -176.611, 7.296, 97.302]
    # [0.041300, 0.040414, 0.298079, -169.293, 6.259, 94.278]
    # [0.047745, 0.040496, 0.343464, -173.542, 8.133, 94.606]
    # [0.069359, 0.033511, 0.346414, -176.377, 3.519, 100.735]

    # 10 cm 
    # base_from_end 
    #   [
    #   [-0.783187, 0.181134, 0.149692, -176.165, -0.735, -11.640],
    #   [-0.763187, 0.181134, 0.149692, -176.165, -0.735, -11.640],
    #   [-0.763187, 0.181134, 0.169692, -176.165, -0.735, -11.640],
    #   [-0.763187, 0.181134, 0.169692, -176.165, -0.735, -16.640],
    #   [-0.763187, 0.181134, 0.180220, -175.011,  1.077, -16.465]
    #   ]


    # cam_from_target
    # 0.037964,0.003086,0.314446,-179.929,-3.881,-179.497
    # 0.034019,-0.015862,0.308079,179.526,-1.941,-179.434
    # 0.035339,-0.015935,0.327603,-179.423,-1.385,-179.504
    # 0.028488,-0.017109,0.335102,-179.583,-3.645,175.444
    # 0.019424,-0.001679,0.348729,-177.991,-2.009,175.543


    # 1.5cm 
    # base_from_end 
    #   [
    #   [-0.654804, -0.331057, 0.556116, -173.812, 75.615, -16.162],
    #   [-0.654804, -0.331057, 0.536116, -173.812, 75.615, -16.162],
    #   [-0.654804, -0.311057, 0.536116, -173.812, 75.615, -16.162],
    #   [-0.659804, -0.330993, 0.536116, -176.782, 77.332, -19.881],
    #   [-0.590675, -0.504664, 0.493509, -124.766, 78.313, 33.115]
    #   ]

    # -0.070490,0.095874,0.409936,175.653,16.260,84.506
    # -0.070049,0.075683,0.405566,165.373,14.916,84.585
    # -0.089675,0.076361,0.398261,156.462,6.765,86.790
    # -0.074921,0.094278,0.397447,162.872,8.546,85.412
    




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
    print(f"平移变化 (dx, dy, dz): [{delta_in_base[0]:.3f}, {delta_in_base[1]:.3f}, {delta_in_base[2]:.3f}] mm")
    print(f"旋转变化 (drx, dry, drz): [{delta_in_base[3]:.3f}, {delta_in_base[4]:.3f}, {delta_in_base[5]:.3f}] deg")
    
    # 计算平移总距离
    total_distance = np.sqrt(delta_in_base[0]**2 + delta_in_base[1]**2 + delta_in_base[2]**2)
    print(f"平移总距离: {total_distance:.3f} mm")
    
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
