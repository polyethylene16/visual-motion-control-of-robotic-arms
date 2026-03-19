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
    base_from_tool_old = [-684.241,110.538,187.596,175.6439,77.1752,-53.9327]
    cam_from_target_old = [-54.492,23.423,328.969,-177.8899,4.4028,86.3386]
    
    # 手眼标定结果
    tool_from_cam = [10.49, -61.88, 144.03, -0.26, 1.61, -0.08]
    # tool_from_cam = [-71.12, 46.12, -91.82, 10.31, -3.22, -79.23]
    # tool_from_cam = [-67.65, 62.14, -83.69, 11.8, -1.12, -85.07]
    # tool_from_cam = [-62.05, 44.16, -84.63, 4.43, -2.55, -77.73]
    # tool_from_cam = [-66.49, 44.78, -82.14, 9.46, -3.6, -74.37]
    
    # 目标位姿（相机看到的标定板位姿）
    # cam_from_target_new = [-85.799,-10.275,373.048,-178.4711,1.6555,87.6251]
    cam_from_target_new = [-89.137,-5.608,324.744,-178.3737,1.6098,86.4444]
    
    # ============================================================
    #                     历史数据记录
    # ============================================================
    # data pair 0130
    # base_from_tool [42.987, -931.920, 204.111, -147.170, 70.735, 123.748]  cam_from_target [24.9, -60.4, 300.1, 27.5, -4.7, 172.6]
    # base_from_tool [72.987, -891.920, 184.111, -147.170, 70.735, 123.748]  cam_from_target [54.8, -87.2, 336.9, 27.6, -4.8, 172.6]
    # base_from_tool [72.987, -891.920, 214.111, -147.170, 70.735, 123.748]  cam_from_target [57.2, -57.3, 340.6, 27.8, -4.5, 172.7]
    # base_from_tool [-186.399, -880.275, 171.929, -140.186, 70.792, 131.489]  cam_from_target [33.8, 28.2, 230.1, -1.0, -49.7, -90.6]
    # base_from_tool [-186.399, -880.275, 191.929, -140.186, 70.792, 131.489]  cam_from_target [33.8, 48.1, 232.9, -1.2, -49.9, -90.7]
    # base_from_tool [-186.399, -880.275, 201.929, -140.186, 70.792, 122.587]  cam_from_target [11.0, 60.0, 229.5, 12.1, -48.9, -102.1]
    
    # base_from_tool [-412.098, -940.943, 202.047, -147.670, 64.693, 125.886]  cam_from_target [68.1, -38.3, 367.4, 36.7, -7.9, -169.9]
    # base_from_tool [-412.098, -920.943, 202.047, -147.670, 64.693, 125.886]  cam_from_target [70.4, -41.9, 386.9, 36.6, -7.9, -169.8]
    # base_from_tool [-412.098, -920.943, 202.047, -137.670, 64.693, 125.886]  cam_from_target [20.5, -37.2, 386.4, 39.4, 1.4, -167.9]
    
    # 0205 
    # 小
    # base_from_tool [406.741, -812.899, 195.849, -154.01, 42.542, 138.315]   cam_from_target [60.2, -7.2, 403.8, -172.8, -15.7, -171.1]
    # base_from_tool [481.495, -984.106, 82.352, -158.117, 47.482, 130.122]   cam_from_target [57.6, 1.6, 176.9, 170.1, 1.7, -178.6]
    # 大
    # base_from_tool [381.088, -780.729, 54.249, -179.645, 27.013, 107.824]  cam_from_target [32.6, 82.7, 543.6, -139.7, 3.8, 161.1]
    # base_from_tool [468.221, -688.482, 109.818, -147.657, 29.63, 130.583]  cam_from_target [-17.3, 153.9, 616.7, -130.6, 19.8, -174.4] 
    # base_from_tool [84.777, -782.774, 193.548, -156.459, 67.566, 134.527]  cam_from_target [26.0, -41.1, 224.5, -162.8, -7.4, 177.6] 对准位姿
    # base_from_tool [209.765, -431.201, 263.542, -153.702, 67.519, 123.007] cam_from_target [163.6, -25.9, 553.1, -163.0, 6.9, 176.0] 
    # base_from_tool [285.906, -468.812, 357.140, -117.044, 62.487, 163.250] cam_from_target [259.1, 177.3, 501.0, -156.1, 2.1, -168.4]
    
    # 0206 
    # aruco_pose
    # -0.052492 0.548427 2.545229 168.2923 2.9845 -8.4886
    # -0.004653 0.544121 1.877832 167.9601 6.7956 -13.1636
    #  0.543274 0.402095 1.835543 171.6560 -1.3928 -4.9777
    
    # robot_tcp
    # 0.400100 -0.958129 0.368627 -168.2395 66.8535 130.6326 
    # 0.449407 -1.045235 0.343090 179.3542 67.3338 121.1270
    # 0.525786 -1.001494 0.336722 -163.0916 66.4077 136.4555
    
    # ============================================================
    #                       计算
    # ============================================================
    # 欧拉角约定
    robot_euler_order = 'ZYX'  # 机器人使用ZYX内旋 
    cam_euler_order = 'XYZ'    # 相机位姿使用ZYX内旋
    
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
