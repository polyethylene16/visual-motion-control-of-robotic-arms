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
    base_from_tool_old = [-0.699587,-0.333039,0.185551,161.9858,25.8951,-17.1962]
    cam_from_target_old = [0.125556,-0.007624,0.448312,149.4301,-3.3427,167.8904]

    # 手眼标定结果
    tool_from_cam = [-0.118518, -0.172697, 0.178024, 3.106, 8.253, -89.78]

    # 目标位姿（相机看到的标定板位姿）
    base_from_tool_new = [-0.699587,-0.333039,0.185551,159.7738,24.2562,-22.4121]
    cam_from_target_new = [0.111855,-0.025144,0.448087,148.0144,-3.0826,163.0612]
    
    # ============================================================
    #                     历史数据记录
    # ============================================================
    # base_from_end
    # -0.709789,-0.323526,0.173084,169.9962,26.8689,-11.7212
    # -0.705078,-0.322729,0.181869,169.9962,26.8689,-11.7212
    # -0.702723,-0.322331,0.186262,169.9962,26.8689,-11.7212
    # -0.698355,-0.323237,0.184002,169.9962,26.8689,-11.7212
    # -0.699587,-0.333039,0.185551,169.9962,26.8689,-11.7212
    # -0.699587,-0.333039,0.185551,167.5618,25.8951,-17.1962
    # -0.699587,-0.333039,0.185551,161.9858,25.8951,-17.1962
    # -0.699587,-0.333039,0.185551,159.7738,24.2562,-22.4121
    # -0.699587,-0.333039,0.185551,158.8896,28.9349,-24.3852
    # -0.696788,-0.332330,0.189634,161.5843,30.6269,-18.9636
    # -0.698059,-0.330224,0.196263,161.5843,30.6269,-18.9636



    # ID=0 array (10cm):
    # -0.019574,-0.019084,0.400138,145.9907,2.3636,173.4123
    # -0.021235,-0.018691,0.410298,146.3206,2.2877,173.2936
    # -0.021942,-0.018267,0.414476,146.1575,2.2615,173.4298
    # -0.021747,-0.020511,0.414158,147.1207,2.3486,173.3598
    # -0.011811,-0.020540,0.416136,147.5184,2.2076,173.3883
    # -0.025713,-0.025532,0.413859,146.7060,2.3665,168.4464
    # 0.031711,-0.025713,0.414513,147.7813,-3.2542,168.0978
    # 0.017110,-0.034464,0.412670,146.8966,-3.2623,163.2173
    # 0.015910,0.016861,0.423531,151.7036,-1.7809,162.2677
    # 0.025067,0.025407,0.429688,152.5152,-1.9294,167.2860
    # 0.024298,0.030716,0.433979,152.4511,-1.8804,167.2338



    # ID=1 array (1.5cm):
    # 0.068133,0.007400,0.444200,146.1270,1.8979,172.8134
    # 0.066361,0.007900,0.453408,146.2810,1.9464,172.9209
    # 0.065606,0.008291,0.458594,146.2776,1.8003,173.0693
    # 0.066107,0.006443,0.458825,147.9107,2.0875,173.2646
    # 0.076178,0.006449,0.458488,147.4334,1.8416,173.3716
    # 0.063865,-0.006858,0.458196,148.4187,2.1360,167.9911
    # 0.125556,-0.007624,0.448312,149.4301,-3.3427,167.8904
    # 0.111855,-0.025144,0.448087,148.0144,-3.0826,163.0612
    # 0.110377,0.028603,0.456538,152.7902,-2.2269,161.9236
    # 0.118224,0.045583,0.460767,152.3882,-2.1112,166.8510
    # 0.117513,0.051067,0.465829,152.7225,-1.9687,166.7991



    # ID=2 array (4cm):
    # -0.103387,0.016438,0.421608,177.9567,-31.7925,84.6977
    # -0.103662,0.016736,0.427037,177.0695,-33.1608,85.1868
    # -0.105573,0.017313,0.435891,177.9538,-31.6433,84.7171
    # -0.105331,0.015293,0.434679,177.9793,-30.6288,84.7224
    # -0.095029,0.015312,0.435669,178.1972,-30.4644,84.4244
    # -0.105950,0.017006,0.434370,177.8923,-31.3848,79.8243
    # -0.045198,0.017241,0.440389,-175.9207,-31.0742,76.2258
    # -0.056209,0.014629,0.439035,-176.1373,-31.6154,71.4260
    # -0.056795,0.069382,0.446137,-177.8841,-26.9412,71.3229
    # -0.051395,0.071394,0.449464,-178.4106,-27.0066,76.6752
    # -0.052112,0.076681,0.453904,-178.2482,-26.8598,76.5753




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
