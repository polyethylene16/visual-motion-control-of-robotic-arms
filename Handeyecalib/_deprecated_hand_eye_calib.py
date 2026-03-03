import numpy as np
import cv2

"""
手眼标定完整代码 (Eye-in-Hand 眼在手上配置)

坐标系说明:
    - base: 机器人基座坐标系
    - end/gripper: 机器人末端执行器坐标系
    - cam: 相机坐标系
    - target/board: 标定板坐标系

数据格式:
    - 相机数据: [tx, ty, tz, rx, ry, rz] - 标定板到相机的位姿 (board2cam)
                平移单位: 米, 欧拉角: XYZ内旋 (度)
    - 机器人数据: [tx, ty, tz, rx, ry, rz] - 末端到基座的位姿 (end2base)
                  平移单位: 毫米, 欧拉角: XYZ内旋 (度)

标定目标:
    求解 cam2gripper (相机到末端执行器的变换矩阵)
"""


def euler_xyz_to_rotation(rx, ry, rz):
    """
    欧拉角转旋转矩阵 (XYZ内旋，角度输入)
    
    参数:
        rx, ry, rz: 绕X、Y、Z轴的旋转角度 (度)
    
    返回:
        R: 3x3 旋转矩阵
    """
    # 角度转弧度
    rx, ry, rz = np.radians([rx, ry, rz])
    
    # 绕X轴旋转
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)]
    ])
    
    # 绕Y轴旋转
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    
    # 绕Z轴旋转
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1]
    ])
    
    # XYZ内旋 = ZYX矩阵乘法顺序
    R = Rz @ Ry @ Rx
    return R


def rotation_to_euler_xyz(R):
    """
    旋转矩阵转欧拉角 (XYZ内旋)
    
    参数:
        R: 3x3 旋转矩阵
    
    返回:
        rx, ry, rz: 欧拉角 (度)
    """
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    
    if sy > 1e-6:
        rx = np.arctan2(R[2, 1], R[2, 2])
        ry = np.arctan2(-R[2, 0], sy)
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0
    
    return np.degrees([rx, ry, rz])


def hand_eye_calibration(cam_data, robot_data):
    """
    手眼标定主函数
    
    参数:
        cam_data: 相机数据列表, 每项为 [tx, ty, tz, rx, ry, rz]
                  表示 board2cam, 平移单位: 米
        robot_data: 机器人数据列表, 每项为 [tx, ty, tz, rx, ry, rz]
                    表示 end2base, 平移单位: 毫米
    
    返回:
        R_cam2gripper: 相机到末端的旋转矩阵 (3x3)
        t_cam2gripper: 相机到末端的平移向量 (3x1), 单位: 毫米
    """
    
    R_gripper2base_list = []  # 末端到基座的旋转矩阵列表
    t_gripper2base_list = []  # 末端到基座的平移向量列表
    R_target2cam_list = []    # 标定板到相机的旋转矩阵列表
    t_target2cam_list = []    # 标定板到相机的平移向量列表
    
    for cam, robot in zip(cam_data, robot_data):
        # ============ 解析相机数据 (board2cam) ============
        # 平移: 米 -> 毫米
        t_cam = np.array([[cam[0] * 1000], 
                          [cam[1] * 1000], 
                          [cam[2] * 1000]])
        # 欧拉角 -> 旋转矩阵
        R_cam = euler_xyz_to_rotation(cam[3], cam[4], cam[5])
        
        R_target2cam_list.append(R_cam)
        t_target2cam_list.append(t_cam)
        
        # ============ 解析机器人数据 (end2base) ============
        # 平移: 已经是毫米
        t_robot = np.array([[robot[0]], 
                            [robot[1]], 
                            [robot[2]]])
        # 欧拉角 -> 旋转矩阵
        R_robot = euler_xyz_to_rotation(robot[3], robot[4], robot[5])
        
        R_gripper2base_list.append(R_robot)
        t_gripper2base_list.append(t_robot)
    
    # ============ 调用OpenCV手眼标定 ============
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
        method=cv2.CALIB_HAND_EYE_TSAI
    )
    
    return R_cam2gripper, t_cam2gripper, \
           R_gripper2base_list, t_gripper2base_list, \
           R_target2cam_list, t_target2cam_list


def compute_reprojection_error(R_cam2gripper, t_cam2gripper,
                                R_gripper2base_list, t_gripper2base_list,
                                R_target2cam_list, t_target2cam_list):
    """
    计算重投影误差
    
    原理: 标定板在基座坐标系下的位置应该固定不变
          T_base_target = T_gripper2base @ T_cam2gripper @ T_target2cam
    
    返回:
        mean_pos: 标定板在基座下的平均位置 (mm)
        std_pos: 位置标准差 (mm)
        avg_error: 平均误差 (mm)
    """
    target_positions = []
    
    for i in range(len(R_gripper2base_list)):
        # 构建 T_gripper2base (末端到基座)
        T_g2b = np.eye(4)
        T_g2b[:3, :3] = R_gripper2base_list[i]
        T_g2b[:3, 3:4] = t_gripper2base_list[i]
        
        # 构建 T_cam2gripper (相机到末端)
        T_c2g = np.eye(4)
        T_c2g[:3, :3] = R_cam2gripper
        T_c2g[:3, 3:4] = t_cam2gripper
        
        # 构建 T_target2cam (标定板到相机)
        T_t2c = np.eye(4)
        T_t2c[:3, :3] = R_target2cam_list[i]
        T_t2c[:3, 3:4] = t_target2cam_list[i]
        
        # 计算标定板在基座下的位置
        T_base_target = T_g2b @ T_c2g @ T_t2c
        target_positions.append(T_base_target[:3, 3])
    
    target_positions = np.array(target_positions)
    
    # 计算统计量
    mean_pos = np.mean(target_positions, axis=0)
    std_pos = np.std(target_positions, axis=0)
    avg_error = np.mean(std_pos)
    
    return mean_pos, std_pos, avg_error, target_positions


def print_results(R_cam2gripper, t_cam2gripper, 
                  mean_pos, std_pos, avg_error, target_positions):
    """
    打印标定结果
    """
    print("=" * 60)
    print("                   手眼标定结果 (cam2gripper)")
    print("=" * 60)
    
    # 平移结果
    print("\n【平移向量】")
    print(f"  X: {t_cam2gripper[0, 0]:>10.2f} mm")
    print(f"  Y: {t_cam2gripper[1, 0]:>10.2f} mm")
    print(f"  Z: {t_cam2gripper[2, 0]:>10.2f} mm")
    print(f"  总距离: {np.linalg.norm(t_cam2gripper):>7.2f} mm")
    
    # 欧拉角结果
    euler = rotation_to_euler_xyz(R_cam2gripper)
    print("\n【欧拉角 (XYZ内旋)】")
    print(f"  Rx: {euler[0]:>10.2f} 度")
    print(f"  Ry: {euler[1]:>10.2f} 度")
    print(f"  Rz: {euler[2]:>10.2f} 度")
    
    # 旋转矩阵
    print("\n【旋转矩阵】")
    for row in R_cam2gripper:
        print(f"  [{row[0]:>10.6f}, {row[1]:>10.6f}, {row[2]:>10.6f}]")
    
    # 误差分析
    print("\n" + "=" * 60)
    print("                       误差分析")
    print("=" * 60)
    
    print("\n【标定板在基座坐标系下的位置】")
    print(f"  平均位置: [{mean_pos[0]:.2f}, {mean_pos[1]:.2f}, {mean_pos[2]:.2f}] mm")
    print(f"  位置标准差: [{std_pos[0]:.2f}, {std_pos[1]:.2f}, {std_pos[2]:.2f}] mm")
    
    print("\n【各采样点的位置偏差】")
    for i, pos in enumerate(target_positions):
        deviation = pos - mean_pos
        print(f"  第{i+1:>2d}组: 偏差 = [{deviation[0]:>6.2f}, {deviation[1]:>6.2f}, {deviation[2]:>6.2f}] mm")
    
    print("\n" + "-" * 60)
    print(f"  平均误差: {avg_error:.2f} mm")
    print("-" * 60)
    
    # 评估标定质量
    if avg_error < 2:
        print("\n  ✅ 标定结果优秀!")
    elif avg_error < 5:
        print("\n  ✅ 标定结果良好!")
    elif avg_error < 10:
        print("\n  ⚠️ 标定结果一般，建议重新采集数据")
    else:
        print("\n  ❌ 标定结果较差，请检查数据或重新标定")
    
    print("=" * 60)


def main():
    """
    主函数
    """
    
    # ==================== 输入数据 ====================
    # 相机数据: [tx(米), ty(米), tz(米), rx(度), ry(度), rz(度)]
    # 含义: board2cam (标定板到相机的位姿)
    # 0130
    # cam_data = [
	# [0.195424, 0.132821, 0.551838, 40.2604, 18.6514, 158.0420],
	# [0.037745, 0.172868, 0.616117, 43.4308, 20.2303, -159.4548],
	# [0.137290, -0.010152, 0.583459, 34.2401, 25.8010, 129.9144],
	# [0.145564, 0.205489, 0.624678, 39.3735, 29.2504, -157.1613],
	# [0.125483, -0.044793, 0.488188, 28.5193, 25.5159, 132.7888],
	# [0.066730, 0.019023, 0.575732, 35.2108, 21.9433, 177.0471],
	# [-0.022980, 0.073374, 0.481729, 41.0117, 19.3004, -162.2833],
	# [0.121144, 0.092166, 0.389879, 43.1315, 5.8707, 160.0618],
	# [0.070946, 0.065270, 0.305228, 43.8557, -4.1570, -177.1013],
	# [0.049222, 0.046235, 0.393716, 40.8282, 3.3723, 155.7695],
	# [0.094474, 0.000258, 0.401895, 28.0070, 4.2842, 161.1572],
	# [0.258420, 0.047059, 0.331007, 23.4867, -1.7007, -168.1477],
	# [0.187299, -0.004197, 0.349263, 22.1431, 11.4108, 169.7468],
	# [0.184301, 0.029911, 0.496614, 28.0651, 24.5746, 150.3697]
	# ]
    cam_data = [
    [ 0.178339, -0.055765,  0.472259, -12.7954,  -2.0232,  68.4634],
    [-0.035218, -0.072411,  0.560836, -22.1006, -13.5715,  35.8554],
    [ 0.351248, -0.070546,  0.575122,  -3.7653,  -2.6253,  56.5146],
    [ 0.100726, -0.049965,  0.724407, -16.3285,  -8.3638,  24.0457],
    [ 0.054112, -0.039169,  0.739333, -13.6773,  -2.1740,  -8.3509],
    [ 0.114546,  0.010762,  0.694594, -12.4294,   6.1310,  40.8253],
    [ 0.058255, -0.366840,  0.521188,   8.6198,   5.6352,  14.1093],
    [ 0.049584, -0.164567,  0.607792,  -5.0082,   9.6197,  38.9773],
    [-0.132739, -0.094183,  0.604725,  -8.7315,   9.7876,   7.3960],
    [ 0.013198, -0.167474,  0.640124,  -5.5208,  18.6460,  41.0344],
    [-0.007333, -0.211170,  0.563142,  -5.3622,  18.5713,  40.9721],
    [-0.105511, -0.087172,  0.620740, -11.4334,  23.8278,  14.7293],
    [-0.161132, -0.009777,  0.585674, -20.6904,  23.9644,  18.2597],
    [-0.260730, -0.021741,  0.560806,  -8.5230,  21.3670, -16.1698],
    [ 0.095643, -0.270691,  0.637158,  -7.5484,  17.8122,  82.7458],
]

    
    # 机器人数据: [tx(毫米), ty(毫米), tz(毫米), rx(度), ry(度), rz(度)]
    # 含义: end2base (末端执行器到基座的位姿)
    # 0130
#     robot_data = poses = [
#     [  59.328,  -901.695,  189.343, -169.594,  38.371,  96.091],
#     [  -7.632,  -838.345,  234.457, -139.424,  23.274, 141.310],
#     [ 107.693,  -839.996,  142.615,  175.969,  36.895,  62.373],
#     [ 190.595,  -848.248,  175.702, -134.437,  14.979, 138.408],
#     [  99.632,  -893.963,   62.973, -177.053,  32.893,  68.749],
#     [ -29.675,  -807.199,  144.145, -152.558,  27.845, 117.708],
#     [-132.045,  -909.687,  123.825, -142.495,  23.355, 138.801],
#     [ -94.603,  -968.108,   51.473,  179.397,  39.148,  99.363],
#     [-164.524, -1013.788,  -39.463, -169.151,  39.148, 129.908],
#     [-171.149,  -945.935,   20.239,  174.065,  36.139,  94.674],
#     [-102.189, -950.888,  53.008, -178.354, 24.179, 102.451],
#     [  13.395, -950.094,   7.516, -170.367, 18.250, 135.592],
#     [  24.459, -971.841,  -1.174, -167.199, 17.839, 111.139],
#     [ 116.806, -939.322, 101.974, -165.265, 29.847,  89.371],
# ]
    
    robot_data = [
  [ 783.090, -710.194, 397.817, -101.487,  10.415, -168.287 ],
  [ 761.621, -618.110, 421.334, -100.797,  44.207,  176.240 ],
  [ 829.725, -516.671, 347.635, -113.696,  18.662, -174.669 ],
  [ 806.196, -438.069, 426.077, -114.730,  52.601,  170.815 ],
  [ 757.372, -443.091, 466.691, -177.711,  70.648,  115.403 ],
  [ 679.503, -538.831, 504.465, -110.142,  38.130, -168.355 ],
  [ 624.051, -600.101, 334.132, -156.140,  45.065,  151.296 ],
  [ 566.840, -698.658, 452.286, -120.488,  38.449, -171.755 ],
  [ 529.486, -740.469, 451.485, -150.188,  62.258,  155.965 ],
  [ 477.031, -777.463, 461.759, -118.871,  39.419, -162.117 ],

  [ 497.724, -852.452, 418.953, -119.306,  39.427, -162.385 ],
  [ 470.960, -849.782, 438.963, -135.737,  62.368, -176.641 ],
  [ 479.457, -912.555, 474.081, -112.763,  61.237, -156.322 ],
  [ 461.539, -908.716, 376.024,  151.969,  63.349,  109.387 ],
  [ 385.803, -885.868, 503.409, -102.826,   0.941, -146.316 ]
]

    # ==================== 执行标定 ====================
    R_cam2gripper, t_cam2gripper, \
    R_g2b_list, t_g2b_list, \
    R_t2c_list, t_t2c_list = hand_eye_calibration(cam_data, robot_data)
    
    # ==================== 计算误差 ====================
    mean_pos, std_pos, avg_error, target_positions = compute_reprojection_error(
        R_cam2gripper, t_cam2gripper,
        R_g2b_list, t_g2b_list,
        R_t2c_list, t_t2c_list
    )
    
    # ==================== 打印结果 ====================
    print_results(R_cam2gripper, t_cam2gripper, 
                  mean_pos, std_pos, avg_error, target_positions)


if __name__ == "__main__":
    main()


# 【平移向量】
#   X:     -67.72 mm
#   Y:      62.09 mm
#   Z:     -83.73 mm
#   总距离:  124.31 mm

# 【欧拉角 (XYZ内旋)】
#   Rx:      11.80 度
#   Ry:      -1.12 度
#   Rz:     -85.05 度
