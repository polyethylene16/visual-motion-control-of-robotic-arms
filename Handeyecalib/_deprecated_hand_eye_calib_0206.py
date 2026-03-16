import numpy as np
import cv2
from scipy.spatial.transform import Rotation
import os

"""
手眼标定完整代码 (Eye-in-Hand 眼在手上配置)

坐标系说明:
    - base: 机器人基座坐标系
    - end/gripper: 机器人末端执行器坐标系
    - cam: 相机坐标系
    - target/board: 标定板坐标系

数据格式:
    - 相机数据: [tx, ty, tz, rx, ry, rz] - 标定板到相机的位姿 (board2cam)
                平移单位: 米, 欧拉角: ZYX内旋 (度)
    - 机器人数据: [tx, ty, tz, rx, ry, rz] - 末端到基座的位姿 (end2base)
                  平移单位: 毫米, 欧拉角: ZYX内旋 (度)

标定目标:
    求解 cam2gripper (相机到末端执行器的变换矩阵)
"""

# ==================== 文件路径配置 ====================
CAMERA_POSE_FILE = "board_to_cam_0313.txt"   # 相机位姿文件 (米, 度)
ROBOT_POSE_FILE = "robot_tcp_0313.txt"        # 机器人位姿文件 (米, 度)


def load_pose_data(camera_file, robot_file):
    """
    从文件加载位姿数据
    
    参数:
        camera_file: 相机位姿文件路径
        robot_file: 机器人位姿文件路径
    
    返回:
        cam_data: 相机数据列表 [[tx, ty, tz, rx, ry, rz], ...]
                  平移单位: 米, 欧拉角: 度
        robot_data: 机器人数据列表 [[tx, ty, tz, rx, ry, rz], ...]
                    平移单位: 毫米, 欧拉角: 度
    """
    # 检查文件是否存在
    if not os.path.exists(camera_file):
        raise FileNotFoundError(f"找不到相机位姿文件: {camera_file}")
    if not os.path.exists(robot_file):
        raise FileNotFoundError(f"找不到机器人位姿文件: {robot_file}")
    
    # 读取相机数据 (跳过注释行)
    cam_data = []
    with open(camera_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                # 支持空格或逗号分隔
                if ',' in line:
                    values = [float(x.strip()) for x in line.split(',')]
                else:
                    values = [float(x) for x in line.split()]
                if len(values) == 6:
                    cam_data.append(values)
    
    # 读取机器人数据 (跳过注释行)
    robot_data = []
    with open(robot_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                # 支持空格或逗号分隔
                if ',' in line:
                    values = [float(x.strip()) for x in line.split(',')]
                else:
                    values = [float(x) for x in line.split()]
                if len(values) == 6:
                    robot_data.append(values)
    
    # 检查数据数量是否匹配
    if len(cam_data) != len(robot_data):
        raise ValueError(f"数据数量不匹配! 相机: {len(cam_data)}组, 机器人: {len(robot_data)}组")
    
    if len(cam_data) < 3:
        raise ValueError(f"数据量不足! 至少需要3组数据，当前只有{len(cam_data)}组")
    
    print(f"✅ 成功加载 {len(cam_data)} 组位姿数据")
    print(f"   相机数据来源: {camera_file} (单位: 米, 度)")
    print(f"   机器人数据来源: {robot_file} (单位: 米, 度)")
    
    return cam_data, robot_data


def hand_eye_calibration(cam_data, robot_data):
    """
    手眼标定主函数
    
    参数:
        cam_data: 相机数据列表, 每项为 [tx, ty, tz, rx, ry, rz]
                  表示 board2cam, 平移单位: 米, 欧拉角: ZYX内旋 (度)
        robot_data: 机器人数据列表, 每项为 [tx, ty, tz, rx, ry, rz]
                    表示 end2base, 平移单位: 米, 欧拉角: ZYX内旋 (度)  <-- 改为米
    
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
        # 欧拉角 -> 旋转矩阵 (ZYX内旋)
        # BUG(已知): 数据格式为 XYZ 内旋，此处错误地用 ZYX 解析，导致旋转矩阵错误。
        # 正确应为: Rotation.from_euler('XYZ', [cam[3], cam[4], cam[5]], degrees=True)
        # 新脚本 robovision/calibration/hand_eye.py 已修复此问题。
        R_cam = Rotation.from_euler('ZYX', [cam[5], cam[4], cam[3]], degrees=True).as_matrix()

        R_target2cam_list.append(R_cam)
        t_target2cam_list.append(t_cam)

        # ============ 解析机器人数据 (end2base) ============
        # 平移: 米 -> 毫米 (修改这里!)
        t_robot = np.array([[robot[0] * 1000],
                            [robot[1] * 1000],
                            [robot[2] * 1000]])
        # 欧拉角 -> 旋转矩阵 (ZYX内旋)
        # BUG(已知): 数据格式为 XYZ 内旋，此处错误地用 ZYX 解析，导致旋转矩阵错误。
        # 正确应为: Rotation.from_euler('XYZ', [robot[3], robot[4], robot[5]], degrees=True)
        # 新脚本 robovision/calibration/hand_eye.py 已修复此问题。
        R_robot = Rotation.from_euler('ZYX', [robot[5], robot[4], robot[3]], degrees=True).as_matrix()
        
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
    print("\n" + "=" * 60)
    print("                   手眼标定结果 (cam2gripper)")
    print("=" * 60)
    
    # 平移结果
    print("\n【平移向量】")
    print(f"  X: {t_cam2gripper[0, 0]:>10.2f} mm")
    print(f"  Y: {t_cam2gripper[1, 0]:>10.2f} mm")
    print(f"  Z: {t_cam2gripper[2, 0]:>10.2f} mm")
    print(f"  总距离: {np.linalg.norm(t_cam2gripper):>7.2f} mm")
    
    # 欧拉角结果 (ZYX内旋)
    rz, ry, rx = Rotation.from_matrix(R_cam2gripper).as_euler('ZYX', degrees=True)
    print("\n【欧拉角 (ZYX内旋)】")
    print(f"  Rx: {rx:>10.2f} 度")
    print(f"  Ry: {ry:>10.2f} 度")
    print(f"  Rz: {rz:>10.2f} 度")
    
    # 旋转矩阵
    print("\n【旋转矩阵】")
    for row in R_cam2gripper:
        print(f"  [{row[0]:>10.6f}, {row[1]:>10.6f}, {row[2]:>10.6f}]")
    
    # 4x4 变换矩阵
    print("\n【4x4 变换矩阵 T_cam2gripper】")
    T = np.eye(4)
    T[:3, :3] = R_cam2gripper
    T[:3, 3:4] = t_cam2gripper
    for row in T:
        print(f"  [{row[0]:>12.6f}, {row[1]:>12.6f}, {row[2]:>12.6f}, {row[3]:>12.6f}]")
    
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
        dev_norm = np.linalg.norm(deviation)
        print(f"  第{i+1:>2d}组: 偏差 = [{deviation[0]:>7.2f}, {deviation[1]:>7.2f}, {deviation[2]:>7.2f}] mm, 距离 = {dev_norm:.2f} mm")
    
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


def save_calibration_result(R_cam2gripper, t_cam2gripper, output_file="hand_eye_result.txt"):
    """
    保存标定结果到文件
    """
    rz, ry, rx = Rotation.from_matrix(R_cam2gripper).as_euler('ZYX', degrees=True)
    
    with open(output_file, 'w') as f:
        f.write("# 手眼标定结果 (cam2gripper)\n")
        f.write("# Eye-in-Hand 配置\n\n")
        
        f.write("# 平移向量 (mm)\n")
        f.write(f"tx: {t_cam2gripper[0, 0]:.6f}\n")
        f.write(f"ty: {t_cam2gripper[1, 0]:.6f}\n")
        f.write(f"tz: {t_cam2gripper[2, 0]:.6f}\n\n")
        
        f.write("# 欧拉角 ZYX内旋 (度)\n")
        f.write(f"rx: {rx:.6f}\n")
        f.write(f"ry: {ry:.6f}\n")
        f.write(f"rz: {rz:.6f}\n\n")
        
        f.write("# 旋转矩阵\n")
        for i, row in enumerate(R_cam2gripper):
            f.write(f"R[{i}]: {row[0]:.9f}, {row[1]:.9f}, {row[2]:.9f}\n")
        
        f.write("\n# 4x4 变换矩阵\n")
        T = np.eye(4)
        T[:3, :3] = R_cam2gripper
        T[:3, 3:4] = t_cam2gripper
        for i, row in enumerate(T):
            f.write(f"T[{i}]: {row[0]:.9f}, {row[1]:.9f}, {row[2]:.9f}, {row[3]:.9f}\n")
    
    print(f"\n📁 标定结果已保存到: {output_file}")


def main():
    """
    主函数
    """
    print("=" * 60)
    print("              手眼标定程序 (Eye-in-Hand)")
    print("=" * 60)
    
    # ==================== 加载数据 ====================
    try:
        cam_data, robot_data = load_pose_data(CAMERA_POSE_FILE, ROBOT_POSE_FILE)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ 错误: {e}")
        return
    
    # ==================== 执行标定 ====================
    print("\n正在执行手眼标定...")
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
    
    # ==================== 保存结果 ====================
    save_calibration_result(R_cam2gripper, t_cam2gripper)


if __name__ == "__main__":
    main()
    
    
# 【平移向量】
#   X:     -65.79 mm
#   Y:      36.70 mm
#   Z:     -86.88 mm
#   总距离:  115.00 mm

# 【欧拉角 (ZYX内旋)】
#   Rx:      10.86 度
#   Ry:      -4.15 度
#   Rz:     -78.78 度

    
    

