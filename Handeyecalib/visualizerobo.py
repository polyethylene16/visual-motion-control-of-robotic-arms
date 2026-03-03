import cv2
import numpy as np
import os
import time  # 新增：导入时间模块用于定时

# =========================
# 全局配置（所有全局变量集中定义）
# =========================
# 文件/画布配置
POSE_FILE = "robot_pose.txt"
CANVAS_SIZE = (1000, 800)
AXIS_LENGTH = 0.1               # 轴长（米）
EULER_ORDER = "ZYX"
TRANSLATE_UNIT = "millimeter"
REFRESH_INTERVAL = 0.5          # 新增：文件刷新间隔（秒）

# 视角控制（全局变量）
VIEW_PITCH = 0        # 绕X轴旋转（俯仰）→ Q/E控制（初始0°）
VIEW_YAW = 0          # 绕Y轴旋转（偏航）→ W/S控制（初始0°）
VIEW_ROLL = 0         # 绕Z轴旋转（翻滚）→ A/D控制（初始0°）
VIEW_SCALE = 500      # 缩放因子（像素/米）→ 鼠标滚轮控制
VIEW_OFFSET_X = CANVAS_SIZE[0]//2
VIEW_OFFSET_Y = CANVAS_SIZE[1]//2
ROTATE_STEP = 1.0     # 按键旋转步长（度/次）

# 样式配置
WORLD_AXIS_WIDTH = 3    # 世界坐标系线宽（粗）
CAMERA_AXIS_WIDTH = 2   # 相机坐标系线宽（稍粗）
BACKGROUND_COLOR = (255, 255, 255)  # 白色背景
TEXT_COLOR = (0, 0, 0)              # 黑色文字
WORLD_AXIS_COLOR_X = (0, 0, 255)    # 世界X轴（红）- 统一为纯红
WORLD_AXIS_COLOR_Y = (0, 255, 0)    # 世界Y轴（绿）- 统一为纯绿
WORLD_AXIS_COLOR_Z = (255, 0, 0)    # 世界Z轴（蓝）- 统一为纯蓝
CAMERA_AXIS_COLOR_X = (0, 0, 255)   # 相机X轴（红）
CAMERA_AXIS_COLOR_Y = (0, 255, 0)   # 相机Y轴（绿）
CAMERA_AXIS_COLOR_Z = (255, 0, 0)   # 相机Z轴（蓝）

# =========================
# 1. 解析位姿文件（复用原有逻辑，无修改）
# =========================
def read_camera_poses(file_path):
    translations = []
    rotations = []
    
    if not os.path.exists(file_path):
        print(f"❌ 找不到文件: {file_path}")
        return translations, rotations

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                x, y, z, rx, ry, rz = map(float, line.split())
            except ValueError:
                print(f"⚠️ 第{line_idx+1}行格式错误，跳过")
                continue

            # 单位转换
            if TRANSLATE_UNIT == "millimeter":
                x, y, z = x/1000.0, y/1000.0, z/1000.0

            # 欧拉角转旋转矩阵
            def euler2rot(rx_deg, ry_deg, rz_deg):
                rx = np.radians(rx_deg)
                ry = np.radians(ry_deg)
                rz = np.radians(rz_deg)
                Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
                Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
                Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
                if EULER_ORDER == "XYZ":
                    return Rx @ Ry @ Rz
                elif EULER_ORDER == "ZYX":
                    return Rz @ Ry @ Rx
                return np.eye(3)
            
            R = euler2rot(rx, ry, rz)
            translations.append(np.array([x, y, z]))
            rotations.append(R)

    print(f"✅ 加载 {len(translations)} 组有效位姿（自动刷新）")
    return translations, rotations

# =========================
# 2. 3D→2D投影（复用原有修改后逻辑）
# =========================
def project_3d_to_2d(points_3d, pitch, yaw, roll, scale, offset_x, offset_y):
    pitch_rad = np.radians(pitch)
    yaw_rad = np.radians(yaw)
    roll_rad = np.radians(roll)
    
    # 绕X轴（Pitch）旋转矩阵
    R_pitch = np.array([
        [1, 0, 0],
        [0, np.cos(pitch_rad), np.sin(pitch_rad)],
        [0, -np.sin(pitch_rad), np.cos(pitch_rad)]
    ])
    # 绕Y轴（Yaw）旋转矩阵
    R_yaw = np.array([
        [np.cos(yaw_rad), 0, -np.sin(yaw_rad)],
        [0, 1, 0],
        [np.sin(yaw_rad), 0, np.cos(yaw_rad)]
    ])
    # 绕Z轴（Roll）旋转矩阵
    R_roll = np.array([
        [np.cos(roll_rad), -np.sin(roll_rad), 0],
        [np.sin(roll_rad), np.cos(roll_rad), 0],
        [0, 0, 1]
    ])
    
    # 组合旋转矩阵（Roll → Pitch → Yaw）
    R_view = R_yaw @ R_pitch @ R_roll

    # 3D点变换 + 2D投影 - 核心修改：去掉y轴的负号，实现y向下为正
    points_3d_rot = (R_view @ points_3d.T).T
    points_2d = np.zeros((len(points_3d), 2), dtype=np.int32)
    points_2d[:, 0] = (points_3d_rot[:, 0] * scale) + offset_x  # x轴：右为正
    points_2d[:, 1] = (points_3d_rot[:, 1] * scale) + offset_y   # y轴：下为正（去掉原有的负号）
    return points_2d

# =========================
# 3. 鼠标回调（仅滚轮缩放）
# =========================
def mouse_callback(event, x, y, flags, param):
    global VIEW_SCALE
    if event == cv2.EVENT_MOUSEWHEEL:
        if flags > 0:
            VIEW_SCALE *= 1.1  # 滚轮上：放大
        else:
            VIEW_SCALE *= 0.9  # 滚轮下：缩小
        VIEW_SCALE = max(100, min(VIEW_SCALE, 2000))  # 限制缩放范围

# =========================
# 4. 主绘制函数（新增自动刷新逻辑）
# =========================
def draw_interactive_poses():
    # 初始化变量
    translations, rotations = read_camera_poses(POSE_FILE)  # 首次读取
    last_read_time = time.time()  # 新增：记录上次读取文件的时间
    
    # 声明全局变量
    global VIEW_PITCH, VIEW_YAW, VIEW_ROLL, VIEW_SCALE, VIEW_OFFSET_X, VIEW_OFFSET_Y
    
    # 创建窗口
    cv2.namedWindow("Camera 6D Poses (Auto-Refresh)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera 6D Poses (Auto-Refresh)", CANVAS_SIZE[0], CANVAS_SIZE[1])
    cv2.setMouseCallback("Camera 6D Poses (Auto-Refresh)", mouse_callback)

    print("\n📌 交互操作说明：")
    print("1. 按键 W/S → 绕Y轴旋转（左右视角）")
    print("2. 按键 A/D → 绕Z轴旋转（翻滚视角）")
    print("3. 按键 Q/E → 绕X轴旋转（上下视角）")
    print("4. 鼠标滚轮 → 缩放视图")
    print("5. 按键 'r' → 重置视角")
    print("6. 关闭窗口 → 退出程序")
    print(f"7. 自动刷新：每隔{REFRESH_INTERVAL}秒读取{POSE_FILE}")

    while True:
        # =========================
        # 新增：定时刷新文件（非阻塞）
        # =========================
        current_time = time.time()
        if current_time - last_read_time >= REFRESH_INTERVAL:
            translations, rotations = read_camera_poses(POSE_FILE)  # 重新读取
            last_read_time = current_time  # 更新上次读取时间
        
        # 初始化画布（白色背景）
        canvas = np.ones((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), dtype=np.uint8) * 255
        
        # =========================
        # 绘制世界坐标系（原点+坐标轴）
        # =========================
        world_origin_3d = np.array([0, 0, 0])  # 世界原点(0,0,0)
        world_x_end_3d = world_origin_3d + np.array([AXIS_LENGTH, 0, 0])  # x右
        world_y_end_3d = world_origin_3d + np.array([0, AXIS_LENGTH, 0])  # y下
        world_z_end_3d = world_origin_3d + np.array([0, 0, AXIS_LENGTH])  # z轴由右手定则（x×y）确定
        
        world_all_3d_pts = np.array([world_origin_3d, world_x_end_3d, world_y_end_3d, world_z_end_3d])
        world_all_2d_pts = project_3d_to_2d(
            world_all_3d_pts, VIEW_PITCH, VIEW_YAW, VIEW_ROLL, VIEW_SCALE, VIEW_OFFSET_X, VIEW_OFFSET_Y
        )
        world_origin_2d = world_all_2d_pts[0]
        world_x_end_2d = world_all_2d_pts[1]
        world_y_end_2d = world_all_2d_pts[2]
        world_z_end_2d = world_all_2d_pts[3]
        
        # 绘制世界坐标轴（粗线）
        cv2.line(canvas, world_origin_2d, world_x_end_2d, WORLD_AXIS_COLOR_X, WORLD_AXIS_WIDTH)
        cv2.line(canvas, world_origin_2d, world_y_end_2d, WORLD_AXIS_COLOR_Y, WORLD_AXIS_WIDTH)
        cv2.line(canvas, world_origin_2d, world_z_end_2d, WORLD_AXIS_COLOR_Z, WORLD_AXIS_WIDTH)
        # 标注世界原点和坐标轴方向
        cv2.putText(canvas, "World Origin (0,0,0)", (world_origin_2d[0]+5, world_origin_2d[1]-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_COLOR, 2)
        cv2.putText(canvas, "X (Right)", (world_x_end_2d[0]+5, world_x_end_2d[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WORLD_AXIS_COLOR_X, 1)
        cv2.putText(canvas, "Y (Down)", (world_y_end_2d[0]+5, world_y_end_2d[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WORLD_AXIS_COLOR_Y, 1)
        cv2.putText(canvas, "Z (Out)", (world_z_end_2d[0]+5, world_z_end_2d[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WORLD_AXIS_COLOR_Z, 1)
        
        # =========================
        # 绘制相机位姿（线宽2）
        # =========================
        for i, (t, R) in enumerate(zip(translations, rotations)):
            origin_3d = t
            # 相机坐标轴端点（右手坐标系）
            x_end_3d = origin_3d + R[:, 0] * AXIS_LENGTH  # x轴（红）
            y_end_3d = origin_3d + R[:, 1] * AXIS_LENGTH  # y轴（绿）
            z_end_3d = origin_3d + R[:, 2] * AXIS_LENGTH  # z轴（蓝）

            # 3D→2D投影（含Roll旋转）
            all_3d_pts = np.array([origin_3d, x_end_3d, y_end_3d, z_end_3d])
            all_2d_pts = project_3d_to_2d(
                all_3d_pts, VIEW_PITCH, VIEW_YAW, VIEW_ROLL, VIEW_SCALE, VIEW_OFFSET_X, VIEW_OFFSET_Y
            )
            origin_2d = all_2d_pts[0]
            x_end_2d = all_2d_pts[1]
            y_end_2d = all_2d_pts[2]
            z_end_2d = all_2d_pts[3]

            # 绘制相机坐标轴（线宽2）
            cv2.line(canvas, origin_2d, x_end_2d, CAMERA_AXIS_COLOR_X, CAMERA_AXIS_WIDTH)
            cv2.line(canvas, origin_2d, y_end_2d, CAMERA_AXIS_COLOR_Y, CAMERA_AXIS_WIDTH)
            cv2.line(canvas, origin_2d, z_end_2d, CAMERA_AXIS_COLOR_Z, CAMERA_AXIS_WIDTH)
            # 标注相机位姿序号
            cv2.putText(canvas, f"Cam {i+1}", (origin_2d[0]+5, origin_2d[1]-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

        # =========================
        # 绘制提示文字（新增自动刷新说明）
        # =========================
        hint_text = [
            f"View: Pitch(X)={VIEW_PITCH:.1f}° Yaw(Y)={VIEW_YAW:.1f}° Roll(Z)={VIEW_ROLL:.1f}° Scale={VIEW_SCALE:.0f}",
            "W/S: Y-axis | A/D: Z-axis | Q/E: X-axis | Wheel: Zoom | 'r': Reset | Close Window: Quit",
            f"Coordinate: X→Right (Red) | Y→Down (Green) | Z→Out (Blue) (Right-hand) | Auto-refresh: {REFRESH_INTERVAL}s"
        ]
        for i, text in enumerate(hint_text):
            cv2.putText(canvas, text, (20, 30+i*30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

        # 显示画布
        cv2.imshow("Camera 6D Poses (Auto-Refresh)", canvas)

        # =========================
        # 按键处理
        # =========================
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            # 重置视角（恢复到初始x右、y下的视角）
            VIEW_PITCH = 0
            VIEW_YAW = 0
            VIEW_ROLL = 0
            VIEW_SCALE = 500
        # WASDQE控制视角（大小写兼容，无冲突）
        elif key == ord('w') or key == ord('W'):
            VIEW_YAW += ROTATE_STEP  # 绕Y轴正方向
        elif key == ord('s') or key == ord('S'):
            VIEW_YAW -= ROTATE_STEP  # 绕Y轴负方向
        elif key == ord('a') or key == ord('A'):
            VIEW_ROLL += ROTATE_STEP  # 绕Z轴正方向
        elif key == ord('d') or key == ord('D'):
            VIEW_ROLL -= ROTATE_STEP  # 绕Z轴负方向
        elif key == ord('q') or key == ord('Q'):
            VIEW_PITCH += ROTATE_STEP  # 绕X轴正方向
        elif key == ord('e') or key == ord('E'):
            VIEW_PITCH -= ROTATE_STEP  # 绕X轴负方向
        # 关闭窗口触发退出
        elif cv2.getWindowProperty("Camera 6D Poses (Auto-Refresh)", cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()

# =========================
# 主程序（适配新增的自动刷新逻辑）
# =========================
if __name__ == "__main__":
    print("📌 开始解析camera_poses.txt并启动OpenCV交互界面（带自动刷新）...")
    print(f"📌 自动刷新间隔：{REFRESH_INTERVAL}秒 | 坐标系：右手坐标系 | X→右(红) | Y→下(绿) | Z→外(蓝)")
    draw_interactive_poses()  # 不再传入参数，改为内部定时读取

