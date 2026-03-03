import os
import sys

# ========== 环境变量设置（必须在最开头，import jkrc之前）==========
SDK_PATH = '/home/nvidia/Downloads/HD/jaka-python-sdk'

# 设置 LD_LIBRARY_PATH（动态库路径）
ld_path = os.environ.get('LD_LIBRARY_PATH', '')
if SDK_PATH not in ld_path:
    os.environ['LD_LIBRARY_PATH'] = SDK_PATH + ':' + ld_path
    # 重新启动当前脚本，使新环境变量生效
    os.execv(sys.executable, [sys.executable] + sys.argv)

# 设置 PYTHONPATH（Python模块路径）
if SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)
# =============================================================================

import cv2
import numpy as np
import argparse
import traceback
import jkrc

# ========== 核心优化：ARM64/4K专属加速 ==========
cv2.setNumThreads(1)          # 禁用多线程，避免资源竞争
cv2.setUseOptimized(True)     # 启用NEON硬件加速
# =============================================================================

# =========================
# 全局配置
# =========================
parser = argparse.ArgumentParser(description='手眼标定数据采集（标定板位姿 + 机械臂位姿）')

# 摄像头输入改为 RTSP（保留device参数但不再使用，避免你命令行脚本报错）
parser.add_argument('--device', type=int, default=8, help='（已不使用）本地摄像头设备号，默认8')
parser.add_argument('--rtsp', type=str, default='rtsp://admin:@192.168.1.10:554/stream1', help='RTSP地址')
parser.add_argument('--save-dir', type=str, default='/home/nvidia/Downloads/HD/images', help='按s保存图片的目录')

parser.add_argument('--board-rows', type=int, default=8, help='标定板内角点行数')
parser.add_argument('--board-cols', type=int, default=11, help='标定板内角点列数')
parser.add_argument('--square-size', type=float, default=0.025, help='标定板方格尺寸（米），默认0.025m=25mm')
parser.add_argument('--robot-ip', type=str, default='192.168.1.106', help='机械臂IP地址')

args = parser.parse_args()

# RTSP 输入
RTSP_URL = args.rtsp
SAVE_DIR = args.save_dir

# 检测相关
DETECT_SCALE = 1              # 检测降采样比例（你原来写1=不降采样；如需降采样可改0.5等）
DETECT_SKIP_FRAME = 10        # 跳帧检测（0=逐帧，1=每2帧检测一次）

# 标定板参数
BOARD_ROWS = args.board_rows
BOARD_COLS = args.board_cols
SQUARE_SIZE = args.square_size

# 机械臂参数
ROBOT_IP = args.robot_ip

# 相机内参
CAMERA_MATRIX = np.array([[1320.71, 0, 1558.95],
                          [0, 1174.18, 1008.01],
                          [0, 0, 1]], dtype=np.float64)
DIST_COEFFS = np.array([-0.00801857, -0.0341903, 0.000328345, 0.000181473, 0.0105042], dtype=np.float64)

# 可视化参数
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_MID = 1.0
FONT_SCALE_SMALL = 0.8
LINE_THICKNESS = 2
CORNER_CIRCLE_RADIUS = 4
CORNER_CIRCLE_RADIUS_BIG = 8
AXIS_LENGTH = 0.1
BOARD_AXIS_LENGTH = SQUARE_SIZE * 5
BOARD_AXIS_LINE_THICKNESS = 3

# 绘制颜色定义（BGR）
COLOR_CORNER = (0, 255, 0)
COLOR_BOARD = (255, 0, 0)
COLOR_AXIS_X = (0, 0, 255)
COLOR_AXIS_Y = (0, 255, 0)
COLOR_AXIS_Z = (255, 0, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_TOP_LEFT = (0, 0, 255)
COLOR_TOP_RIGHT = (255, 255, 0)
COLOR_BOTTOM_LEFT = (0, 255, 255)
COLOR_BOTTOM_RIGHT = (255, 0, 255)
COLOR_CORNER_TEXT = (0, 0, 0)
COLOR_BOARD_X = (255, 255, 255)
COLOR_BOARD_Y = (128, 128, 128)
COLOR_BOARD_AXIS_TEXT = (0, 0, 0)
COLOR_ROBOT = (0, 255, 255)

# 缓存（仅保留位姿检测相关）
board_obj_pts = None
detect_frame_count = 0
last_pose = (None, None, None, None, None, None, None)  # (corners, T_c2b, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam)

# 位姿保存相关全局变量（双文件同步）
first_save = True
saved_poses_count = 0

# RTSP截图保存计数
saved_images_count = 0

# 机械臂全局对象
robot = None
robot_connected = False

# =========================
# 核心工具函数
# =========================
def create_board_obj_pts(rows, cols, square_size):
    """生成标定板3D坐标（仅生成一次）"""
    obj_pts = np.zeros((rows * cols, 3), np.float64)
    obj_pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return obj_pts

def pose_to_homogeneous(R_mat, t_vec):
    """旋转矩阵(3x3) + 平移向量(3,) → 4x4齐次位姿矩阵"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_mat
    T[:3, 3] = t_vec.flatten()
    return T

def homogeneous_to_pose(T_homo):
    """4x4齐次矩阵 → 旋转矩阵(3x3) + 平移向量(3,)"""
    R_mat = T_homo[:3, :3]
    t_vec = T_homo[:3, 3]
    return R_mat, t_vec

def inverse_homogeneous(T_homo):
    """计算刚体变换齐次矩阵的逆（比np.linalg.inv更快稳定）"""
    R = T_homo[:3, :3]
    t = T_homo[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -np.dot(R.T, t)
    return T_inv

def euler_from_rotmat(R_mat):
    """旋转矩阵 → 欧拉角（XYZ顺序，角度制，-180~180）"""
    sy = np.sqrt(R_mat[0, 0] ** 2 + R_mat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R_mat[2, 1], R_mat[2, 2])
        y = np.arctan2(-R_mat[2, 0], sy)
        z = np.arctan2(R_mat[1, 0], R_mat[0, 0])
    else:
        x = np.arctan2(-R_mat[1, 2], R_mat[1, 1])
        y = np.arctan2(-R_mat[2, 0], sy)
        z = 0
    euler = np.array([x, y, z]) * 180 / np.pi
    for i in range(3):
        if euler[i] > 180:
            euler[i] -= 360
        elif euler[i] < -180:
            euler[i] += 360
    return euler

def board2camera_to_camera2board(rvec_board2cam, tvec_board2cam):
    """board→camera 转换为 camera→board（返回旋转矩阵+平移向量）"""
    R_board2cam, _ = cv2.Rodrigues(rvec_board2cam)
    R_c2b = R_board2cam.T
    t_c2b = -np.dot(R_c2b, tvec_board2cam.flatten())
    return R_c2b, t_c2b

def get_board2camera_pose(T_c2b):
    """从相机→标定板齐次矩阵，计算标定板→相机的位姿（平移+XYZ欧拉角）"""
    T_b2c = inverse_homogeneous(T_c2b)
    R_b2c, t_b2c = homogeneous_to_pose(T_b2c)
    euler_b2c = euler_from_rotmat(R_b2c)
    return t_b2c, euler_b2c

# =========================
# 机械臂相关函数
# =========================
def connect_robot():
    """连接机械臂"""
    global robot, robot_connected
    try:
        robot = jkrc.RC(ROBOT_IP)
        ret = robot.login()
        if ret[0] == 0:
            robot_connected = True
            print(f"✅ 机械臂连接成功: {ROBOT_IP}")
            return True
        else:
            robot_connected = False
            print(f"⚠️  机械臂登录失败，错误码: {ret}")
            return False
    except Exception as e:
        robot_connected = False
        print(f"⚠️  机械臂连接异常: {str(e)}")
        return False

def disconnect_robot():
    """断开机械臂连接"""
    global robot, robot_connected
    if robot is not None:
        try:
            robot.logout()
            print("✅ 机械臂已断开连接")
        except:
            pass
    robot_connected = False

def get_robot_tcp_pose():
    """
    获取机械臂末端位姿
    返回: (x, y, z, rx, ry, rz) 单位：米、度
          如果获取失败返回 None
    """
    global robot, robot_connected
    if not robot_connected or robot is None:
        return None

    try:
        ret = robot.get_tcp_position()
        if ret[0] == 0:
            tcp_data = ret[1]
            x = tcp_data[0] / 1000.0
            y = tcp_data[1] / 1000.0
            z = tcp_data[2] / 1000.0
            rx = np.degrees(tcp_data[3])
            ry = np.degrees(tcp_data[4])
            rz = np.degrees(tcp_data[5])
            return (x, y, z, rx, ry, rz)
        else:
            print(f"⚠️  获取机械臂位姿失败，错误码: {ret[0]}")
            return None
    except Exception as e:
        print(f"⚠️  获取机械臂位姿异常: {str(e)}")
        return None

# =========================
# 棋盘格检测（保留优化）
# =========================
def detect_chessboard_optimized(frame):
    global board_obj_pts, detect_frame_count, last_pose
    if board_obj_pts is None:
        board_obj_pts = create_board_obj_pts(BOARD_ROWS, BOARD_COLS, SQUARE_SIZE)

    detect_frame_count += 1
    if detect_frame_count % (DETECT_SKIP_FRAME + 1) != 0:
        return last_pose

    h, w = frame.shape[:2]
    detect_w = max(1, int(w * DETECT_SCALE))
    detect_h = max(1, int(h * DETECT_SCALE))
    frame_small = cv2.resize(frame, (detect_w, detect_h), interpolation=cv2.INTER_NEAREST)

    gray_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)

    ret, corners_small = cv2.findChessboardCorners(
        gray_small, (BOARD_COLS, BOARD_ROWS),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
    )

    if not ret:
        return last_pose

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.01)
    corners_small_subpix = cv2.cornerSubPix(gray_small, corners_small, (3, 3), (-1, -1), criteria)

    scale_x = w / float(detect_w)
    scale_y = h / float(detect_h)
    corners_4k = corners_small_subpix * (scale_x, scale_y)

    success, rvec_board2cam, tvec_board2cam = cv2.solvePnP(
        board_obj_pts, corners_4k, CAMERA_MATRIX, DIST_COEFFS,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return last_pose

    R_c2b, t_c2b = board2camera_to_camera2board(rvec_board2cam, tvec_board2cam)
    euler_c2b = euler_from_rotmat(R_c2b)
    T_c2b = pose_to_homogeneous(R_c2b, t_c2b)

    last_pose = (corners_4k, T_c2b, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam)
    return last_pose

# =========================
# 可视化
# =========================
def draw_chessboard_info_optimized(frame, corners, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam, robot_pose):
    global saved_poses_count, saved_images_count

    vis_frame = frame.copy()

    if corners is not None and t_c2b is not None and R_c2b is not None and rvec_board2cam is not None:
        target_corner_count = BOARD_ROWS * BOARD_COLS
        if len(corners) == target_corner_count:
            corners_3d = corners.reshape(-1, 1, 2).astype(np.float32)
            try:
                cv2.drawChessboardCorners(vis_frame, (BOARD_COLS, BOARD_ROWS), corners_3d, True)
            except Exception as e:
                print(f"⚠️  绘制棋盘格轮廓失败: {e}")

            corners_int = corners.reshape(-1, 2).astype(int)
            for (x, y) in corners_int:
                cv2.circle(vis_frame, (x, y), CORNER_CIRCLE_RADIUS, COLOR_CORNER, -1)

            idx_top_left = 0
            idx_top_right = BOARD_COLS - 1
            idx_bottom_left = (BOARD_ROWS - 1) * BOARD_COLS
            idx_bottom_right = BOARD_ROWS * BOARD_COLS - 1

            tl_x, tl_y = corners_int[idx_top_left]
            tr_x, tr_y = corners_int[idx_top_right]
            bl_x, bl_y = corners_int[idx_bottom_left]
            br_x, br_y = corners_int[idx_bottom_right]

            cv2.circle(vis_frame, (tl_x, tl_y), CORNER_CIRCLE_RADIUS_BIG, COLOR_TOP_LEFT, -1)
            cv2.circle(vis_frame, (tr_x, tr_y), CORNER_CIRCLE_RADIUS_BIG, COLOR_TOP_RIGHT, -1)
            cv2.circle(vis_frame, (bl_x, bl_y), CORNER_CIRCLE_RADIUS_BIG, COLOR_BOTTOM_LEFT, -1)
            cv2.circle(vis_frame, (br_x, br_y), CORNER_CIRCLE_RADIUS_BIG, COLOR_BOTTOM_RIGHT, -1)

            cv2.putText(vis_frame, "LT", (tl_x + 15, tl_y + 10), FONT, FONT_SCALE_SMALL, COLOR_CORNER_TEXT, LINE_THICKNESS)
            cv2.putText(vis_frame, "RT", (tr_x - 40, tr_y + 10), FONT, FONT_SCALE_SMALL, COLOR_CORNER_TEXT, LINE_THICKNESS)
            cv2.putText(vis_frame, "LD", (bl_x + 15, bl_y - 10), FONT, FONT_SCALE_SMALL, COLOR_CORNER_TEXT, LINE_THICKNESS)
            cv2.putText(vis_frame, "RD", (br_x - 40, br_y - 10), FONT, FONT_SCALE_SMALL, COLOR_CORNER_TEXT, LINE_THICKNESS)

            board_x_end = np.array([BOARD_AXIS_LENGTH, 0, 0], dtype=np.float64)
            board_y_end = np.array([0, BOARD_AXIS_LENGTH, 0], dtype=np.float64)

            img_x_end, _ = cv2.projectPoints(board_x_end.reshape(1, 3), rvec_board2cam, tvec_board2cam, CAMERA_MATRIX, DIST_COEFFS)
            img_y_end, _ = cv2.projectPoints(board_y_end.reshape(1, 3), rvec_board2cam, tvec_board2cam, CAMERA_MATRIX, DIST_COEFFS)

            img_x_end = tuple(img_x_end.reshape(-1, 2).astype(int)[0])
            img_y_end = tuple(img_y_end.reshape(-1, 2).astype(int)[0])

            cv2.line(vis_frame, (tl_x, tl_y), img_x_end, COLOR_BOARD_X, BOARD_AXIS_LINE_THICKNESS)
            cv2.putText(vis_frame, "X", (img_x_end[0] + 10, img_x_end[1] + 5), FONT, FONT_SCALE_SMALL, COLOR_BOARD_AXIS_TEXT, LINE_THICKNESS)

            cv2.line(vis_frame, (tl_x, tl_y), img_y_end, COLOR_BOARD_Y, BOARD_AXIS_LINE_THICKNESS)
            cv2.putText(vis_frame, "Y", (img_y_end[0] + 10, img_y_end[1] + 5), FONT, FONT_SCALE_SMALL, COLOR_BOARD_AXIS_TEXT, LINE_THICKNESS)

    info_text = []

    if t_c2b is not None and euler_c2b is not None and R_c2b is not None:
        T_c2b_temp = pose_to_homogeneous(R_c2b, t_c2b)
        t_b2c, euler_b2c = get_board2camera_pose(T_c2b_temp)
        info_text.append(f"标定板->相机: X:{t_b2c[0]:.4f} Y:{t_b2c[1]:.4f} Z:{t_b2c[2]:.4f}")
        info_text.append(f"             RX:{euler_b2c[0]:.2f} RY:{euler_b2c[1]:.2f} RZ:{euler_b2c[2]:.2f}")
    else:
        info_text.append("标定板: 未检测到")

    if robot_pose is not None:
        info_text.append(f"机械臂TCP: X:{robot_pose[0]:.4f} Y:{robot_pose[1]:.4f} Z:{robot_pose[2]:.4f}")
        info_text.append(f"           RX:{robot_pose[3]:.2f} RY:{robot_pose[4]:.2f} RZ:{robot_pose[5]:.2f}")
    else:
        info_text.append("机械臂: 未连接或获取失败")

    conn_status = "已连接" if robot_connected else "未连接"
    info_text.append(f"机械臂状态: {conn_status} | 已保存位姿: {saved_poses_count} | 已保存图片: {saved_images_count}")
    info_text.append("s=保存位姿(双文件)+截图 | i=只截图 | c=清空位姿文件 | r=重连机械臂 | q/ESC=退出")

    y0 = 30
    dy = 35
    for i, txt in enumerate(info_text):
        y = y0 + i * dy
        color = COLOR_ROBOT if "机械臂" in txt else COLOR_TEXT
        cv2.putText(vis_frame, txt, (20, y), FONT, FONT_SCALE_MID, color, LINE_THICKNESS)

    return vis_frame

# =========================
# 双文件同步保存与清空
# =========================
def save_double_pose_files(T_c2b, t_c2b, euler_c2b, robot_pose):
    """
    同步保存两个文件：
    1. board_to_cam.txt：标定板→相机位姿
    2. robot_tcp.txt：机械臂末端位姿
    """
    global first_save, saved_poses_count

    t_b2c, euler_b2c = get_board2camera_pose(T_c2b)

    board_pose_line = f"{t_b2c[0]:.6f} {t_b2c[1]:.6f} {t_b2c[2]:.6f} {euler_b2c[0]:.4f} {euler_b2c[1]:.4f} {euler_b2c[2]:.4f}\n"
    robot_pose_line = f"{robot_pose[0]:.6f} {robot_pose[1]:.6f} {robot_pose[2]:.6f} {robot_pose[3]:.4f} {robot_pose[4]:.4f} {robot_pose[5]:.4f}\n"

    mode = 'w' if first_save else 'a'

    try:
        with open("board_to_cam.txt", mode, encoding='utf-8') as f_board:
            f_board.write(board_pose_line)
        with open("robot_tcp.txt", mode, encoding='utf-8') as f_robot:
            f_robot.write(robot_pose_line)

        if first_save:
            first_save = False
            print("✅ 首次保存，创建/清空：board_to_cam.txt、robot_tcp.txt")
        else:
            print("✅ 追加保存到：board_to_cam.txt、robot_tcp.txt")

        saved_poses_count += 1

        print(f"📌 标定板→相机：X={t_b2c[0]:.4f} Y={t_b2c[1]:.4f} Z={t_b2c[2]:.4f} RX={euler_b2c[0]:.2f} RY={euler_b2c[1]:.2f} RZ={euler_b2c[2]:.2f}")
        print(f"📌 机械臂TCP：  X={robot_pose[0]:.4f} Y={robot_pose[1]:.4f} Z={robot_pose[2]:.4f} RX={robot_pose[3]:.2f} RY={robot_pose[4]:.2f} RZ={robot_pose[5]:.2f}")
        print(f"📌 当前已保存 {saved_poses_count} 组数据")
    except Exception as e:
        print(f"⚠️  保存文件失败：{str(e)}")

def clear_double_pose_files():
    """同步清空两个文件：board_to_cam.txt、robot_tcp.txt，重置保存状态"""
    global saved_poses_count, first_save
    try:
        with open("board_to_cam.txt", 'w', encoding='utf-8') as f_board:
            f_board.write("")
        with open("robot_tcp.txt", 'w', encoding='utf-8') as f_robot:
            f_robot.write("")

        saved_poses_count = 0
        first_save = True
        print("✅ 已同步清空：board_to_cam.txt、robot_tcp.txt，保存状态已重置")
    except Exception as e:
        print(f"⚠️  清空文件失败：{str(e)}")

# =========================
# RTSP 截图保存
# =========================
def ensure_save_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        print(f"创建文件夹：{path}")

def save_frame_image(frame):
    """保存当前帧到 SAVE_DIR"""
    global saved_images_count
    ensure_save_dir(SAVE_DIR)
    img_path = os.path.join(SAVE_DIR, f"image_{saved_images_count}.jpg")
    ok = cv2.imwrite(img_path, frame)
    if ok:
        print(f"✅ 成功保存图片：{img_path}")
        saved_images_count += 1
    else:
        print(f"❌ 保存失败：{img_path}（检查路径权限/帧有效性）")

# =========================
# 主函数
# =========================
def main():
    global robot_connected

    # 连接机械臂
    print(f"🤖 正在连接机械臂: {ROBOT_IP}")
    connect_robot()

    # 打开RTSP流
    print(f"📷 打开RTSP：{RTSP_URL}")
    cap = cv2.VideoCapture(RTSP_URL)  # 如需更强兼容可改：cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print("❌ 无法打开RTSP流")
        disconnect_robot()
        return

    # 尝试降低延迟（不同后端不一定生效）
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except:
        pass

    print("✅ 流打开成功，开始读取帧")
    print(f"📌 标定板: {BOARD_ROWS}行 x {BOARD_COLS}列 | 方格: {SQUARE_SIZE}m")
    print("\n📢 操作说明:")
    print("   q/ESC: 退出")
    print("   s: 保存位姿到 board_to_cam.txt 和 robot_tcp.txt，并截图保存到images目录")
    print("   i: 仅截图保存")
    print("   c: 清空保存的位姿文件")
    print("   r: 重新连接机械臂")

    cv2.namedWindow("手眼标定数据采集", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("手眼标定数据采集", 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("⚠️  读取帧失败，退出循环")
            break

        # 棋盘格检测
        corners, T_c2b, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam = detect_chessboard_optimized(frame)

        # 获取机械臂位姿
        robot_pose = get_robot_tcp_pose()

        # 绘制可视化
        vis_frame = draw_chessboard_info_optimized(
            frame, corners, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam, robot_pose
        )
        cv2.imshow("手眼标定数据采集", vis_frame)

        # 按键交互（只调用一次 waitKey）
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            print("\n📤 退出程序")
            break

        elif key == ord('s'):
            # 保存位姿（需要标定板和机械臂都有效）+ 同时截图
            if T_c2b is None or t_c2b is None or euler_c2b is None or R_c2b is None:
                print("⚠️  未检测到标定板，无法保存位姿（但可按 i 仅截图）")
            elif robot_pose is None:
                print("⚠️  无法获取机械臂位姿，无法保存位姿（但可按 i 仅截图）")
            else:
                save_double_pose_files(T_c2b, t_c2b, euler_c2b, robot_pose)
            # 无论位姿是否成功，都保存一张当前画面（你原来RTSP示例的需求）
            save_frame_image(frame)

        elif key == ord('i'):
            # 仅截图
            save_frame_image(frame)

        elif key == ord('c'):
            clear_double_pose_files()

        elif key == ord('r'):
            print("🔄 正在重新连接机械臂...")
            disconnect_robot()
            connect_robot()

    cap.release()
    cv2.destroyAllWindows()
    disconnect_robot()
    print("✅ 资源释放完成")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 程序异常: {type(e).__name__} - {str(e)}")
        traceback.print_exc()
        disconnect_robot()
        sys.exit(1)
