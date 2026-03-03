import cv2
import numpy as np
import sys
import argparse
import traceback
import os

# ========== 核心优化：ARM64/4K专属加速 ==========
cv2.setNumThreads(1)  # 禁用多线程，避免资源竞争
cv2.setUseOptimized(True)  # 启用NEON硬件加速
# =============================================================================

# =========================
# 全局配置
# =========================
parser = argparse.ArgumentParser(description='棋盘格位姿估计（双文件同步保存：相机↔标定板）')
parser.add_argument('--device', type=int, default=8, help='摄像头设备号，默认8')
parser.add_argument('--board-rows', type=int, default=8, help='标定板内角点行数')
parser.add_argument('--board-cols', type=int, default=11, help='标定板内角点列数')
parser.add_argument('--square-size', type=float, default=0.025, help='标定板方格尺寸（米），默认0.025m=25mm')
args = parser.parse_args()

# 摄像头参数（4K，无翻转）
DEVICE_ID = args.device
CAP_WIDTH = 3840  # 4K宽度
CAP_HEIGHT = 2160 # 4K高度
DETECT_SCALE = 1  # 检测降采样比例（4K→1080P，算力降4倍）
DETECT_SKIP_FRAME = 10  # 跳帧检测（0=逐帧，1=每2帧检测一次）

# 标定板参数
BOARD_ROWS = args.board_rows    
BOARD_COLS = args.board_cols    
SQUARE_SIZE = args.square_size  

# 相机内参
CAMERA_MATRIX = np.array([[1431.57, 0, 1895.05],
                          [0, 1431.44, 1240.63],
                          [0, 0, 1]], dtype=np.float64)
DIST_COEFFS = np.array([0.0317516, -0.0439382, 0.000175037, 0.000304814, 0.00985101], dtype=np.float64)

# 可视化参数（无翻转，绘制对齐）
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
COLOR_CORNER = (0, 255, 0)    # 普通角点：绿色
COLOR_BOARD = (255, 0, 0)     # 棋盘格轮廓：蓝色
COLOR_AXIS_X = (0, 0, 255)    # 三维X轴：红色
COLOR_AXIS_Y = (0, 255, 0)    # 三维Y轴：绿色
COLOR_AXIS_Z = (255, 0, 0)    # 三维Z轴：蓝色
COLOR_TEXT = (255, 255, 255)  # 普通文字：白色
COLOR_TOP_LEFT = (0, 0, 255)  # 左上：红色（原点）
COLOR_TOP_RIGHT = (255, 255, 0)   # 右上：青色
COLOR_BOTTOM_LEFT = (0, 255, 255) # 左下：黄色
COLOR_BOTTOM_RIGHT = (255, 0, 255)# 右下：品红
COLOR_CORNER_TEXT = (0, 0, 0)     # 四个角标注文字：黑色
COLOR_BOARD_X = (255, 255, 255)   # 棋盘格X轴：白色
COLOR_BOARD_Y = (128, 128, 128)   # 棋盘格Y轴：灰色
COLOR_BOARD_AXIS_TEXT = (0, 0, 0) # 棋盘格轴文字：黑色

# 缓存（仅保留位姿检测相关）
board_obj_pts = None  
detect_frame_count = 0
last_pose = (None, None, None, None, None, None, None)  # (corners, T_c2b, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam)

# 位姿保存相关全局变量（双文件同步）
first_save = True  # 标记本次启动第一次按s键（共用，保证双文件同步）
saved_poses_count = 0  # 已保存位姿计数（双文件共用）

# =========================
# 核心工具函数（新增：计算标定板→相机位姿）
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
    sy = np.sqrt(R_mat[0,0]**2 + R_mat[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R_mat[2,1], R_mat[2,2])
        y = np.arctan2(-R_mat[2,0], sy)
        z = np.arctan2(R_mat[1,0], R_mat[0,0])
    else:
        x = np.arctan2(-R_mat[1,2], R_mat[1,1])
        y = np.arctan2(-R_mat[2,0], sy)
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
    # 求齐次矩阵的逆，得到标定板→相机的齐次矩阵
    T_b2c = inverse_homogeneous(T_c2b)
    # 提取旋转矩阵和平移向量
    R_b2c, t_b2c = homogeneous_to_pose(T_b2c)
    # 转换为XYZ欧拉角
    euler_b2c = euler_from_rotmat(R_b2c)
    return t_b2c, euler_b2c

# =========================
# 棋盘格检测（保留4K优化）
# =========================
def detect_chessboard_optimized(frame):
    global board_obj_pts, detect_frame_count, last_pose
    if board_obj_pts is None:
        board_obj_pts = create_board_obj_pts(BOARD_ROWS, BOARD_COLS, SQUARE_SIZE)
    
    # 跳帧检测优化
    detect_frame_count += 1
    if detect_frame_count % (DETECT_SKIP_FRAME + 1) != 0:
        return last_pose
    
    # 4K→1080P降采样
    h, w = frame.shape[:2]
    detect_w = int(w * DETECT_SCALE)
    detect_h = int(h * DETECT_SCALE)
    frame_small = cv2.resize(frame, (detect_w, detect_h), interpolation=cv2.INTER_NEAREST)
    
    # 灰度转换预处理
    gray_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    
    # 棋盘格角点检测
    ret, corners_small = cv2.findChessboardCorners(
        gray_small, (BOARD_COLS, BOARD_ROWS),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
    )

    # 无标定板时返回缓存结果
    if not ret:
        return last_pose

    # 亚像素优化+还原4K分辨率
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.01)
    corners_small_subpix = cv2.cornerSubPix(gray_small, corners_small, (3, 3), (-1, -1), criteria)
    corners_4k = corners_small_subpix * (w/detect_w, h/detect_h)

    # 位姿解算（board→camera）
    success, rvec_board2cam, tvec_board2cam = cv2.solvePnP(
        board_obj_pts, corners_4k, CAMERA_MATRIX, DIST_COEFFS,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return last_pose

    # 更新位姿缓存（相机→标定板）
    R_c2b, t_c2b = board2camera_to_camera2board(rvec_board2cam, tvec_board2cam)
    euler_c2b = euler_from_rotmat(R_c2b)
    T_c2b = pose_to_homogeneous(R_c2b, t_c2b)
    last_pose = (corners_4k, T_c2b, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam)
    
    return last_pose

# =========================
# 可视化（保留相机→标定板实时显示）
# =========================
def draw_chessboard_info_optimized(frame, corners, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam):
    vis_frame = frame.copy()

    # 检测到有效标定板时绘制细节
    if corners is not None and t_c2b is not None and R_c2b is not None and rvec_board2cam is not None:
        target_corner_count = BOARD_ROWS * BOARD_COLS
        if len(corners) != target_corner_count:
            return vis_frame
        
        # 格式适配+绘制棋盘格轮廓
        corners_3d = corners.reshape(-1, 1, 2).astype(np.float32)
        try:
            cv2.drawChessboardCorners(
                vis_frame, 
                (BOARD_COLS, BOARD_ROWS),
                corners_3d,
                True
            )
        except Exception as e:
            print(f"⚠️  绘制棋盘格轮廓失败: {e}")
        
        # 绘制所有内角点
        corners_int = corners.reshape(-1, 2).astype(int)
        for (x, y) in corners_int:
            cv2.circle(vis_frame, (x, y), CORNER_CIRCLE_RADIUS, COLOR_CORNER, -1)
        
        # 标注四个角点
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
        
        cv2.putText(vis_frame, "LT", (tl_x + 15, tl_y + 10), FONT, FONT_SCALE_SMALL, 
                    COLOR_CORNER_TEXT, LINE_THICKNESS)
        cv2.putText(vis_frame, "RT", (tr_x - 40, tr_y + 10), FONT, FONT_SCALE_SMALL, 
                    COLOR_CORNER_TEXT, LINE_THICKNESS)
        cv2.putText(vis_frame, "LD", (bl_x + 15, bl_y - 10), FONT, FONT_SCALE_SMALL, 
                    COLOR_CORNER_TEXT, LINE_THICKNESS)
        cv2.putText(vis_frame, "RD", (br_x - 40, br_y - 10), FONT, FONT_SCALE_SMALL, 
                    COLOR_CORNER_TEXT, LINE_THICKNESS)
        
        # 绘制棋盘格平面XY轴
        board_x_end = np.array([BOARD_AXIS_LENGTH, 0, 0], dtype=np.float64)
        board_y_end = np.array([0, BOARD_AXIS_LENGTH, 0], dtype=np.float64)
        
        img_x_end, _ = cv2.projectPoints(
            board_x_end.reshape(1, 3), 
            rvec_board2cam,
            tvec_board2cam,
            CAMERA_MATRIX, 
            DIST_COEFFS
        )
        img_x_end = tuple(img_x_end.reshape(-1, 2).astype(int)[0])
        
        img_y_end, _ = cv2.projectPoints(
            board_y_end.reshape(1, 3), 
            rvec_board2cam,
            tvec_board2cam,
            CAMERA_MATRIX, 
            DIST_COEFFS
        )
        img_y_end = tuple(img_y_end.reshape(-1, 2).astype(int)[0])
        
        cv2.line(vis_frame, (tl_x, tl_y), img_x_end, COLOR_BOARD_X, BOARD_AXIS_LINE_THICKNESS)
        cv2.putText(vis_frame, "X", (img_x_end[0]+10, img_x_end[1]+5), 
                    FONT, FONT_SCALE_SMALL, COLOR_BOARD_AXIS_TEXT, LINE_THICKNESS)
        
        cv2.line(vis_frame, (tl_x, tl_y), img_y_end, COLOR_BOARD_Y, BOARD_AXIS_LINE_THICKNESS)
        cv2.putText(vis_frame, "Y", (img_y_end[0]+10, img_y_end[1]+5), 
                    FONT, FONT_SCALE_SMALL, COLOR_BOARD_AXIS_TEXT, LINE_THICKNESS)

    # 绘制位姿和操作提示文字（明确双文件同步）
    info_text = []
    if t_c2b is not None and euler_c2b is not None:
        info_text.append(f"相机→标定板 位姿 (米/度)")
        info_text.append(f"X:{t_c2b[0]:.4f} Y:{t_c2b[1]:.4f} Z:{t_c2b[2]:.4f}")
        info_text.append(f"RX:{euler_c2b[0]:.2f} RY:{euler_c2b[1]:.2f} RZ:{euler_c2b[2]:.2f}")
    else:
        info_text.append("未检测到标定板")
    # 提示双文件同步保存/清空
    info_text.append(f"已保存:{saved_poses_count} | s=同步保存双文件 | c=同步清空双文件 | q=退出")

    # 文字绘制
    y0 = 30
    dy = 35
    for i, txt in enumerate(info_text):
        y = y0 + i * dy
        cv2.putText(vis_frame, txt, (20, y), FONT, FONT_SCALE_MID, COLOR_TEXT, LINE_THICKNESS)

    return vis_frame

# =========================
# 双文件同步保存与清空（核心修改）
# =========================
def save_double_pose_files(T_c2b, t_c2b, euler_c2b):
    """
    同步保存两个文件：
    1. camera_poses.txt：相机→标定板位姿
    2. board_pose.txt：标定板→相机位姿
    """
    global first_save, saved_poses_count
    # 步骤1：获取标定板→相机的位姿（从相机→标定板齐次矩阵求逆）
    t_b2c, euler_b2c = get_board2camera_pose(T_c2b)
    
    # 步骤2：定义两个文件的保存格式（x y z rx ry rz，高精度）
    camera_pose_line = f"{t_c2b[0]:.6f} {t_c2b[1]:.6f} {t_c2b[2]:.6f} {euler_c2b[0]:.4f} {euler_c2b[1]:.4f} {euler_c2b[2]:.4f}\n"
    board_pose_line = f"{t_b2c[0]:.6f} {t_b2c[1]:.6f} {t_b2c[2]:.6f} {euler_b2c[0]:.4f} {euler_b2c[1]:.4f} {euler_b2c[2]:.4f}\n"
    
    # 步骤3：确定文件打开模式（首次w=清空/新建，后续a=追加）
    mode = 'w' if first_save else 'a'
    
    # 步骤4：同步写入两个文件
    try:
        # 写入相机→标定板：camera_poses.txt
        with open("camera_poses.txt", mode, encoding='utf-8') as f_cam:
            f_cam.write(camera_pose_line)
        # 写入标定板→相机：board_pose.txt
        with open("board_pose.txt", mode, encoding='utf-8') as f_board:
            f_board.write(board_pose_line)
        
        # 步骤5：更新状态和计数，打印提示
        if first_save:
            first_save = False
            print(f"✅ 首次保存，创建/清空：camera_poses.txt、board_pose.txt")
        else:
            print(f"✅ 追加保存到：camera_poses.txt、board_pose.txt")
        saved_poses_count += 1
        
        # 步骤6：打印详细保存信息（区分两个位姿）
        print(f"📌 相机→标定板：X={t_c2b[0]:.4f} Y={t_c2b[1]:.4f} Z={t_c2b[2]:.4f} RX={euler_c2b[0]:.2f} RY={euler_c2b[1]:.2f} RZ={euler_c2b[2]:.2f}")
        print(f"📌 标定板→相机：X={t_b2c[0]:.4f} Y={t_b2c[1]:.4f} Z={t_b2c[2]:.4f} RX={euler_b2c[0]:.2f} RY={euler_b2c[1]:.2f} RZ={euler_b2c[2]:.2f}")
    except Exception as e:
        print(f"⚠️  保存文件失败：{str(e)}")

def clear_double_pose_files():
    """同步清空两个文件：camera_poses.txt、board_pose.txt，重置保存状态"""
    global saved_poses_count, first_save
    try:
        # 同步清空两个文件（即使不存在也新建空文件）
        with open("camera_poses.txt", 'w', encoding='utf-8') as f_cam:
            f_cam.write("")
        with open("board_pose.txt", 'w', encoding='utf-8') as f_board:
            f_board.write("")
        
        # 重置全局变量（保证后续首次保存正常）
        saved_poses_count = 0
        first_save = True
        print(f"✅ 已同步清空：camera_poses.txt、board_pose.txt，保存状态已重置")
    except Exception as e:
        print(f"⚠️  清空文件失败：{str(e)}")

# =========================
# 主函数（双文件同步操作）
# =========================
def main():
    # 初始化4K摄像头
    cap = cv2.VideoCapture(DEVICE_ID, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 {DEVICE_ID}")
        return
    
    # 4K参数配置
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 消除帧堆积
    
    # 打印初始化信息（明确双文件功能）
    fourcc_str = "".join([chr((int(cap.get(cv2.CAP_PROP_FOURCC)) >> 8*i) & 0xFF) for i in range(4)])
    print("🔍 摄像头初始化成功（4K，无翻转）！")
    print(f"📌 编码: {fourcc_str} | 分辨率: {CAP_WIDTH}x{CAP_HEIGHT} | 帧率: 30fps")
    print(f"📌 标定板: {BOARD_ROWS}行 x {BOARD_COLS}列 | 方格: {SQUARE_SIZE}m")
    print("\n📢 操作说明:")
    print("   q/ESC: 退出")
    print("   s: 同步保存位姿到 camera_poses.txt 和 board_pose.txt")
    print("   c: 同步清空 camera_poses.txt 和 board_pose.txt")

    # 创建显示窗口
    cv2.namedWindow("棋盘格位姿估计（双文件同步版）", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("棋盘格位姿估计（双文件同步版）", 1920, 1080)

    while True:
        # 非阻塞拉流
        ret_grab = cap.grab()
        if not ret_grab:
            print("⚠️  抓取帧失败")
            continue
        ret_retrieve, frame = cap.retrieve()
        if not ret_retrieve:
            print("⚠️  解码帧失败")
            break
        
        # 棋盘格检测
        corners, T_c2b, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam = detect_chessboard_optimized(frame)
        
        # 绘制可视化结果
        vis_frame = draw_chessboard_info_optimized(frame, corners, t_c2b, euler_c2b, R_c2b, rvec_board2cam, tvec_board2cam)
        cv2.imshow("棋盘格位姿估计（双文件同步版）", vis_frame)

        # 按键交互（双文件同步操作）
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n📤 退出程序")
            break
        elif key == ord('s'):
            # 按s同步保存两个文件（未检测到标定板则提示）
            if t_c2b is None or euler_c2b is None or T_c2b is None:
                print("⚠️  未检测到标定板，无法保存位姿")
            else:
                save_double_pose_files(T_c2b, t_c2b, euler_c2b)
        elif key == ord('c'):
            # 按c同步清空两个文件
            clear_double_pose_files()

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("✅ 资源释放完成")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 程序异常: {type(e).__name__} - {str(e)}")
        traceback.print_exc()
        sys.exit(1)

