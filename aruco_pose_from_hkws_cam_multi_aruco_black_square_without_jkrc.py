"""
ArUco检测 + 纯黑方块检测（海康威视SDK版·优化版）
优化：黑色方块检测只用OTSU+2个备选阈值(共3次)，不再暴力扫描。
"""

import os
import sys
import platform
import threading
from ctypes import *
import cv2
import numpy as np
import argparse
import traceback
import math
from collections import deque
from datetime import datetime
import shutil

# ========== 海康SDK路径 ==========
currentsystem = platform.system()
if currentsystem == 'Windows':
    sys.path.append(os.getenv('MVCAM_COMMON_RUNENV') + "/Samples/Python/MvImport")
else:
    sys.path.append("./../../../Python/MvImport")
sys.path.append('/opt/MVS/Samples/aarch64/Python/MvImport')
from MvCameraControl_class import *

if sys.version_info[0] < 3:
    input_func = raw_input
else:
    input_func = input

# ========== 核心优化：ARM64/4K专属加速 ==========
cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# =========================
# 参数解析
# =========================
parser = argparse.ArgumentParser(description='ArUco检测（海康威视SDK版）')
parser.add_argument('--no-kalman', action='store_true', help='关闭角点卡尔曼滤波（默认开启）')
parser.add_argument('--debug', action='store_true', help='输出更多调试信息')
parser.add_argument('--debug-blacksq', action='store_true', help='显示黑色方块检测debug窗口')
parser.add_argument('--image-dir', type=str, default='web_images', help='图片保存目录')
args = parser.parse_args()

USE_KALMAN = not args.no_kalman
DEBUG = args.debug
IMAGE_DIR = args.image_dir

# ========== ArUco Marker配置 ==========
VALID_MARKER_IDS = [0, 1, 2]
MARKER_LENGTHS = {
    0: 0.10,   # 10cm
    1: 0.015,  # 1.5cm
    2: 0.04,   # 4cm
}

POSE_FILES = {
    0: "aruco_pose_id0.txt",
    1: "aruco_pose_id1.txt",
    2: "aruco_pose_id2.txt",
}


# ========== 纯黑方块配置 ==========
BLACK_SQUARE_LENGTH = 0.015  # 1.5cm
BLACK_SQUARE_FILE = "black_square_pose.txt"
BLACK_SQ_MIN_AREA_PX = 30
BLACK_SQ_MAX_AREA_PX = 500000
BLACK_SQ_APPROX_EPS = 0.05
BLACK_SQ_ASPECT_RATIO_TOL = 0.6
BLACK_SQ_NORMAL_ANGLE_MAX = 45.0
BLACK_SQ_BORDER_GRAY_DIFF = 8
BLACK_SQ_AREA_RATIO_MIN = 0.10
BLACK_SQ_AREA_RATIO_MAX = 0.96
saved_black_square_count = 0

# 可视化参数
CORNER_RADIUS = 3
LINE_THICKNESS = 2
FONT_SCALE_SMALL = 0.8
FONT_SCALE_MID = 1.0
FONT = cv2.FONT_HERSHEY_SIMPLEX

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

CAMERA_MATRIX = np.array([[5031.01, 0, 1527.09],
                           [0, 5034.24, 1068.69],
                           [0, 0, 1]], dtype=np.float64)
DIST_COEFFS = np.array([0.0186325, -1.30301, 0.00317111, -0.0028216, 11.5479], dtype=np.float64)

# 角点卡尔曼参数
KF_STATE_DIM = 8
KF_MEASURE_DIM = 8
KF_Q = np.eye(KF_STATE_DIM, dtype=np.float32) * 0.1
KF_R = np.eye(KF_MEASURE_DIM, dtype=np.float32) * 0.05
KF_P_INIT = np.eye(KF_STATE_DIM, dtype=np.float32) * 1.0

# 缓存
marker_kf_cache = {}
marker_rot_cache = {}
marker_pose_cache = {}
marker_velocity_cache = {}
marker_anomaly_cache = {}

LOST_THRESHOLD = 30

# Gating阈值
REPROJ_ERR_WARN_PX = 8.0
REPROJ_ERR_MAX_PX = 20.0
ANGLE_JUMP_WARN_DEG = 15.0
ANGLE_JUMP_MAX_DEG = 40.0
TRANS_JUMP_WARN_M = 0.03
TRANS_JUMP_MAX_M = 0.12
MOTION_THRESHOLD_MULTIPLIER = 2.0
ANOMALY_CONFIRM_FRAMES = 3

ROT_SLERP_ALPHA_NORMAL = 0.35
ROT_SLERP_ALPHA_CAUTIOUS = 0.15
TRANS_EMA_ALPHA_NORMAL = 0.40
TRANS_EMA_ALPHA_CAUTIOUS = 0.15
VELOCITY_WINDOW_SIZE = 5

# 位姿保存相关
first_save = True
saved_poses_count = {0: 0, 1: 0, 2: 0}
saved_images_count = 0

# ========== 海康相机全局变量 ==========
g_bExit = False
g_latest_frame = None
g_frame_lock = threading.Lock()


# =========================
# 海康像素格式工具函数
# =========================
def IsHBPixelFormat(enPixelType=0):
    if enPixelType in (PixelType_Gvsp_HB_Mono8,
                       PixelType_Gvsp_HB_Mono10,
                       PixelType_Gvsp_HB_Mono10_Packed,
                       PixelType_Gvsp_HB_Mono12,
                       PixelType_Gvsp_HB_Mono12_Packed,
                       PixelType_Gvsp_HB_Mono16,
                       PixelType_Gvsp_HB_RGB8_Packed,
                       PixelType_Gvsp_HB_BGR8_Packed,
                       PixelType_Gvsp_HB_RGBA8_Packed,
                       PixelType_Gvsp_HB_BGRA8_Packed,
                       PixelType_Gvsp_HB_RGB16_Packed,
                       PixelType_Gvsp_HB_BGR16_Packed,
                       PixelType_Gvsp_HB_RGBA16_Packed,
                       PixelType_Gvsp_HB_BGRA16_Packed,
                       PixelType_Gvsp_HB_YUV422_Packed,
                       PixelType_Gvsp_HB_YUV422_YUYV_Packed,
                       PixelType_Gvsp_HB_BayerGR8,
                       PixelType_Gvsp_HB_BayerRG8,
                       PixelType_Gvsp_HB_BayerGB8,
                       PixelType_Gvsp_HB_BayerBG8,
                       PixelType_Gvsp_HB_BayerRBGG8,
                       PixelType_Gvsp_HB_BayerGB10,
                       PixelType_Gvsp_HB_BayerGB10_Packed,
                       PixelType_Gvsp_HB_BayerBG10,
                       PixelType_Gvsp_HB_BayerBG10_Packed,
                       PixelType_Gvsp_HB_BayerRG10,
                       PixelType_Gvsp_HB_BayerRG10_Packed,
                       PixelType_Gvsp_HB_BayerGR10,
                       PixelType_Gvsp_HB_BayerGR10_Packed,
                       PixelType_Gvsp_HB_BayerGB12,
                       PixelType_Gvsp_HB_BayerGB12_Packed,
                       PixelType_Gvsp_HB_BayerBG12,
                       PixelType_Gvsp_HB_BayerBG12_Packed,
                       PixelType_Gvsp_HB_BayerRG12,
                       PixelType_Gvsp_HB_BayerRG12_Packed,
                       PixelType_Gvsp_HB_BayerGR12,
                       PixelType_Gvsp_HB_BayerGR12_Packed):
        return True
    return False


def IsMonoPixelFormat(enPixelType=0):
    if enPixelType in (PixelType_Gvsp_Mono8,
                       PixelType_Gvsp_Mono10,
                       PixelType_Gvsp_Mono10_Packed,
                       PixelType_Gvsp_Mono12,
                       PixelType_Gvsp_Mono12_Packed,
                       PixelType_Gvsp_Mono14,
                       PixelType_Gvsp_Mono16):
        return True
    return False


# =========================
# 海康取流线程
# =========================
def hikvision_grab_thread(cam):
    global g_bExit, g_latest_frame, g_frame_lock

    stOutFrame = MV_FRAME_OUT()
    memset(byref(stOutFrame), 0, sizeof(stOutFrame))

    while True:
        if g_bExit:
            break

        ret = cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
        if stOutFrame.pBufAddr is None or ret != 0:
            print("no data[0x%x]" % ret)
            continue

        stDecodeParam = MV_CC_HB_DECODE_PARAM()
        stConvertParam = MV_CC_PIXEL_CONVERT_PARAM_EX()
        memset(byref(stConvertParam), 0, sizeof(stConvertParam))

        if IsHBPixelFormat(stOutFrame.stFrameInfo.enPixelType):
            DecodeNeedBufferlen = stOutFrame.stFrameInfo.nWidth * stOutFrame.stFrameInfo.nHeight * 3
            DecodeBuffer = (c_ubyte * DecodeNeedBufferlen)()
            stDecodeParam.pSrcBuf = stOutFrame.pBufAddr
            stDecodeParam.nSrcLen = stOutFrame.stFrameInfo.nFrameLen
            stDecodeParam.pDstBuf = DecodeBuffer
            stDecodeParam.nDstBufSize = DecodeNeedBufferlen
            ret = cam.MV_CC_HBDecode(stDecodeParam)
            if ret != 0:
                print("HB Decode fail! ret[0x%x]" % ret)
                cam.MV_CC_FreeImageBuffer(stOutFrame)
                continue
            stConvertParam.pSrcData = stDecodeParam.pDstBuf
            stConvertParam.nSrcDataLen = stDecodeParam.nDstBufLen
            stConvertParam.enSrcPixelType = stDecodeParam.enDstPixelType
        else:
            stConvertParam.pSrcData = stOutFrame.pBufAddr
            stConvertParam.nSrcDataLen = stOutFrame.stFrameInfo.nFrameLen
            stConvertParam.enSrcPixelType = stOutFrame.stFrameInfo.enPixelType

        bMono = IsMonoPixelFormat(stConvertParam.enSrcPixelType)
        if bMono:
            enDstPixelType = PixelType_Gvsp_Mono8
            nChannelNum = 1
        else:
            enDstPixelType = PixelType_Gvsp_RGB8_Packed
            nChannelNum = 3

        convertdestBufflen = nChannelNum * stOutFrame.stFrameInfo.nWidth * stOutFrame.stFrameInfo.nHeight
        DstBuffer = (c_ubyte * convertdestBufflen)()

        stConvertParam.nWidth = stOutFrame.stFrameInfo.nWidth
        stConvertParam.nHeight = stOutFrame.stFrameInfo.nHeight
        stConvertParam.enDstPixelType = enDstPixelType
        stConvertParam.pDstBuffer = DstBuffer
        stConvertParam.nDstBufferSize = convertdestBufflen

        ret = cam.MV_CC_ConvertPixelTypeEx(stConvertParam)
        if ret != 0:
            print("convert pixel fail! ret[0x%x]" % ret)
            cam.MV_CC_FreeImageBuffer(stOutFrame)
            continue

        if nChannelNum == 1:
            numpy_image = np.frombuffer(DstBuffer, dtype=np.ubyte, count=convertdestBufflen). \
                reshape(stOutFrame.stFrameInfo.nHeight, stOutFrame.stFrameInfo.nWidth)
            numpy_image = cv2.cvtColor(numpy_image, cv2.COLOR_GRAY2BGR)
        else:
            numpy_image = np.frombuffer(DstBuffer, dtype=np.ubyte, count=convertdestBufflen). \
                reshape(stOutFrame.stFrameInfo.nHeight, stOutFrame.stFrameInfo.nWidth, 3)
            numpy_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)

        with g_frame_lock:
            g_latest_frame = numpy_image.copy()

        cam.MV_CC_FreeImageBuffer(stOutFrame)


# =========================
# 海康相机初始化 / 释放
# =========================
def init_hikvision_camera():
    MvCamera.MV_CC_Initialize()

    deviceList = MV_CC_DEVICE_INFO_LIST()
    tlayerType = (MV_GIGE_DEVICE | MV_USB_DEVICE | MV_GENTL_CAMERALINK_DEVICE
                  | MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE)

    ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
    if ret != 0:
        print("enum devices fail! ret[0x%x]" % ret)
        return None, None

    if deviceList.nDeviceNum == 0:
        print("find no device!")
        return None, None

    print("Find %d devices!" % deviceList.nDeviceNum)
    for i in range(deviceList.nDeviceNum):
        mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
        if mvcc_dev_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            strModeName = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName if c != 0])
            nip1 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24)
            nip2 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16)
            nip3 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8)
            nip4 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff)
            print("\ngige device: [%d] model=%s ip=%d.%d.%d.%d" % (i, strModeName, nip1, nip2, nip3, nip4))
        elif mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
            strModeName = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName if c != 0])
            print("\nu3v device: [%d] model=%s" % (i, strModeName))

    nConnectionNum = input_func("please input the number of the device to connect: ")
    if int(nConnectionNum) >= deviceList.nDeviceNum:
        print("input error!")
        return None, None

    cam = MvCamera()
    stDeviceList = cast(deviceList.pDeviceInfo[int(nConnectionNum)], POINTER(MV_CC_DEVICE_INFO)).contents

    ret = cam.MV_CC_CreateHandle(stDeviceList)
    if ret != 0:
        print("create handle fail! ret[0x%x]" % ret)
        return None, None

    ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
    if ret != 0:
        print("open device fail! ret[0x%x]" % ret)
        return None, None

    if stDeviceList.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
        nPacketSize = cam.MV_CC_GetOptimalPacketSize()
        if int(nPacketSize) > 0:
            ret = cam.MV_CC_SetIntValue("GevSCPSPacketSize", nPacketSize)
            if ret != 0:
                print("Warning: Set Packet Size fail! ret[0x%x]" % ret)

    ret = cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
    if ret != 0:
        print("set trigger mode fail! ret[0x%x]" % ret)
        return None, None

    ret = cam.MV_CC_StartGrabbing()
    if ret != 0:
        print("start grabbing fail! ret[0x%x]" % ret)
        return None, None

    hThreadHandle = threading.Thread(target=hikvision_grab_thread, args=(cam,), daemon=True)
    hThreadHandle.start()

    print("✅ 海康相机初始化成功，取流线程已启动")
    return cam, hThreadHandle


def release_hikvision_camera(cam, hThreadHandle):
    global g_bExit
    g_bExit = True
    if hThreadHandle is not None:
        hThreadHandle.join(timeout=3)
    if cam is None:
        return
    cam.MV_CC_StopGrabbing()
    cam.MV_CC_CloseDevice()
    cam.MV_CC_DestroyHandle()
    MvCamera.MV_CC_Finalize()
    print("✅ 海康相机资源已释放")


# =========================
# 图片保存相关函数
# =========================
def ensure_image_dir():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"📁 创建图片保存目录: {IMAGE_DIR}")

def save_image(frame):
    global saved_images_count
    ensure_image_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{saved_images_count:04d}_{timestamp}.png"
    filepath = os.path.join(IMAGE_DIR, filename)
    try:
        cv2.imwrite(filepath, frame)
        saved_images_count += 1
        print(f"📷 保存图片: {filepath}")
        return True, filename
    except Exception as e:
        print(f"⚠️  保存图片失败: {str(e)}")
        return False, None

def clear_images():
    global saved_images_count
    try:
        if os.path.exists(IMAGE_DIR):
            shutil.rmtree(IMAGE_DIR)
            os.makedirs(IMAGE_DIR)
            print(f"📁 已清空图片目录: {IMAGE_DIR}")
        saved_images_count = 0
    except Exception as e:
        print(f"⚠️  清空图片目录失败: {str(e)}")


# =========================
# 几何工具
# =========================
def euler_from_rotmat_xyz(R_mat):
    sy = np.sqrt(R_mat[0, 0]**2 + R_mat[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R_mat[2, 1], R_mat[2, 2])
        y = np.arctan2(-R_mat[2, 0], sy)
        z = np.arctan2(R_mat[1, 0], R_mat[0, 0])
    else:
        x = np.arctan2(-R_mat[1, 2], R_mat[1, 1])
        y = np.arctan2(-R_mat[2, 0], sy)
        z = 0.0
    e = np.array([x, y, z]) * 180 / np.pi
    e = (e + 180) % 360 - 180
    return e


# =========================
# 四元数工具
# =========================
def rotmat_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    else:
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)

def quat_to_rotmat(q):
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)
    return R

def quat_slerp(q0, q1, t):
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    q = (s0 * q0) + (s1 * q1)
    return q / np.linalg.norm(q)

def rotation_angle_deg(Ra, Rb):
    R = Ra.T @ Rb
    cosv = (np.trace(R) - 1.0) / 2.0
    cosv = min(1.0, max(-1.0, float(cosv)))
    return math.degrees(math.acos(cosv))


# =========================
# 速度估计
# =========================
def estimate_velocity(marker_id, t_new):
    if marker_id not in marker_velocity_cache:
        marker_velocity_cache[marker_id] = deque(maxlen=VELOCITY_WINDOW_SIZE)
    history = marker_velocity_cache[marker_id]
    if len(history) > 0:
        velocity = np.linalg.norm(t_new - history[-1])
    else:
        velocity = 0.0
    history.append(t_new.copy())
    if len(history) >= 2:
        velocities = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
        return np.mean(velocities)
    return velocity

def is_in_motion(marker_id):
    if marker_id not in marker_velocity_cache:
        return False
    history = marker_velocity_cache[marker_id]
    if len(history) < 2:
        return False
    velocities = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
    return np.mean(velocities) > 0.005


# =========================
# 异常帧管理
# =========================
def update_anomaly_count(marker_id, is_anomaly):
    if marker_id not in marker_anomaly_cache:
        marker_anomaly_cache[marker_id] = 0
    if is_anomaly:
        marker_anomaly_cache[marker_id] += 1
    else:
        marker_anomaly_cache[marker_id] = 0
    return marker_anomaly_cache[marker_id] >= ANOMALY_CONFIRM_FRAMES


# =========================
# 角点卡尔曼
# =========================
def init_kalman_filter(init_corners):
    kf = cv2.KalmanFilter(KF_STATE_DIM, KF_MEASURE_DIM)
    kf.transitionMatrix = np.eye(KF_STATE_DIM, dtype=np.float32)
    kf.measurementMatrix = np.eye(KF_MEASURE_DIM, dtype=np.float32)
    kf.processNoiseCov = KF_Q.copy()
    kf.measurementNoiseCov = KF_R.copy()
    kf.errorCovPost = KF_P_INIT.copy()
    kf.statePost = init_corners.flatten().astype(np.float32).reshape(-1, 1)
    return kf

def apply_kalman_filter(kf, measure_corners):
    kf.predict()
    measurement = measure_corners.flatten().astype(np.float32).reshape(-1, 1)
    kf.correct(measurement)
    return kf.statePost.flatten().astype(np.float64).reshape(4, 2)


# =========================
# 重投影误差 / PnP
# =========================
def calc_reproj_error(obj_pts, img_pts, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - img_pts, axis=1)
    return float(np.mean(err))

def solve_pnp_best(obj_pts, img_pts, K, dist, use_guess=False, rvec_guess=None, tvec_guess=None):
    candidates = []
    for flag, name in [(cv2.SOLVEPNP_IPPE_SQUARE, "IPPE_SQ"), (cv2.SOLVEPNP_ITERATIVE, "ITER")]:
        try:
            if use_guess:
                ok, r, t = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                         rvec=rvec_guess, tvec=tvec_guess,
                                         useExtrinsicGuess=True, flags=flag)
            else:
                ok, r, t = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flag)
            if ok:
                err = calc_reproj_error(obj_pts, img_pts, r, t, K, dist)
                candidates.append((err, r, t, name))
        except Exception:
            pass
    if not candidates:
        return False, None, None, None, None
    err, rvec, tvec, method = min(candidates, key=lambda x: x[0])
    return True, rvec, tvec, err, method


# =========================
# ArUco检测（支持不同尺寸marker）
# =========================
def detect_aruco(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)
    gray_blur = cv2.GaussianBlur(gray_clahe, (3, 3), 0)
    gray_denoised = cv2.medianBlur(gray_blur, 3)
    laplacian = cv2.Laplacian(gray_denoised, cv2.CV_64F)
    gray_edges = cv2.convertScaleAbs(laplacian)
    gray_final = cv2.addWeighted(gray_denoised, 0.7, gray_edges, 0.3, 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gray_morph = cv2.morphologyEx(gray_final, cv2.MORPH_OPEN, kernel)
    gray_morph = cv2.morphologyEx(gray_morph, cv2.MORPH_CLOSE, kernel)

    try:
        detector_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(ARUCO_DICT, detector_params)
        corners, ids, _ = detector.detectMarkers(gray_morph)
    except Exception:
        detector_params = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(gray_morph, ARUCO_DICT, parameters=detector_params)

    result = {}
    detected_ids = []

    if ids is None or len(ids) == 0:
        for mid in list(marker_kf_cache.keys()):
            marker_kf_cache[mid]["lost_count"] += 1
            if marker_kf_cache[mid]["lost_count"] > LOST_THRESHOLD:
                for cache in (marker_kf_cache, marker_pose_cache, marker_rot_cache,
                              marker_velocity_cache, marker_anomaly_cache):
                    cache.pop(mid, None)
        return result

    ids = ids.flatten()
    valid_mask = np.isin(ids, VALID_MARKER_IDS)
    if not np.any(valid_mask):
        return result

    valid_ids = ids[valid_mask]
    valid_corners = [corners[i] for i in np.where(valid_mask)[0]]
    unique_ids, unique_indices = np.unique(valid_ids, return_index=True)
    valid_corners = [valid_corners[i] for i in unique_indices]

    for i, marker_id in enumerate(unique_ids):
        marker_id = int(marker_id)
        raw_corners = valid_corners[i].reshape(4, 2)
        detected_ids.append(marker_id)

        marker_length = MARKER_LENGTHS.get(marker_id, 0.10)
        obj_pts = np.array([
            [-marker_length/2,  marker_length/2, 0],
            [ marker_length/2,  marker_length/2, 0],
            [ marker_length/2, -marker_length/2, 0],
            [-marker_length/2, -marker_length/2, 0],
        ], dtype=np.float64)

        filtered_corners = raw_corners.copy()
        if USE_KALMAN:
            if marker_id not in marker_kf_cache:
                marker_kf_cache[marker_id] = {"kf": init_kalman_filter(raw_corners), "lost_count": 0}
            else:
                marker_kf_cache[marker_id]["lost_count"] = 0
                filtered_corners = apply_kalman_filter(marker_kf_cache[marker_id]["kf"], raw_corners)

        corners_subpix = filtered_corners.astype(np.float32).reshape(-1, 1, 2)
        cv2.cornerSubPix(gray_blur, corners_subpix, winSize=(5, 5), zeroZone=(-1, -1),
                         criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        refined_corners = corners_subpix.reshape(4, 2).astype(np.float64)

        use_guess = marker_id in marker_pose_cache
        rvec_guess = marker_pose_cache[marker_id]["rvec_m2c"].copy() if use_guess else None
        tvec_guess = marker_pose_cache[marker_id]["tvec_m2c"].copy() if use_guess else None

        ok, rvec_m2c, tvec_m2c, reproj_err, method = solve_pnp_best(
            obj_pts, refined_corners, CAMERA_MATRIX, DIST_COEFFS,
            use_guess=use_guess, rvec_guess=rvec_guess, tvec_guess=tvec_guess
        )
        if not ok:
            continue

        if (marker_id not in marker_pose_cache) and (reproj_err > REPROJ_ERR_MAX_PX):
            if DEBUG:
                print(f"🧯 ID {marker_id} 首帧reproj过大: {reproj_err:.2f}px -> 丢弃")
            continue

        R_m2c, _ = cv2.Rodrigues(rvec_m2c)
        t_m2c = tvec_m2c.flatten()

        anomaly_level = "NORMAL"
        warn_reasons = []
        reject_reasons = []
        in_motion = is_in_motion(marker_id)
        thresh_mult = MOTION_THRESHOLD_MULTIPLIER if in_motion else 1.0

        if reproj_err > REPROJ_ERR_MAX_PX * thresh_mult:
            anomaly_level = "REJECT"
            reject_reasons.append(f"reproj={reproj_err:.1f}px")
        elif reproj_err > REPROJ_ERR_WARN_PX * thresh_mult:
            anomaly_level = "WARN"
            warn_reasons.append(f"reproj={reproj_err:.1f}px")

        if marker_id in marker_pose_cache:
            R_prev, _ = cv2.Rodrigues(marker_pose_cache[marker_id]["rvec_m2c"])
            t_prev = marker_pose_cache[marker_id]["tvec_m2c"].flatten()
            ang_jump = rotation_angle_deg(R_prev, R_m2c)
            trans_jump = float(np.linalg.norm(t_m2c - t_prev))

            if ang_jump > ANGLE_JUMP_MAX_DEG * thresh_mult:
                anomaly_level = "REJECT"
                reject_reasons.append(f"ang={ang_jump:.1f}°")
            elif ang_jump > ANGLE_JUMP_WARN_DEG * thresh_mult and anomaly_level != "REJECT":
                anomaly_level = "WARN"
                warn_reasons.append(f"ang={ang_jump:.1f}°")

            if trans_jump > TRANS_JUMP_MAX_M * thresh_mult:
                anomaly_level = "REJECT"
                reject_reasons.append(f"trans={trans_jump*1000:.0f}mm")
            elif trans_jump > TRANS_JUMP_WARN_M * thresh_mult and anomaly_level != "REJECT":
                anomaly_level = "WARN"
                warn_reasons.append(f"trans={trans_jump*1000:.0f}mm")

        is_anomaly = (anomaly_level == "REJECT")
        should_hold = update_anomaly_count(marker_id, is_anomaly) and (marker_id in marker_pose_cache)

        if should_hold:
            if DEBUG:
                print(f"🧯 ID {marker_id} 连续异常: {', '.join(reject_reasons)} -> HOLD_LAST")
            rvec_m2c = marker_pose_cache[marker_id]["rvec_m2c"].copy()
            tvec_m2c = marker_pose_cache[marker_id]["tvec_m2c"].copy()
            reproj_err = marker_pose_cache[marker_id]["reproj_err"]
            R_m2c, _ = cv2.Rodrigues(rvec_m2c)
            t_m2c = tvec_m2c.flatten()
            method = "HOLD"
        else:
            estimate_velocity(marker_id, t_m2c)

        if anomaly_level == "WARN" and not should_hold:
            rot_alpha = ROT_SLERP_ALPHA_CAUTIOUS
            trans_alpha = TRANS_EMA_ALPHA_CAUTIOUS
            if DEBUG:
                print(f"⚠️  ID {marker_id} 警告: {', '.join(warn_reasons)} -> 保守滤波")
        else:
            rot_alpha = ROT_SLERP_ALPHA_NORMAL
            trans_alpha = TRANS_EMA_ALPHA_NORMAL

        q_new = rotmat_to_quat(R_m2c)
        if marker_id not in marker_rot_cache:
            marker_rot_cache[marker_id] = {"q": q_new.copy()}
            q_filt = q_new.copy()
        else:
            q_prev = marker_rot_cache[marker_id]["q"]
            q_filt = quat_slerp(q_prev, q_new, rot_alpha)
            marker_rot_cache[marker_id]["q"] = q_filt

        R_filt = quat_to_rotmat(q_filt)
        rvec_m2c, _ = cv2.Rodrigues(R_filt)

        t_prev_f = marker_pose_cache[marker_id].get("t_filt", t_m2c) if marker_id in marker_pose_cache else t_m2c
        t_filt = (1.0 - trans_alpha) * t_prev_f + trans_alpha * t_m2c
        tvec_m2c = t_filt.reshape(3, 1)

        if should_hold:
            status_tag = "HOLD"
        elif anomaly_level == "WARN":
            status_tag = f"{method}!"
        else:
            status_tag = method

        marker_pose_cache[marker_id] = {
            "rvec_m2c": rvec_m2c.copy(),
            "tvec_m2c": tvec_m2c.copy(),
            "t_filt": t_filt.copy(),
            "reproj_err": reproj_err,
            "method": status_tag
        }

        euler_m2c_xyz = euler_from_rotmat_xyz(R_filt)
        result[marker_id] = {
            "raw_corners": raw_corners,
            "filtered_corners": refined_corners,
            "rvec_m2c": rvec_m2c,
            "tvec_m2c": tvec_m2c,
            "R_m2c": R_filt,
            "euler_m2c_xyz": euler_m2c_xyz,
            "reproj_err": reproj_err,
            "method": status_tag,
            "marker_length": marker_length
        }

    for mid in list(marker_kf_cache.keys()):
        if mid not in detected_ids:
            marker_kf_cache[mid]["lost_count"] += 1
            if marker_kf_cache[mid]["lost_count"] > LOST_THRESHOLD:
                for cache in (marker_kf_cache, marker_pose_cache, marker_rot_cache,
                              marker_velocity_cache, marker_anomaly_cache):
                    cache.pop(mid, None)

    return result



# =========================
# 纯黑方块检测（优化版：仅3次阈值）
# =========================
def get_aruco_reference_normal(aruco_result):
    for mid in [0, 2, 1]:
        if mid in aruco_result:
            R = aruco_result[mid]["R_m2c"]
            return R[:, 2], mid
    return None, None


def order_corners_tl(corners):
    pts = corners.copy()
    y_sorted = pts[np.argsort(pts[:, 1])]
    top2 = y_sorted[:2][np.argsort(y_sorted[:2, 0])]
    bot2 = y_sorted[2:][np.argsort(y_sorted[2:, 0])]
    return np.array([top2[0], top2[1], bot2[1], bot2[0]], dtype=pts.dtype)


def detect_black_square(frame, gray_for_detect, aruco_result):
    """
    快速检测带白色边框的纯黑方块。
    优化策略：先将图像缩小到宽度~640做粗检测定位候选区域，
    再在原图对应区域精检测 + PnP。
    """
    ref_normal, ref_id = get_aruco_reference_normal(aruco_result)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame.copy()
    h_orig, w_orig = gray.shape[:2]

    # ArUco排除区域
    aruco_centers = []
    aruco_sizes = []
    for mid, data in aruco_result.items():
        c = np.mean(data["filtered_corners"], axis=0)
        aruco_centers.append(c)
        rect = cv2.minAreaRect(data["filtered_corners"].astype(np.float32))
        aruco_sizes.append(max(rect[1]))

    obj_pts = np.array([
        [-BLACK_SQUARE_LENGTH/2,  BLACK_SQUARE_LENGTH/2, 0],
        [ BLACK_SQUARE_LENGTH/2,  BLACK_SQUARE_LENGTH/2, 0],
        [ BLACK_SQUARE_LENGTH/2, -BLACK_SQUARE_LENGTH/2, 0],
        [-BLACK_SQUARE_LENGTH/2, -BLACK_SQUARE_LENGTH/2, 0],
    ], dtype=np.float64)

    # ===== 第1步：缩小图粗检测 =====
    SMALL_W = 640
    scale = SMALL_W / w_orig
    small = cv2.resize(gray, (SMALL_W, int(h_orig * scale)), interpolation=cv2.INTER_AREA)
    small_blur = cv2.GaussianBlur(small, (3, 3), 0)

    otsu_val, _ = cv2.threshold(small_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = [int(otsu_val)]
    for off in [-20, 20]:
        v = int(otsu_val) + off
        if 15 < v < 240:
            thresholds.append(v)

    candidates_roi = []  # (cx_orig, cy_orig, size_orig) 候选区域

    for thresh in thresholds:
        _, binary = cv2.threshold(small_blur, thresh, 255, cv2.THRESH_BINARY)
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        hierarchy = hierarchy[0]

        for i, contour in enumerate(contours):
            if hierarchy[i][3] < 0:
                continue  # 必须有父轮廓
            area = cv2.contourArea(contour)
            if area < 20 or area > small.shape[0] * small.shape[1] * 0.3:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.06 * peri, True)
            if len(approx) < 4:
                approx = cv2.approxPolyDP(contour, 0.10 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            rect = cv2.minAreaRect(approx)
            ww, hh = rect[1]
            if min(ww, hh) < 3:
                continue
            if abs(max(ww, hh)/min(ww, hh) - 1.0) > 0.7:
                continue

            # 映射回原图坐标
            cx_s, cy_s = rect[0]
            size_s = max(ww, hh)
            cx_o = cx_s / scale
            cy_o = cy_s / scale
            size_o = size_s / scale

            # 排除ArUco
            is_aruco = False
            for i_ac, ac in enumerate(aruco_centers):
                r = aruco_sizes[i_ac] * 1.2 if i_ac < len(aruco_sizes) else size_o * 1.5
                if np.linalg.norm(np.array([cx_o, cy_o]) - ac) < r:
                    is_aruco = True
                    break
            if is_aruco:
                continue

            # 去重（距离太近的只保留一个）
            is_dup = False
            for cc in candidates_roi:
                if abs(cx_o - cc[0]) < size_o * 0.5 and abs(cy_o - cc[1]) < size_o * 0.5:
                    is_dup = True
                    break
            if not is_dup:
                candidates_roi.append((cx_o, cy_o, size_o))

        if candidates_roi:
            break  # 找到候选就不再尝试其他阈值

    if not candidates_roi:
        return None

    # ===== 第2步：原图局部精检测 =====
    gray_blur_full = cv2.GaussianBlur(gray, (3, 3), 0)
    best_candidate = None
    best_reproj = float('inf')

    for cx_o, cy_o, size_o in candidates_roi:
        margin = size_o * 1.5
        x1 = max(0, int(cx_o - margin))
        y1 = max(0, int(cy_o - margin))
        x2 = min(w_orig, int(cx_o + margin))
        y2 = min(h_orig, int(cy_o + margin))

        roi_gray = gray[y1:y2, x1:x2]
        roi_blur = gray_blur_full[y1:y2, x1:x2]

        # ROI内做OTSU
        otsu_roi, _ = cv2.threshold(roi_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for thresh in [int(otsu_roi), int(otsu_roi)-15, int(otsu_roi)+15]:
            if thresh < 10 or thresh > 245:
                continue
            _, binary_roi = cv2.threshold(roi_blur, thresh, 255, cv2.THRESH_BINARY)
            contours, hierarchy = cv2.findContours(binary_roi, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is None:
                continue
            hierarchy = hierarchy[0]

            for i, contour in enumerate(contours):
                if hierarchy[i][3] < 0:
                    continue
                area_child = cv2.contourArea(contour)
                if area_child < BLACK_SQ_MIN_AREA_PX or area_child > BLACK_SQ_MAX_AREA_PX:
                    continue
                peri = cv2.arcLength(contour, True)
                approx_child = None
                for eps in [0.05, 0.07, 0.10, 0.13]:
                    a = cv2.approxPolyDP(contour, eps * peri, True)
                    if len(a) == 4 and cv2.isContourConvex(a):
                        approx_child = a
                        break
                if approx_child is None:
                    continue

                rect_c = cv2.minAreaRect(approx_child)
                wc, hc = rect_c[1]
                if min(wc, hc) < 1:
                    continue
                if abs(max(wc, hc)/min(wc, hc) - 1.0) > BLACK_SQ_ASPECT_RATIO_TOL:
                    continue

                # 内部灰度
                mask_c = np.zeros(roi_gray.shape, dtype=np.uint8)
                cv2.fillConvexPoly(mask_c, approx_child, 255)
                mean_c = cv2.mean(roi_gray, mask=mask_c)[0]
                if mean_c > thresh:
                    continue

                # 父轮廓
                parent = contours[hierarchy[i][3]]
                area_p = cv2.contourArea(parent)
                if area_p < area_child * 1.1:
                    continue
                peri_p = cv2.arcLength(parent, True)
                approx_parent = None
                for eps in [0.05, 0.07, 0.10, 0.13]:
                    a = cv2.approxPolyDP(parent, eps * peri_p, True)
                    if len(a) == 4:
                        approx_parent = a
                        break
                if approx_parent is None:
                    continue

                # 边框灰度差
                mask_p = np.zeros(roi_gray.shape, dtype=np.uint8)
                cv2.fillConvexPoly(mask_p, approx_parent.reshape(-1, 2), 255)
                mask_b = cv2.subtract(mask_p, mask_c)
                if cv2.countNonZero(mask_b) == 0:
                    continue
                mean_b = cv2.mean(roi_gray, mask=mask_b)[0]
                if mean_b - mean_c < BLACK_SQ_BORDER_GRAY_DIFF:
                    continue

                # 面积比
                ar = area_child / area_p
                if ar < BLACK_SQ_AREA_RATIO_MIN or ar > BLACK_SQ_AREA_RATIO_MAX:
                    continue

                # 映射角点回原图坐标
                corners_roi = approx_child.reshape(4, 2).astype(np.float64)
                corners_orig = corners_roi + np.array([x1, y1], dtype=np.float64)

                corners_ordered = order_corners_tl(corners_orig)
                corners_sub = corners_ordered.astype(np.float32).reshape(-1, 1, 2)
                cv2.cornerSubPix(gray_blur_full, corners_sub, winSize=(5, 5), zeroZone=(-1, -1),
                                 criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                corners_ref = corners_sub.reshape(4, 2).astype(np.float64)

                ok, rvec, tvec, reproj_err, method = solve_pnp_best(
                    obj_pts, corners_ref, CAMERA_MATRIX, DIST_COEFFS)
                if not ok or reproj_err > REPROJ_ERR_MAX_PX:
                    continue

                # 共面验证
                angle_deg = -1.0
                if ref_normal is not None:
                    R_sq, _ = cv2.Rodrigues(rvec)
                    cos_a = min(1.0, max(-1.0, float(np.dot(R_sq[:, 2], ref_normal))))
                    angle_deg = math.degrees(math.acos(abs(cos_a)))
                    if angle_deg > BLACK_SQ_NORMAL_ANGLE_MAX:
                        continue

                if reproj_err < best_reproj:
                    best_reproj = reproj_err
                    R_sq, _ = cv2.Rodrigues(rvec)
                    best_candidate = {
                        "corners": corners_ref,
                        "rvec_m2c": rvec, "tvec_m2c": tvec, "R_m2c": R_sq,
                        "euler_m2c_xyz": euler_from_rotmat_xyz(R_sq),
                        "reproj_err": reproj_err,
                        "normal_angle_deg": angle_deg,
                        "ref_aruco_id": ref_id,
                        "method": f"T{thresh}" + (f"@ID{ref_id}" if ref_id is not None else ""),
                    }

    return best_candidate


# =========================
# 绘制
# =========================
def draw_aruco(frame, aruco_result, black_sq_result=None):
    vis = frame.copy()
    h, w = vis.shape[:2]
    info_y = 40

    for marker_id, data in aruco_result.items():
        corners = data["filtered_corners"].astype(int)
        rvec_m2c = data["rvec_m2c"]
        tvec_m2c = data["tvec_m2c"]
        euler_m2c = data["euler_m2c_xyz"]
        reproj = data["reproj_err"]
        method = data.get("method", "")
        marker_length = data.get("marker_length", 0.10)

        if "HOLD" in method:
            box_color = (0, 0, 255)
        elif "!" in method:
            box_color = (0, 165, 255)
        else:
            box_color = (255, 255, 0)

        cv2.polylines(vis, [corners], True, box_color, LINE_THICKNESS)
        for j, (x, y) in enumerate(corners):
            cv2.circle(vis, (x, y), CORNER_RADIUS, (0, 255, 0), -1)
            cv2.putText(vis, f"{j+1}({x},{y})", (x+6, y-6), FONT, 0.55, (0, 255, 0), 1)

        center = (int(np.mean(corners[:, 0])), int(np.mean(corners[:, 1])))
        size_cm = marker_length * 100
        cv2.putText(vis, f"ID:{marker_id}({size_cm:.1f}cm)", (center[0]-40, center[1]),
                    FONT, FONT_SCALE_MID, box_color, LINE_THICKNESS)
        cv2.drawFrameAxes(vis, CAMERA_MATRIX, DIST_COEFFS, rvec_m2c, tvec_m2c, marker_length/2, LINE_THICKNESS)

        cv2.putText(vis, f"[ArUco ID{marker_id} {size_cm:.1f}cm] {method} reproj={reproj:.2f}px",
                    (20, info_y), FONT, FONT_SCALE_SMALL, (200, 200, 200), LINE_THICKNESS)
        cv2.putText(vis, f"[M->C] t(m): X:{tvec_m2c[0,0]:.4f} Y:{tvec_m2c[1,0]:.4f} Z:{tvec_m2c[2,0]:.4f}",
                    (20, info_y+30), FONT, FONT_SCALE_SMALL, (255, 0, 0), LINE_THICKNESS)
        cv2.putText(vis, f"[M->C] Euler(XYZ): {euler_m2c[0]:.1f} {euler_m2c[1]:.1f} {euler_m2c[2]:.1f} deg",
                    (20, info_y+60), FONT, FONT_SCALE_SMALL, (255, 0, 0), LINE_THICKNESS)
        info_y += 100

    # 黑色方块
    if black_sq_result is not None:
        bsq = black_sq_result
        bc = bsq["corners"].astype(int)
        rvec, tvec = bsq["rvec_m2c"], bsq["tvec_m2c"]
        euler, reproj = bsq["euler_m2c_xyz"], bsq["reproj_err"]
        sq_color = (255, 0, 255)
        cv2.polylines(vis, [bc], True, sq_color, LINE_THICKNESS + 1)
        for j, (x, y) in enumerate(bc):
            cv2.circle(vis, (x, y), CORNER_RADIUS + 1, (0, 255, 255), -1)
            cv2.putText(vis, f"{j+1}({x},{y})", (x+6, y-6), FONT, 0.55, (0, 255, 255), 1)
        center = (int(np.mean(bc[:, 0])), int(np.mean(bc[:, 1])))
        cv2.putText(vis, "BLACK 1.5cm", (center[0]-50, center[1]), FONT, FONT_SCALE_MID, sq_color, LINE_THICKNESS)
        cv2.drawFrameAxes(vis, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec, BLACK_SQUARE_LENGTH/2, LINE_THICKNESS)
        na = bsq.get("normal_angle_deg", -1)
        na_str = f" nAng={na:.1f}" if na >= 0 else ""
        cv2.putText(vis, f"[BlackSq] {bsq['method']} reproj={reproj:.2f}px{na_str}",
                    (20, info_y), FONT, FONT_SCALE_SMALL, (255, 0, 255), LINE_THICKNESS)
        cv2.putText(vis, f"[M->C] t(m): X:{tvec[0,0]:.4f} Y:{tvec[1,0]:.4f} Z:{tvec[2,0]:.4f}",
                    (20, info_y+30), FONT, FONT_SCALE_SMALL, (255, 0, 255), LINE_THICKNESS)
        cv2.putText(vis, f"[M->C] Euler: {euler[0]:.1f} {euler[1]:.1f} {euler[2]:.1f}",
                    (20, info_y+60), FONT, FONT_SCALE_SMALL, (255, 0, 255), LINE_THICKNESS)
        info_y += 100

    bsq_s = "Y" if black_sq_result else "N"
    cv2.putText(vis, f"Kalman:{'ON' if USE_KALMAN else 'OFF'} | ArUco:{len(aruco_result)} | BSq:{bsq_s} | Saved:{sum(saved_poses_count.values())} | Imgs:{saved_images_count}",
                (20, h-50), FONT, FONT_SCALE_MID, (255, 255, 255), LINE_THICKNESS)
    cv2.putText(vis, "s=Save | c=Clear | p=Print | q=Quit",
                (20, h-20), FONT, FONT_SCALE_MID, (200, 200, 200), LINE_THICKNESS)
    return vis


# =========================
# 保存与清空
# =========================
def save_multi_pose_files(aruco_result, black_sq_result, frame):
    global first_save, saved_poses_count, saved_black_square_count
    if not aruco_result and black_sq_result is None:
        print("⚠️  未检测到任何目标")
        return False
    mode = 'w' if first_save else 'a'
    try:
        for marker_id, data in aruco_result.items():
            if marker_id not in POSE_FILES:
                continue
            tvec = data["tvec_m2c"].flatten()
            euler = data["euler_m2c_xyz"]
            with open(POSE_FILES[marker_id], mode, encoding='utf-8') as f:
                f.write(f"{tvec[0]:.6f},{tvec[1]:.6f},{tvec[2]:.6f},{euler[0]:.4f},{euler[1]:.4f},{euler[2]:.4f}\n")
            saved_poses_count[marker_id] += 1

        if black_sq_result is not None:
            tvec = black_sq_result["tvec_m2c"].flatten()
            euler = black_sq_result["euler_m2c_xyz"]
            with open(BLACK_SQUARE_FILE, mode, encoding='utf-8') as f:
                f.write(f"{tvec[0]:.6f},{tvec[1]:.6f},{tvec[2]:.6f},{euler[0]:.4f},{euler[1]:.4f},{euler[2]:.4f}\n")
            saved_black_square_count += 1

        save_image(frame)
        if first_save:
            first_save = False
        print(f"📌 保存完成 | ID0={saved_poses_count[0]} ID1={saved_poses_count[1]} ID2={saved_poses_count[2]} BSq={saved_black_square_count} Imgs={saved_images_count}")
        return True
    except Exception as e:
        print(f"⚠️  保存失败：{e}")
        return False

def clear_multi_pose_files():
    global saved_poses_count, saved_black_square_count, first_save
    try:
        for fn in POSE_FILES.values():
            open(fn, 'w').close()
        open(BLACK_SQUARE_FILE, 'w').close()
        clear_images()
        saved_poses_count = {0: 0, 1: 0, 2: 0}
        saved_black_square_count = 0
        first_save = True
        print("✅ 已清空所有文件")
    except Exception as e:
        print(f"⚠️  清空失败：{e}")


# =========================
# 主循环
# =========================
def main():
    ensure_image_dir()
    print("📷 正在初始化海康相机...")
    cam, hThreadHandle = init_hikvision_camera()
    if cam is None:
        print("❌ 海康相机初始化失败")
        return

    print(f"\n🔍 初始化成功！Kalman:{USE_KALMAN} | IDs: {VALID_MARKER_IDS} | BlackSq: 1.5cm")
    print("   s=保存 | c=清空 | p=打印 | q=退出")

    win = "ArUco + BlackSq Detection"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    while True:
        with g_frame_lock:
            frame = g_latest_frame.copy() if g_latest_frame is not None else None
        if frame is None:
            if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                break
            continue

        raw_frame = frame.copy()
        try:
            aruco_result = detect_aruco(frame)
        except Exception as e:
            aruco_result = {}

        try:
            black_sq_result = detect_black_square(frame, None, aruco_result)
        except Exception:
            black_sq_result = None

        vis = draw_aruco(frame, aruco_result, black_sq_result)
        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            save_multi_pose_files(aruco_result, black_sq_result, raw_frame)
        elif key == ord('c'):
            clear_multi_pose_files()
        elif key == ord('p'):
            for mid, data in aruco_result.items():
                t = data["tvec_m2c"].flatten()
                e = data["euler_m2c_xyz"]
                print(f"  ID{mid}: t=({t[0]:.4f},{t[1]:.4f},{t[2]:.4f}) euler=({e[0]:.2f},{e[1]:.2f},{e[2]:.2f})")
            if black_sq_result:
                t = black_sq_result["tvec_m2c"].flatten()
                e = black_sq_result["euler_m2c_xyz"]
                print(f"  BSq: t=({t[0]:.4f},{t[1]:.4f},{t[2]:.4f}) euler=({e[0]:.2f},{e[1]:.2f},{e[2]:.2f})")

    cv2.destroyAllWindows()
    release_hikvision_camera(cam, hThreadHandle)
    print("✅ 退出完成")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 程序异常: {e}")
        traceback.print_exc()
        sys.exit(1)
