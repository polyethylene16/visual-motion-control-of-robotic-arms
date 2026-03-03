"""
纯黑方块 + ArUco 联合位姿检测（V1）
功能：
1. 检测 ArUco ID=1（1.5cm marker），显示坐标轴和位姿
2. 检测纯黑 1.5cm 方块，枚举所有候选位姿（IPPE ×2 + 角点排列 ×4，最多8解）
3. 可视化所有候选解（不同颜色坐标轴），为 V2 消歧策略验证做准备
4. 键盘：s=保存, c=清除, p=打印, d=切换debug, q/ESC=退出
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

# ========== 优化 ==========
cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# =========================
# 参数解析
# =========================
parser = argparse.ArgumentParser(description='纯黑方块+ArUco联合位姿检测（V1）')
parser.add_argument('--no-kalman', action='store_true', help='关闭ArUco角点卡尔曼滤波')
parser.add_argument('--debug', action='store_true', help='启动时开启debug可视化')
parser.add_argument('--image-dir', type=str, default='frames', help='图片保存目录')
parser.add_argument('--square-size', type=float, default=0.015, help='黑方块边长（米），默认0.015')
args = parser.parse_args()

USE_KALMAN = not args.no_kalman
DEBUG_VIS = args.debug
IMAGE_DIR = args.image_dir
SQUARE_SIZE = args.square_size

# ========== 相机内参 ==========
CAMERA_MATRIX = np.array([[3503.78, 0, 1203.13],
                           [0, 3503.5, 1061.96],
                           [0, 0, 1]], dtype=np.float64)
DIST_COEFFS = np.array([-0.044741, 0.248489, 0.000704809, -0.00125216, 0.0953588], dtype=np.float64)

# ========== ArUco 配置（仅 ID=1, 1.5cm）==========
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_ID = 1
ARUCO_SIZE = 0.015  # 1.5cm

# ========== 角点卡尔曼参数 ==========
KF_STATE_DIM = 8
KF_MEASURE_DIM = 8
KF_Q = np.eye(KF_STATE_DIM, dtype=np.float32) * 0.1
KF_R = np.eye(KF_MEASURE_DIM, dtype=np.float32) * 0.05
KF_P_INIT = np.eye(KF_STATE_DIM, dtype=np.float32) * 1.0

marker_kf_cache = {}
marker_pose_cache = {}
marker_rot_cache = {}
LOST_THRESHOLD = 30

# ========== 可视化参数 ==========
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_SMALL = 0.55
FONT_SCALE_MID = 0.7
LINE_THICKNESS = 2
CORNER_RADIUS = 3

# 候选解颜色：解0=红, 解1=黄, 解2=青, 解3=紫, 解4=橙, 解5=绿, 解6=粉, 解7=白
CANDIDATE_COLORS = [
    (0, 0, 255),    # 红
    (0, 255, 255),  # 黄
    (255, 255, 0),  # 青
    (255, 0, 255),  # 紫
    (0, 165, 255),  # 橙
    (0, 255, 0),    # 绿
    (203, 192, 255),# 粉
    (255, 255, 255),# 白
]

# ========== 全局帧缓冲 ==========
g_bExit = False
g_latest_frame = None
g_frame_lock = threading.Lock()

# ========== 保存计数 ==========
saved_count = 0


# =========================
# 海康像素格式工具
# =========================
def IsHBPixelFormat(enPixelType=0):
    HB_TYPES = (
        PixelType_Gvsp_HB_Mono8, PixelType_Gvsp_HB_Mono10, PixelType_Gvsp_HB_Mono10_Packed,
        PixelType_Gvsp_HB_Mono12, PixelType_Gvsp_HB_Mono12_Packed, PixelType_Gvsp_HB_Mono16,
        PixelType_Gvsp_HB_RGB8_Packed, PixelType_Gvsp_HB_BGR8_Packed,
        PixelType_Gvsp_HB_RGBA8_Packed, PixelType_Gvsp_HB_BGRA8_Packed,
        PixelType_Gvsp_HB_RGB16_Packed, PixelType_Gvsp_HB_BGR16_Packed,
        PixelType_Gvsp_HB_RGBA16_Packed, PixelType_Gvsp_HB_BGRA16_Packed,
        PixelType_Gvsp_HB_YUV422_Packed, PixelType_Gvsp_HB_YUV422_YUYV_Packed,
        PixelType_Gvsp_HB_BayerGR8, PixelType_Gvsp_HB_BayerRG8,
        PixelType_Gvsp_HB_BayerGB8, PixelType_Gvsp_HB_BayerBG8,
        PixelType_Gvsp_HB_BayerRBGG8, PixelType_Gvsp_HB_BayerGB10,
        PixelType_Gvsp_HB_BayerGB10_Packed, PixelType_Gvsp_HB_BayerBG10,
        PixelType_Gvsp_HB_BayerBG10_Packed, PixelType_Gvsp_HB_BayerRG10,
        PixelType_Gvsp_HB_BayerRG10_Packed, PixelType_Gvsp_HB_BayerGR10,
        PixelType_Gvsp_HB_BayerGR10_Packed, PixelType_Gvsp_HB_BayerGB12,
        PixelType_Gvsp_HB_BayerGB12_Packed, PixelType_Gvsp_HB_BayerBG12,
        PixelType_Gvsp_HB_BayerBG12_Packed, PixelType_Gvsp_HB_BayerRG12,
        PixelType_Gvsp_HB_BayerRG12_Packed, PixelType_Gvsp_HB_BayerGR12,
        PixelType_Gvsp_HB_BayerGR12_Packed,
    )
    return enPixelType in HB_TYPES


def IsMonoPixelFormat(enPixelType=0):
    MONO_TYPES = (
        PixelType_Gvsp_Mono8, PixelType_Gvsp_Mono10, PixelType_Gvsp_Mono10_Packed,
        PixelType_Gvsp_Mono12, PixelType_Gvsp_Mono12_Packed,
        PixelType_Gvsp_Mono14, PixelType_Gvsp_Mono16,
    )
    return enPixelType in MONO_TYPES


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


def calc_reproj_error(obj_pts, img_pts, rvec, tvec):
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, CAMERA_MATRIX, DIST_COEFFS)
    proj = proj.reshape(-1, 2)
    img_pts = np.array(img_pts, dtype=np.float64).reshape(-1, 2)
    err = np.linalg.norm(proj - img_pts, axis=1)
    return float(np.mean(err))


# =========================
# 四元数工具（ArUco滤波用）
# =========================
def rotmat_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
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
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)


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
# ArUco 检测（仅 ID=1）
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

    if ids is None or len(ids) == 0:
        if ARUCO_ID in marker_kf_cache:
            marker_kf_cache[ARUCO_ID]["lost_count"] += 1
            if marker_kf_cache[ARUCO_ID]["lost_count"] > LOST_THRESHOLD:
                marker_kf_cache.pop(ARUCO_ID, None)
                marker_pose_cache.pop(ARUCO_ID, None)
                marker_rot_cache.pop(ARUCO_ID, None)
        return None

    ids_flat = ids.flatten()
    matches = np.where(ids_flat == ARUCO_ID)[0]
    if len(matches) == 0:
        if ARUCO_ID in marker_kf_cache:
            marker_kf_cache[ARUCO_ID]["lost_count"] += 1
            if marker_kf_cache[ARUCO_ID]["lost_count"] > LOST_THRESHOLD:
                marker_kf_cache.pop(ARUCO_ID, None)
                marker_pose_cache.pop(ARUCO_ID, None)
                marker_rot_cache.pop(ARUCO_ID, None)
        return None

    raw_corners = corners[matches[0]].reshape(4, 2)

    s = ARUCO_SIZE
    obj_pts = np.array([
        [-s/2,  s/2, 0],
        [ s/2,  s/2, 0],
        [ s/2, -s/2, 0],
        [-s/2, -s/2, 0],
    ], dtype=np.float64)

    filtered_corners = raw_corners.copy()
    if USE_KALMAN:
        if ARUCO_ID not in marker_kf_cache:
            marker_kf_cache[ARUCO_ID] = {"kf": init_kalman_filter(raw_corners), "lost_count": 0}
        else:
            marker_kf_cache[ARUCO_ID]["lost_count"] = 0
            filtered_corners = apply_kalman_filter(marker_kf_cache[ARUCO_ID]["kf"], raw_corners)

    corners_subpix = filtered_corners.astype(np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(gray_blur, corners_subpix, winSize=(5, 5), zeroZone=(-1, -1),
                     criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    refined_corners = corners_subpix.reshape(4, 2).astype(np.float64)

    # PnP
    use_guess = ARUCO_ID in marker_pose_cache
    rvec_g = marker_pose_cache[ARUCO_ID]["rvec"].copy() if use_guess else None
    tvec_g = marker_pose_cache[ARUCO_ID]["tvec"].copy() if use_guess else None

    best = None
    for flag in [cv2.SOLVEPNP_IPPE_SQUARE, cv2.SOLVEPNP_ITERATIVE]:
        try:
            if use_guess:
                ok, r, t = cv2.solvePnP(obj_pts, refined_corners, CAMERA_MATRIX, DIST_COEFFS,
                                         rvec=rvec_g, tvec=tvec_g,
                                         useExtrinsicGuess=True, flags=flag)
            else:
                ok, r, t = cv2.solvePnP(obj_pts, refined_corners, CAMERA_MATRIX, DIST_COEFFS, flags=flag)
            if ok:
                err = calc_reproj_error(obj_pts, refined_corners, r, t)
                if best is None or err < best[0]:
                    best = (err, r, t)
        except Exception:
            pass

    if best is None:
        return None

    reproj_err, rvec, tvec = best
    R, _ = cv2.Rodrigues(rvec)

    # 四元数 EMA 滤波
    q_new = rotmat_to_quat(R)
    if ARUCO_ID not in marker_rot_cache:
        marker_rot_cache[ARUCO_ID] = q_new.copy()
        q_filt = q_new.copy()
    else:
        q_filt = quat_slerp(marker_rot_cache[ARUCO_ID], q_new, 0.35)
        marker_rot_cache[ARUCO_ID] = q_filt
    R_filt = quat_to_rotmat(q_filt)
    rvec, _ = cv2.Rodrigues(R_filt)

    t_prev = marker_pose_cache[ARUCO_ID].get("t_filt", tvec.flatten()) if use_guess else tvec.flatten()
    t_filt = 0.6 * t_prev + 0.4 * tvec.flatten()
    tvec = t_filt.reshape(3, 1)

    marker_pose_cache[ARUCO_ID] = {"rvec": rvec.copy(), "tvec": tvec.copy(), "t_filt": t_filt}

    euler = euler_from_rotmat_xyz(R_filt)
    return {
        "corners": refined_corners,
        "rvec": rvec,
        "tvec": tvec,
        "euler": euler,
        "reproj_err": reproj_err,
    }


# =========================
# 黑方块检测
# =========================
def sort_corners_clockwise(pts):
    """将4个角点排列为顺时针从左上开始的顺序"""
    pts = np.array(pts, dtype=np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    order = np.argsort(angles)
    pts_sorted = pts[order]
    # 找到最左上的点（x+y最小）作为起点
    lefttop_idx = np.argmin(pts_sorted[:, 0] + pts_sorted[:, 1])
    pts_sorted = np.roll(pts_sorted, -lefttop_idx, axis=0)
    return pts_sorted


def detect_black_square(gray, debug=False):
    """
    检测纯黑方块，返回所有PnP候选解列表。
    每个候选解：{'perm': int, 'ippe_idx': int, 'rvec': ndarray, 'tvec': ndarray,
                 'euler': ndarray, 'reproj_err': float, 'corners': ndarray}
    同时返回 debug_imgs 字典（当 debug=True 时填充）
    """
    s = SQUARE_SIZE
    h, w = gray.shape[:2]

    # 黑方块的3D角点（物体坐标系，Z朝上）
    obj_pts = np.array([
        [-s/2, -s/2, 0],
        [ s/2, -s/2, 0],
        [ s/2,  s/2, 0],
        [-s/2,  s/2, 0],
    ], dtype=np.float64)

    debug_imgs = {}

    # ---- 阈值化 ----
    # 方法1：自适应二值化（检出暗区）
    bin_adapt = cv2.adaptiveThreshold(gray, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 51, 10)
    # 方法2：Otsu阈值
    _, bin_otsu = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 取两者的并集（更宽松地检出黑色区域）
    bin_combined = cv2.bitwise_or(bin_adapt, bin_otsu)

    # 形态学闭运算填充内部小洞
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bin_closed = cv2.morphologyEx(bin_combined, cv2.MORPH_CLOSE, kernel)

    if debug:
        debug_imgs['thresh'] = bin_closed.copy()

    # ---- 轮廓检测 ----
    contours, _ = cv2.findContours(bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 面积范围估算：1.5cm 方块在 ~30cm 距离处约 80×80 像素
    # 允许较大范围：像素面积 200~80000
    AREA_MIN = 200
    AREA_MAX = 80000
    ASPECT_MIN = 0.75
    ASPECT_MAX = 1.33
    CONVEXITY_MIN = 0.85
    INTERIOR_GRAY_MAX = 60

    candidate_contours = []
    debug_contour_img = None
    if debug:
        debug_contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < AREA_MIN or area > AREA_MAX:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4:
            continue

        # 长宽比
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw < 1 or rh < 1:
            continue
        aspect = min(rw, rh) / max(rw, rh)
        if aspect < ASPECT_MIN or aspect > ASPECT_MAX:
            continue

        # 凸性
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area < 1:
            continue
        convexity = area / hull_area
        if convexity < CONVEXITY_MIN:
            continue

        # 内部灰度
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        mean_val = cv2.mean(gray, mask=mask)[0]
        if mean_val > INTERIOR_GRAY_MAX:
            continue

        pts = approx.reshape(4, 2).astype(np.float32)
        candidate_contours.append(pts)

        if debug and debug_contour_img is not None:
            cv2.drawContours(debug_contour_img, [approx], -1, (0, 255, 0), 2)

    if debug:
        debug_imgs['contours'] = debug_contour_img

    if not candidate_contours:
        return None, None, debug_imgs

    # 取面积最大的候选（最接近预期的黑方块）
    # 若有多个，按面积降序，取最大
    def contour_area_pts(pts):
        hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.float32))
        return cv2.contourArea(hull)

    candidate_contours.sort(key=contour_area_pts, reverse=True)
    best_pts = candidate_contours[0]

    # ---- 角点亚像素精化 ----
    corners_sp = best_pts.reshape(-1, 1, 2).astype(np.float32)
    cv2.cornerSubPix(gray, corners_sp, winSize=(5, 5), zeroZone=(-1, -1),
                     criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    corners_refined = corners_sp.reshape(4, 2)

    # ---- 角点排序（基准排列）----
    corners_base = sort_corners_clockwise(corners_refined)

    # ---- PnP 求解（4种循环排列 × IPPE 2解 = 最多8候选）----
    candidates = []
    for perm in range(4):
        img_pts = np.roll(corners_base, -perm, axis=0).astype(np.float64)

        try:
            retval, rvecs, tvecs, errors = cv2.solvePnPGeneric(
                obj_pts, img_pts, CAMERA_MATRIX, DIST_COEFFS,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
        except Exception:
            continue

        if not retval or rvecs is None:
            continue

        for ippe_idx, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
            t = tvec.flatten()
            if t[2] <= 0:
                continue  # 只保留相机前方

            R, _ = cv2.Rodrigues(rvec)
            euler = euler_from_rotmat_xyz(R)
            reproj_err = calc_reproj_error(obj_pts, img_pts, rvec, tvec)

            candidates.append({
                'perm': perm,
                'ippe_idx': ippe_idx,
                'rvec': rvec.copy(),
                'tvec': tvec.copy(),
                'euler': euler,
                'reproj_err': reproj_err,
                'corners': corners_base.copy(),
                'img_pts': img_pts.copy(),
            })

    if not candidates:
        return corners_base, [], debug_imgs

    return corners_base, candidates, debug_imgs


# =========================
# 保存功能
# =========================
def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)


def save_frame_and_poses(frame, aruco_data, sq_corners, sq_candidates):
    global saved_count
    ensure_dir(IMAGE_DIR)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    img_path = os.path.join(IMAGE_DIR, f"{saved_count:04d}_{ts}.png")
    cv2.imwrite(img_path, frame)

    txt_path = os.path.join(IMAGE_DIR, f"{saved_count:04d}_{ts}_poses.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"# Frame {saved_count} - {ts}\n")

        if aruco_data is not None:
            t = aruco_data['tvec'].flatten()
            e = aruco_data['euler']
            f.write(f"\n[ArUco ID=1 {ARUCO_SIZE*100:.1f}cm] reproj={aruco_data['reproj_err']:.3f}px\n")
            f.write(f"  tvec(m): X={t[0]:.6f} Y={t[1]:.6f} Z={t[2]:.6f}\n")
            f.write(f"  euler(XYZ deg): {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}\n")
        else:
            f.write("\n[ArUco ID=1] NOT DETECTED\n")

        f.write(f"\n[BlackSquare] size={SQUARE_SIZE*100:.1f}cm candidates={len(sq_candidates) if sq_candidates else 0}\n")
        if sq_candidates:
            for i, c in enumerate(sq_candidates):
                t = c['tvec'].flatten()
                e = c['euler']
                f.write(f"  Candidate {i}: perm={c['perm']} ippe={c['ippe_idx']} "
                        f"reproj={c['reproj_err']:.3f}px\n")
                f.write(f"    tvec(m): X={t[0]:.6f} Y={t[1]:.6f} Z={t[2]:.6f}\n")
                f.write(f"    euler(XYZ deg): {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}\n")

    saved_count += 1
    print(f"💾 保存: {img_path}  {txt_path}")


def clear_saved():
    global saved_count
    if os.path.exists(IMAGE_DIR):
        shutil.rmtree(IMAGE_DIR)
        print(f"🗑️  已清空目录: {IMAGE_DIR}/")
    saved_count = 0


def print_candidates(aruco_data, sq_candidates):
    print("\n" + "="*60)
    if aruco_data is not None:
        t = aruco_data['tvec'].flatten()
        e = aruco_data['euler']
        print(f"[ArUco ID=1] reproj={aruco_data['reproj_err']:.3f}px")
        print(f"  tvec(m): X={t[0]:.4f} Y={t[1]:.4f} Z={t[2]:.4f}")
        print(f"  euler(XYZ deg): {e[0]:.2f} {e[1]:.2f} {e[2]:.2f}")
    else:
        print("[ArUco ID=1] 未检测到")

    if sq_candidates:
        print(f"\n[BlackSquare] {len(sq_candidates)} 个候选解:")
        for i, c in enumerate(sq_candidates):
            t = c['tvec'].flatten()
            e = c['euler']
            print(f"  #{i} perm={c['perm']} ippe={c['ippe_idx']} reproj={c['reproj_err']:.3f}px")
            print(f"     tvec(m): X={t[0]:.4f} Y={t[1]:.4f} Z={t[2]:.4f}")
            print(f"     euler(XYZ deg): {e[0]:.2f} {e[1]:.2f} {e[2]:.2f}")
    else:
        print("\n[BlackSquare] 未检测到")
    print("="*60)


# =========================
# 可视化
# =========================
def draw_text_bg(img, text, pos, font, scale, color, thickness=1):
    """带黑色背景的文字（提高可读性）"""
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x-2, y-th-2), (x+tw+2, y+baseline+2), (0, 0, 0), -1)
    cv2.putText(img, text, pos, font, scale, color, thickness)


def visualize(frame, aruco_data, sq_corners, sq_candidates, debug_vis, debug_imgs):
    vis = frame.copy()
    h, w = vis.shape[:2]

    info_y = 30

    # ---- ArUco 可视化 ----
    if aruco_data is not None:
        corners = aruco_data['corners'].astype(int)
        rvec = aruco_data['rvec']
        tvec = aruco_data['tvec']
        euler = aruco_data['euler']
        reproj = aruco_data['reproj_err']
        t = tvec.flatten()

        cv2.polylines(vis, [corners], True, (0, 255, 0), LINE_THICKNESS)
        for j, (x, y) in enumerate(corners):
            cv2.circle(vis, (x, y), CORNER_RADIUS, (0, 200, 0), -1)

        center = (int(np.mean(corners[:, 0])), int(np.mean(corners[:, 1])))
        cv2.putText(vis, f"ArUco1", (center[0]-25, center[1]),
                    FONT, FONT_SCALE_MID, (0, 255, 0), LINE_THICKNESS)
        cv2.drawFrameAxes(vis, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec, ARUCO_SIZE/2, LINE_THICKNESS)

        draw_text_bg(vis, f"[ArUco ID=1] reproj={reproj:.2f}px",
                     (15, info_y), FONT, FONT_SCALE_SMALL, (0, 255, 0))
        info_y += 22
        draw_text_bg(vis, f"  t(m): X={t[0]:.4f} Y={t[1]:.4f} Z={t[2]:.4f}",
                     (15, info_y), FONT, FONT_SCALE_SMALL, (180, 255, 180))
        info_y += 22
        draw_text_bg(vis, f"  Euler: {euler[0]:.1f} {euler[1]:.1f} {euler[2]:.1f} deg",
                     (15, info_y), FONT, FONT_SCALE_SMALL, (180, 255, 180))
        info_y += 30

    # ---- 黑方块可视化 ----
    if sq_corners is not None:
        corners_i = sq_corners.astype(int)
        cv2.polylines(vis, [corners_i], True, (0, 255, 0), LINE_THICKNESS)
        for j, (x, y) in enumerate(corners_i):
            cv2.circle(vis, (x, y), CORNER_RADIUS+1, (255, 255, 0), -1)
            cv2.putText(vis, str(j), (x+6, y-6), FONT, FONT_SCALE_SMALL, (255, 255, 0), 1)

    # 检测 tvec 是否相同（只有旋转歧义）
    same_pos = False
    if sq_candidates and len(sq_candidates) >= 2:
        tvecs = [c['tvec'].flatten() for c in sq_candidates]
        max_tdiff = max(np.linalg.norm(tvecs[i] - tvecs[0]) for i in range(1, len(tvecs)))
        same_pos = max_tdiff < 0.001  # 1mm 以内认为位置相同

    if sq_candidates:
        for i, cand in enumerate(sq_candidates):
            color = CANDIDATE_COLORS[i % len(CANDIDATE_COLORS)]
            rvec = cand['rvec']
            tvec = cand['tvec']
            euler = cand['euler']
            t = tvec.flatten()
            reproj = cand['reproj_err']

            # 坐标轴
            cv2.drawFrameAxes(vis, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec,
                              SQUARE_SIZE/2, 1)

            # 右侧信息面板
            px = w - 370
            py = 30 + i * 100
            label = f"#{i} perm={cand['perm']} ippe={cand['ippe_idx']}"
            draw_text_bg(vis, label, (px, py), FONT, FONT_SCALE_SMALL, color)
            py += 22
            draw_text_bg(vis, f"  reproj={reproj:.2f}px", (px, py), FONT, FONT_SCALE_SMALL, color)
            py += 22
            draw_text_bg(vis, f"  t: {t[0]:.3f},{t[1]:.3f},{t[2]:.3f}m",
                         (px, py), FONT, FONT_SCALE_SMALL, color)
            py += 22
            draw_text_bg(vis, f"  E: {euler[0]:.1f},{euler[1]:.1f},{euler[2]:.1f}deg",
                         (px, py), FONT, FONT_SCALE_SMALL, color)

        if same_pos:
            draw_text_bg(vis, "[位置相同，方向歧义]",
                         (w//2 - 120, h - 80), FONT, FONT_SCALE_MID, (0, 255, 255), LINE_THICKNESS)

    elif sq_corners is None:
        draw_text_bg(vis, "[BlackSquare] 未检测到",
                     (15, info_y), FONT, FONT_SCALE_SMALL, (0, 100, 255))
    else:
        draw_text_bg(vis, "[BlackSquare] 检测到轮廓但PnP失败",
                     (15, info_y), FONT, FONT_SCALE_SMALL, (0, 100, 255))

    # 状态栏
    kalman_str = "ON" if USE_KALMAN else "OFF"
    n_sq = len(sq_candidates) if sq_candidates else 0
    draw_text_bg(vis, f"Kalman:{kalman_str} | SquareSize:{SQUARE_SIZE*100:.1f}cm | Candidates:{n_sq} | Saved:{saved_count}",
                 (10, h-40), FONT, FONT_SCALE_SMALL, (200, 200, 200))
    draw_text_bg(vis, "s=Save  c=Clear  p=Print  d=Debug  q=Quit",
                 (10, h-18), FONT, FONT_SCALE_SMALL, (180, 180, 180))

    # debug 视图
    if debug_vis and debug_imgs:
        panels = []
        for key in ['thresh', 'contours']:
            img = debug_imgs.get(key)
            if img is not None:
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                # 缩小到 1/4 高度
                dh = h // 4
                dw = int(img.shape[1] * dh / img.shape[0])
                panels.append(cv2.resize(img, (dw, dh)))
        if panels:
            x_off = 0
            for panel in panels:
                ph, pw = panel.shape[:2]
                vis[h-ph:h, x_off:x_off+pw] = panel
                x_off += pw

    return vis


# =========================
# 主循环
# =========================
def main():
    global DEBUG_VIS

    print("📷 正在初始化海康相机...")
    cam, hThreadHandle = init_hikvision_camera()
    if cam is None:
        print("❌ 海康相机初始化失败")
        return

    print("\n✅ 相机初始化成功！")
    print(f"   Kalman滤波: {USE_KALMAN}")
    print(f"   黑方块边长: {SQUARE_SIZE*100:.1f}cm")
    print(f"   图片目录: {IMAGE_DIR}/")
    print("\n键盘操作:")
    print("   s: 保存当前帧 + 所有候选解位姿")
    print("   c: 清除保存的文件")
    print("   p: 终端打印当前候选解")
    print("   d: 切换debug可视化")
    print("   q / ESC: 退出")

    win = "黑方块+ArUco联合检测 (V1)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    aruco_data = None
    sq_corners = None
    sq_candidates = []
    debug_imgs = {}

    while True:
        with g_frame_lock:
            frame = g_latest_frame.copy() if g_latest_frame is not None else None

        if frame is None:
            if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                break
            continue

        raw_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ArUco 检测
        try:
            aruco_data = detect_aruco(frame)
        except Exception as e:
            aruco_data = None
            if DEBUG_VIS:
                print(f"⚠️  ArUco检测异常: {e}")

        # 黑方块检测
        try:
            sq_corners, sq_candidates, debug_imgs = detect_black_square(gray, debug=DEBUG_VIS)
        except Exception as e:
            sq_corners, sq_candidates, debug_imgs = None, [], {}
            if DEBUG_VIS:
                print(f"⚠️  黑方块检测异常: {e}")

        vis = visualize(frame, aruco_data, sq_corners, sq_candidates, DEBUG_VIS, debug_imgs)
        cv2.imshow(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            print("📤 退出")
            break
        elif key == ord('s'):
            save_frame_and_poses(raw_frame, aruco_data, sq_corners, sq_candidates or [])
        elif key == ord('c'):
            clear_saved()
        elif key == ord('p'):
            print_candidates(aruco_data, sq_candidates)
        elif key == ord('d'):
            DEBUG_VIS = not DEBUG_VIS
            print(f"🔍 Debug可视化: {'ON' if DEBUG_VIS else 'OFF'}")

    cv2.destroyAllWindows()
    release_hikvision_camera(cam, hThreadHandle)
    print("✅ 退出完成")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 程序异常: {type(e).__name__} - {e}")
        traceback.print_exc()
        sys.exit(1)
