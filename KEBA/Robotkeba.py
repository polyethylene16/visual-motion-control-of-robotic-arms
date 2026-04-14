
import numpy as np
import ctypes

#keba正逆运动学测试脚本

def main():
# 加载编译好的C共享库
    robotKeBa = ctypes.CDLL("/home/nvidia/KEBA/RobotControlkeba.so")

    robotKeBa.JnttoZYX.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
    ]
    # 定义和C完全一致的结构体 =====================
    class EulerAngles2(ctypes.Structure):
        # 字段顺序、类型必须和C一模一样！
        _fields_ = [
            ("X", ctypes.c_double),   # C int → ctypes.c_int
            ("Y", ctypes.c_double),
            ("Z", ctypes.c_double),
            ("roll", ctypes.c_double),
            ("pitch", ctypes.c_double),
            ("yaw", ctypes.c_double)
        ]
    class JntAngle(ctypes.Structure):
        # 字段顺序、类型必须和C一模一样！
        _fields_ = [
            ("J0", ctypes.c_double),   # C int → ctypes.c_int
            ("J1", ctypes.c_double),
            ("J2", ctypes.c_double),
            ("J3", ctypes.c_double),
            ("J4", ctypes.c_double),
            ("J5", ctypes.c_double)
        ]
    robotKeBa.JnttoZYX.restype= EulerAngles2

    J0 = 10.0
    J1 = 20.0
    J2 = 5.0
    J3 = 20.0
    J4 = 20.0
    J5 = 40.0

    out_matraix = np.zeros((6,1),dtype=np.float64,order="C")

    pose = robotKeBa.JnttoZYX(J0,J1,J2,J3,J4,J5,out_matraix)
    print(f"ZYX笛卡尔位姿：x = {pose.X}, y = {pose.Y},z = {pose.Z},roll = {pose.roll},pitch = {pose.pitch},yaw = {pose.yaw}")

    robotKeBa.ZYXtoJntAngle.argtypes = [
        ctypes.POINTER(EulerAngles2),
        ctypes.POINTER(JntAngle)
    ]
    robotKeBa.ZYXtoJntAngle.restype = JntAngle

    pose_input = EulerAngles2()
    pose_input.X = pose.X
    pose_input.Y = pose.Y
    pose_input.Z = pose.Z
    pose_input.roll = pose.roll
    pose_input.pitch = pose.pitch
    pose_input.yaw = pose.yaw

    curr = JntAngle()
    curr.J0 = 10.0
    curr.J1 = 20.0
    curr.J2 = 5.0
    curr.J3 = 20.0
    curr.J4 = 20.0
    curr.J5 = 40.0

    result = JntAngle()
    result = robotKeBa.ZYXtoJntAngle(ctypes.byref(pose_input),ctypes.byref(curr))
    print(f"计算关节角：J0 = {result.J0}, J1 = {result.J1},J2 = {result.J2},J3 = {result.J3},J4 = {result.J4},J5 = {result.J5}")
   

if __name__ == "__main__":
    main()
