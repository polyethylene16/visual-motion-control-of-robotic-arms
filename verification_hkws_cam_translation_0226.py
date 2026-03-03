"""
纯平移验证（使用 ID=0 marker）
不使用手眼标定

验证：
- 全部 C(5,2)=10 组距离
- 输出绝对误差(mm) + 相对误差(%)
- 输出相机相对旋转角（应接近0°）
单位：m
"""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_T(pose, euler_order='ZYX'):
    x, y, z, rx, ry, rz = pose
    T = np.eye(4)
    T[:3, 3] = [x, y, z]

    if euler_order == 'ZYX':
        R = Rotation.from_euler('ZYX', [rz, ry, rx], degrees=True).as_matrix()
    else:
        R = Rotation.from_euler('XYZ', [rx, ry, rz], degrees=True).as_matrix()

    T[:3, :3] = R
    return T


def relative_T_from_cam_from_target(T_ci_t, T_cj_t):
    return T_ci_t @ np.linalg.inv(T_cj_t)


def rot_angle_deg(R_mat):
    rotvec = Rotation.from_matrix(R_mat).as_rotvec()
    return np.degrees(np.linalg.norm(rotvec))


# ===============================
# 1️⃣  纯平移段 tool 位姿
# ===============================
base_from_tool_list = [
    [-0.709789,-0.323526,0.173084,169.9962,26.8689,-11.7212],
    [-0.705078,-0.322729,0.181869,169.9962,26.8689,-11.7212],
    [-0.702723,-0.322331,0.186262,169.9962,26.8689,-11.7212],
    [-0.698355,-0.323237,0.184002,169.9962,26.8689,-11.7212],
    [-0.699587,-0.333039,0.185551,169.9962,26.8689,-11.7212],
]

# ===============================
# 2️⃣  ID=0 对应前5帧
# ===============================
cam_from_target_list = [
    [-0.019574,-0.019084,0.400138,145.9907,2.3636,173.4123],
    [-0.021235,-0.018691,0.410298,146.3206,2.2877,173.2936],
    [-0.021942,-0.018267,0.414476,146.1575,2.2615,173.4298],
    [-0.021747,-0.020511,0.414158,147.1207,2.3486,173.3598],
    [-0.011811,-0.020540,0.416136,147.5184,2.2076,173.3883],
]

# ===============================
# 转矩阵
# ===============================
T_tool = [pose_to_T(p) for p in base_from_tool_list]
T_cam_target = [pose_to_T(p) for p in cam_from_target_list]

n = len(T_tool)

abs_errs = []
rel_errs = []
rot_errs = []

print("="*80)
print("使用 ID=0 的 10 组纯平移验证")
print("="*80)

idx = 0
for i in range(n):
    for j in range(i+1, n):
        idx += 1

        # tool距离
        p_i = T_tool[i][:3,3]
        p_j = T_tool[j][:3,3]
        d_tool = np.linalg.norm(p_j - p_i)

        # cam距离
        T_ci_cj = relative_T_from_cam_from_target(T_cam_target[i], T_cam_target[j])
        d_cam = np.linalg.norm(T_ci_cj[:3,3])

        abs_err = abs(d_cam - d_tool)
        rel_err = abs_err / d_tool

        rot_angle = rot_angle_deg(T_ci_cj[:3,:3])

        abs_errs.append(abs_err)
        rel_errs.append(rel_err)
        rot_errs.append(rot_angle)

        print(f"[{idx:02d}] pair ({i}->{j})")
        print(f"  d_tool = {d_tool:.6f} m")
        print(f"  d_cam  = {d_cam:.6f} m")
        print(f"  abs_err= {abs_err*1000:.3f} mm")
        print(f"  rel_err= {rel_err*100:.3f} %")
        print(f"  cam_rel_rot_angle = {rot_angle:.6f} deg")
        print("-"*80)

print("="*80)
print("统计结果")
print(f"Mean abs err = {np.mean(abs_errs)*1000:.3f} mm")
print(f"Max  abs err = {np.max(abs_errs)*1000:.3f} mm")
print(f"Mean rel err = {np.mean(rel_errs)*100:.3f} %")
print(f"Max  rel err = {np.max(rel_errs)*100:.3f} %")
print(f"Max cam relative rotation = {np.max(rot_errs):.6f} deg")
print("="*80)
