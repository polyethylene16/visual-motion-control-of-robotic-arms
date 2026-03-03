import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_T(pose, euler_order='ZYX'):
    """
    pose: [x, y, z, rx, ry, rz], unit: m / deg
    euler_order:
      - 'ZYX': use Rotation.from_euler('ZYX', [rz, ry, rx])  (match your previous convention)
      - 'XYZ': use Rotation.from_euler('XYZ', [rx, ry, rz])
    """
    x, y, z, rx, ry, rz = pose
    T = np.eye(4, dtype=float)
    T[:3, 3] = [x, y, z]

    if euler_order == 'ZYX':
        Rm = Rotation.from_euler('ZYX', [rz, ry, rx], degrees=True).as_matrix()
    elif euler_order == 'XYZ':
        Rm = Rotation.from_euler('XYZ', [rx, ry, rz], degrees=True).as_matrix()
    else:
        raise ValueError(f"Unsupported euler_order: {euler_order}")

    T[:3, :3] = Rm
    return T


def rel_cam_T(T_ci_t, T_cj_t):
    """
    ^Ci T_Cj = ^Ci T_T * inv(^Cj T_T)
    """
    return T_ci_t @ np.linalg.inv(T_cj_t)


def angle_deg_from_R(Rm):
    """
    theta = ||log(R)||, computed via rotvec norm
    """
    return np.degrees(np.linalg.norm(Rotation.from_matrix(Rm).as_rotvec()))


def summarize(arr, name, unit="deg"):
    arr = np.asarray(arr, dtype=float)
    print(f"{name}:")
    print(f"  mean = {arr.mean():.6f} {unit}")
    if arr.size > 1:
        print(f"  std  = {arr.std(ddof=1):.6f} {unit}")
    else:
        print("  std  = N/A")
    print(f"  max  = {arr.max():.6f} {unit}")
    print(f"  min  = {arr.min():.6f} {unit}")


def main():
    robot_euler_order = 'ZYX'
    cam_euler_order = 'ZYX'

    # ============================================================
    # 原始数据：base_from_end（11条）
    # ============================================================
    base_from_end_all = [
        [-0.709789, -0.323526, 0.173084, 169.9962, 26.8689, -11.7212],
        [-0.705078, -0.322729, 0.181869, 169.9962, 26.8689, -11.7212],
        [-0.702723, -0.322331, 0.186262, 169.9962, 26.8689, -11.7212],
        [-0.698355, -0.323237, 0.184002, 169.9962, 26.8689, -11.7212],
        [-0.699587, -0.333039, 0.185551, 169.9962, 26.8689, -11.7212],
        [-0.699587, -0.333039, 0.185551, 167.5618, 25.8951, -17.1962],
        [-0.699587, -0.333039, 0.185551, 161.9858, 25.8951, -17.1962],
        [-0.699587, -0.333039, 0.185551, 159.7738, 24.2562, -22.4121],
        [-0.699587, -0.333039, 0.185551, 158.8896, 28.9349, -24.3852],
        [-0.696788, -0.332330, 0.189634, 161.5843, 30.6269, -18.9636],
        [-0.698059, -0.330224, 0.196263, 161.5843, 30.6269, -18.9636],
    ]

    # ============================================================
    # 原始数据：ID=0 array (10cm)（11条）
    # ============================================================
    cam_from_target_id0_all = [
        [-0.019574, -0.019084, 0.400138, 145.9907,  2.3636, 173.4123],
        [-0.021235, -0.018691, 0.410298, 146.3206,  2.2877, 173.2936],
        [-0.021942, -0.018267, 0.414476, 146.1575,  2.2615, 173.4298],
        [-0.021747, -0.020511, 0.414158, 147.1207,  2.3486, 173.3598],
        [-0.011811, -0.020540, 0.416136, 147.5184,  2.2076, 173.3883],
        [-0.025713, -0.025532, 0.413859, 146.7060,  2.3665, 168.4464],
        [ 0.031711, -0.025713, 0.414513, 147.7813, -3.2542, 168.0978],
        [ 0.017110, -0.034464, 0.412670, 146.8966, -3.2623, 163.2173],
        [ 0.015910,  0.016861, 0.423531, 151.7036, -1.7809, 162.2677],
        [ 0.025067,  0.025407, 0.429688, 152.5152, -1.9294, 167.2860],
        [ 0.024298,  0.030716, 0.433979, 152.4511, -1.8804, 167.2338],
    ]

    # ============================================================
    # 选取“位置不动，只动角度”的段：base_from_end 第 5~9 行
    # （按你描述：xyz固定为 -0.699587,-0.333039,0.185551 的这5条）
    # 这里用索引 [4:9]（Python右开区间）对应第5-9行
    # ============================================================
    start_idx = 4
    end_idx = 9  # not included

    base_from_tool_list = base_from_end_all[start_idx:end_idx]
    cam_from_target_list = cam_from_target_id0_all[start_idx:end_idx]

    assert len(base_from_tool_list) == 5 and len(cam_from_target_list) == 5

    # ============================================================
    # Sanity check：tool 平移是否真的不动
    # ============================================================
    tool_positions = np.array([p[:3] for p in base_from_tool_list], dtype=float)
    tool_pos_drift = np.linalg.norm(tool_positions - tool_positions[0], axis=1)
    max_drift_m = tool_pos_drift.max()

    # ============================================================
    # 转矩阵
    # ============================================================
    T_tool = [pose_to_T(p, robot_euler_order) for p in base_from_tool_list]
    T_ct = [pose_to_T(p, cam_euler_order) for p in cam_from_target_list]

    # ============================================================
    # 全 10 组 pairwise 旋转统计（不依赖手眼）
    # ============================================================
    theta_tool_list = []
    theta_cam_list = []
    abs_err_list = []

    print("=" * 110)
    print("纯旋转一致性验证（ID=0, 位置不动段，5帧 -> 10组）")
    print(f"Selected index range: [{start_idx}:{end_idx}]  (base_from_end & ID0 aligned by index)")
    print(f"Max tool position drift in this segment = {max_drift_m:.6e} m  ({max_drift_m*1000:.3f} mm)")
    print(f"robot_euler_order={robot_euler_order}, cam_euler_order={cam_euler_order}")
    print("Metric: theta_tool vs theta_cam, abs_err = |theta_cam - theta_tool|  (coordinate-frame invariant)")
    print("=" * 110)

    n = len(T_tool)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            idx += 1

            # tool 相对旋转
            R_tool_rel = T_tool[j][:3, :3] @ T_tool[i][:3, :3].T
            theta_tool = angle_deg_from_R(R_tool_rel)

            # cam 相对旋转（由 marker 反推相机相对运动）
            T_ci_cj = rel_cam_T(T_ct[i], T_ct[j])
            R_cam_rel = T_ci_cj[:3, :3]
            theta_cam = angle_deg_from_R(R_cam_rel)

            abs_err = abs(theta_cam - theta_tool)

            theta_tool_list.append(theta_tool)
            theta_cam_list.append(theta_cam)
            abs_err_list.append(abs_err)

            print(f"[{idx:02d}] pair ({i}->{j})")
            print(f"  theta_tool = {theta_tool:.6f} deg")
            print(f"  theta_cam  = {theta_cam:.6f} deg")
            print(f"  abs_err    = {abs_err:.6f} deg")
            print("-" * 110)

    print("=" * 110)
    print("统计汇总（10组）")
    summarize(theta_tool_list, "theta_tool", "deg")
    summarize(theta_cam_list, "theta_cam", "deg")
    summarize(abs_err_list, "abs_err_theta = |theta_cam-theta_tool|", "deg")
    print("=" * 110)

    # 可选：给一个简单 PASS/FAIL（你可以按你的系统噪声改）
    thr_mean = 0.2   # deg
    thr_max = 0.5    # deg
    mean_err = float(np.mean(abs_err_list))
    max_err = float(np.max(abs_err_list))
    print("判定（可调阈值）:")
    print(f"  mean_abs_err < {thr_mean} deg, max_abs_err < {thr_max} deg")
    print(f"  => {'✅ PASS' if (mean_err < thr_mean and max_err < thr_max) else '⚠️ FAIL / CHECK'}")


if __name__ == "__main__":
    main()
