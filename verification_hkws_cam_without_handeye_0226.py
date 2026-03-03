"""
One script: verify both Translation and Rotation consistency (ID=0 marker), no hand-eye needed.

Data:
- base_from_end_all: robot pose in base [x,y,z,rx,ry,rz] (m, deg)
- cam_from_target_id0_all: camera pose of target [x,y,z,rx,ry,rz] in camera frame (m, deg)

Segments (by index, aligned):
- Translation segment: [0:11) -> robot only translates (angles constant)  => indices 0..10 (11 poses)
- Rotation segment:    [11:19)-> robot position constant, only angles change => indices 11..18 (8 poses)
"""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_T(pose, euler_order='ZYX'):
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


def rel_cam_T_from_cam_from_target(T_ci_t, T_cj_t):
    # ^Ci T_Cj = ^Ci T_T * inv(^Cj T_T)
    return T_ci_t @ np.linalg.inv(T_cj_t)


def rot_angle_deg_from_R(R_mat):
    rotvec = Rotation.from_matrix(R_mat).as_rotvec()
    return np.degrees(np.linalg.norm(rotvec))


def summarize(arr, name, unit=""):
    arr = np.asarray(arr, dtype=float)
    print(f"{name}:")
    print(f"  mean = {arr.mean():.6f} {unit}".rstrip())
    if arr.size > 1:
        print(f"  std  = {arr.std(ddof=1):.6f} {unit}".rstrip())
    else:
        print("  std  = N/A")
    print(f"  max  = {arr.max():.6f} {unit}".rstrip())
    print(f"  min  = {arr.min():.6f} {unit}".rstrip())


def verify_translation(base_from_tool_list, cam_from_target_list, euler_order_tool='ZYX', euler_order_cam='ZYX'):
    """
    Pairwise (C(n,2)) translation-distance consistency.
    """
    assert len(base_from_tool_list) == len(cam_from_target_list) and len(base_from_tool_list) >= 2
    n = len(base_from_tool_list)

    T_tool = [pose_to_T(p, euler_order_tool) for p in base_from_tool_list]
    T_ct = [pose_to_T(p, euler_order_cam) for p in cam_from_target_list]

    abs_errs_m = []
    rel_errs = []
    cam_rel_rot_deg = []

    print("=" * 100)
    print(f"[Translation] n={n}, pairs={n*(n-1)//2}")
    print("Metric: d_tool vs d_cam, abs_err(mm), rel_err(%), cam_rel_rot_angle(deg) should be ~0 for pure translation")
    print("=" * 100)

    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            idx += 1

            p_i = T_tool[i][:3, 3]
            p_j = T_tool[j][:3, 3]
            d_tool = np.linalg.norm(p_j - p_i)

            T_ci_cj = rel_cam_T_from_cam_from_target(T_ct[i], T_ct[j])
            d_cam = np.linalg.norm(T_ci_cj[:3, 3])

            abs_err = abs(d_cam - d_tool)

            # 重要：避免 d_tool=0 导致 rel_err 爆炸（你现在 summary 里那个 1e12% 就是这个）
            if d_tool < 1e-12:
                rel_err = np.nan
            else:
                rel_err = abs_err / d_tool

            rot_deg = rot_angle_deg_from_R(T_ci_cj[:3, :3])

            abs_errs_m.append(abs_err)
            rel_errs.append(rel_err)
            cam_rel_rot_deg.append(rot_deg)

            print(f"[{idx:02d}] pair ({i}->{j})")
            print(f"  d_tool = {d_tool:.6f} m")
            print(f"  d_cam  = {d_cam:.6f} m")
            print(f"  abs_err= {abs_err*1000:.3f} mm")
            if np.isnan(rel_err):
                print(f"  rel_err= N/A (d_tool=0)")
            else:
                print(f"  rel_err= {rel_err*100:.3f} %")
            print(f"  cam_rel_rot_angle = {rot_deg:.6f} deg")
            print("-" * 100)

    abs_errs_m = np.asarray(abs_errs_m)
    rel_errs = np.asarray(rel_errs)
    cam_rel_rot_deg = np.asarray(cam_rel_rot_deg)

    print("=" * 100)
    print("[Translation] Summary")
    summarize(abs_errs_m * 1000, "abs_err", "mm")
    summarize(rel_errs[np.isfinite(rel_errs)] * 100, "rel_err(valid only)", "%")
    summarize(cam_rel_rot_deg, "cam_rel_rot_angle", "deg")
    print("=" * 100)

    thr_mean_mm = 2.0
    thr_max_mm = 5.0
    thr_rot_deg = 0.3
    ok = (abs_errs_m.mean() * 1000 < thr_mean_mm) and (abs_errs_m.max() * 1000 < thr_max_mm) and (cam_rel_rot_deg.max() < thr_rot_deg)
    print("Verdict (tunable):")
    print(f"  mean_abs_err < {thr_mean_mm} mm, max_abs_err < {thr_max_mm} mm, max_cam_rel_rot < {thr_rot_deg} deg")
    print(f"  => {'✅ PASS' if ok else '⚠️ FAIL / CHECK'}")
    print()


def verify_rotation(base_from_tool_list, cam_from_target_list, euler_order_tool='ZYX', euler_order_cam='ZYX'):
    """
    Pairwise (C(n,2)) rotation-angle consistency (no hand-eye).
    We compare only angles:
      theta_tool vs theta_cam
      abs_err_theta = |theta_cam - theta_tool|
    """
    assert len(base_from_tool_list) == len(cam_from_target_list) and len(base_from_tool_list) >= 2
    n = len(base_from_tool_list)

    T_tool = [pose_to_T(p, euler_order_tool) for p in base_from_tool_list]
    T_ct = [pose_to_T(p, euler_order_cam) for p in cam_from_target_list]

    theta_tool_list = []
    theta_cam_list = []
    abs_err_theta_list = []

    tool_pos = np.array([p[:3] for p in base_from_tool_list], dtype=float)
    drift = np.linalg.norm(tool_pos - tool_pos[0], axis=1)
    max_drift_m = drift.max()

    print("=" * 100)
    print(f"[Rotation] n={n}, pairs={n*(n-1)//2}")
    print(f"Sanity: max tool position drift in this segment = {max_drift_m:.6e} m ({max_drift_m*1000:.3f} mm)")
    print("Metric: theta_tool vs theta_cam; focus on abs_err_theta = |theta_cam - theta_tool|")
    print("=" * 100)

    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            idx += 1

            R_tool_rel = T_tool[j][:3, :3] @ T_tool[i][:3, :3].T
            theta_tool = rot_angle_deg_from_R(R_tool_rel)

            T_ci_cj = rel_cam_T_from_cam_from_target(T_ct[i], T_ct[j])
            R_cam_rel = T_ci_cj[:3, :3]
            theta_cam = rot_angle_deg_from_R(R_cam_rel)

            abs_err_theta = abs(theta_cam - theta_tool)

            theta_tool_list.append(theta_tool)
            theta_cam_list.append(theta_cam)
            abs_err_theta_list.append(abs_err_theta)

            print(f"[{idx:02d}] pair ({i}->{j})")
            print(f"  theta_tool = {theta_tool:.6f} deg")
            print(f"  theta_cam  = {theta_cam:.6f} deg")
            print(f"  abs_err_theta = {abs_err_theta:.6f} deg")
            print("-" * 100)

    theta_tool_list = np.asarray(theta_tool_list)
    theta_cam_list = np.asarray(theta_cam_list)
    abs_err_theta_list = np.asarray(abs_err_theta_list)

    print("=" * 100)
    print("[Rotation] Summary")
    summarize(theta_tool_list, "theta_tool", "deg")
    summarize(theta_cam_list, "theta_cam", "deg")
    summarize(abs_err_theta_list, "abs_err_theta = |theta_cam - theta_tool|", "deg")
    print("=" * 100)

    thr_mean_deg = 0.2
    thr_max_deg = 0.5
    ok = (abs_err_theta_list.mean() < thr_mean_deg) and (abs_err_theta_list.max() < thr_max_deg)
    print("Verdict (tunable):")
    print(f"  mean_abs_err_theta < {thr_mean_deg} deg, max_abs_err_theta < {thr_max_deg} deg")
    print(f"  => {'✅ PASS' if ok else '⚠️ FAIL / CHECK'}")
    print()


def main():
    robot_euler_order = 'ZYX'
    cam_euler_order = 'ZYX'

    # -------------------------
    # base_from_end (11)
    # -------------------------
    base_from_end_all = [
    [-0.745170, -0.525959, 0.115424, 177.3437, 33.2952, -3.1054],
    [-0.745170, -0.525959, 0.125424, 177.3437, 33.2952, -3.1054],
    [-0.745170, -0.525959, 0.135424, 177.3437, 33.2952, -3.1054],
    [-0.735170, -0.525959, 0.135424, 177.3437, 33.2952, -3.1054],
    [-0.735170, -0.515959, 0.135424, 177.3437, 33.2952, -3.1054],
    [-0.745170, -0.525959, 0.125424, 177.3437, 33.2952, -3.1054],
    [-0.717667, -0.525131, 0.187172, 177.3437, 33.2952, -3.1054],
    [-0.712166, -0.524965, 0.195522, 177.3437, 33.2952, -3.1054],
    [-0.695473, -0.525871, 0.184543, 177.3437, 33.2952, -3.1054],
    [-0.695186, -0.515882, 0.184155, 177.3437, 33.2952, -3.1054],
    [-0.695761, -0.535859, 0.184930, 177.3437, 33.2952, -3.1054],
    [-0.695473, -0.525871, 0.184543, -177.5732, 33.3107, 6.1383],
    [-0.695473, -0.525871, 0.184543, -178.0318, 29.8456, 5.9959],
    [-0.695473, -0.525871, 0.184543, -178.1056, 25.6929, 5.8376],
    [-0.695473, -0.525871, 0.184543, 173.3796, 29.8359, -11.0160],
    [-0.695473, -0.525871, 0.184543, 170.2305, 32.1621, -16.8875],
    [-0.695473, -0.525871, 0.184543, 162.3047, 30.1717, -25.2431],
    [-0.695473, -0.525871, 0.184543, 156.7704, 27.9710, -31.5660],
    [-0.695473, -0.525871, 0.184543, 171.5516, 33.6471, -11.4962],
]
    # -------------------------
    # ID=0 marker (11) 10cm
    # -------------------------
    cam_from_target_id0_all = [
    [0.005629, 0.000248, 0.361919, 145.4645, 5.4381, -177.2488],
    [0.004619, 0.005843, 0.370399, 145.7266, 5.5528, -177.2430],
    [0.003564, 0.011514, 0.378151, 145.6304, 5.5368, -177.2521],
    [0.002511, 0.003475, 0.383885, 145.6309, 5.4887, -177.2333],
    [-0.007321, 0.003784, 0.382661, 145.6600, 5.5012, -177.2104],
    [0.004522, 0.006005, 0.370154, 145.6816, 5.5296, -177.2303],
    [-0.005412, 0.018842, 0.435268, 145.6709, 5.5302, -177.2380],
    [-0.007028, 0.018935, 0.445097, 145.6547, 5.5173, -177.2340],
    [-0.006503, -0.000816, 0.445725, 145.6840, 5.4912, -177.2255],
    [-0.016467, -0.001218, 0.444182, 145.7003, 5.5163, -177.2129],
    [0.003274, -0.000954, 0.447025, 145.6630, 5.5104, -177.2380],
    [0.009572, 0.010763, 0.448095, 146.7938, 5.2691, -169.4975],
    [0.015431, -0.026539, 0.440345, 143.3273, 5.4514, -169.2240],
    [0.018049, -0.069286, 0.429318, 139.3337, 6.1271, -169.0063],
    [-0.024756, -0.040588, 0.436245, 141.8206, 5.8004, 175.9716],
    [-0.037164, -0.012866, 0.441983, 144.0225, 6.0059, 171.0777],
    [-0.016688, -0.021962, 0.440970, 143.5795, 2.3616, 163.6979],
    [-0.005845, -0.030723, 0.439110, 143.4035, -0.1749, 157.7829],
    [-0.009544, -0.000001, 0.445932, 145.5700, 4.4828, 175.7679],
]
    
    # -------------------------
    # ID=1 marker (11) 1.5cm
    # -------------------------
    cam_from_target_id0_all = [
    [0.084559, 0.039906, 0.399626, 145.6712, 4.8669, -177.2156],
    [0.084675, 0.046284, 0.413580, 145.7940, 4.9169, -177.4000],
    [0.082339, 0.051312, 0.415544, 145.8648, 4.9728, -177.2557],
    [0.081365, 0.043258, 0.421746, 146.0332, 5.1311, -177.1320],
    [0.071391, 0.043584, 0.420485, 146.0991, 5.2294, -177.2136],
    [0.083350, 0.045760, 0.407549, 145.9188, 4.9164, -177.1883],
    [0.073142, 0.058728, 0.473107, 146.1679, 5.3372, -177.2090],
    [0.071475, 0.058815, 0.482974, 146.1290, 5.3249, -177.2113],
    [0.071940, 0.038805, 0.483054, 146.2217, 5.4500, -177.2412],
    [0.061826, 0.038398, 0.481258, 146.2452, 5.4045, -177.2111],
    [0.081850, 0.038652, 0.484554, 146.3060, 5.4271, -177.1994],
    [0.082422, 0.061338, 0.485364, 147.3141, 5.1237, -169.4520],
    [0.088006, 0.022331, 0.479548, 143.7380, 5.4970, -169.2245],
    [0.090232, -0.022638, 0.471766, 139.8608, 6.3117, -169.0239],
    [0.057171, -0.012721, 0.476459, 142.3648, 5.7553, 175.9336],
    [0.046892, 0.009231, 0.481287, 144.5282, 5.9471, 171.0092],
    [0.071666, -0.011779, 0.475933, 144.0169, 2.3627, 163.6114],
    [0.084248, -0.030329, 0.470017, 143.9560, -0.2066, 157.6801],
    [0.073786, 0.029707, 0.482603, 146.1697, 4.3495, 175.7192],
]
    
    # -------------------------
    # ID=2 marker (11) 4cm
    # -------------------------
#     cam_from_target_id0_all = [
#     [-0.081481, 0.021400, 0.372705, 173.3080, -34.0765, 96.6182],
#     [-0.082484, 0.027084, 0.380447, 173.3933, -34.1340, 96.6307],
#     [-0.083462, 0.032739, 0.388470, 173.3675, -34.0458, 96.5651],
#     [-0.084488, 0.024683, 0.393936, 173.3178, -34.1621, 96.6002],
#     [-0.094304, 0.024930, 0.392499, 173.4089, -34.1992, 96.6017],
#     [-0.082630, 0.027244, 0.380732, 173.4310, -34.0194, 96.5890],
#     [-0.092201, 0.039993, 0.444911, 173.3029, -34.0540, 96.5896],
#     [-0.093778, 0.040076, 0.454537, 173.2810, -34.1034, 96.6198],
#     [-0.093275, 0.020328, 0.455332, 173.3508, -34.0155, 96.5836],
#     [-0.103200, 0.019878, 0.453470, 173.2987, -34.1341, 96.6413],
#     [-0.083448, 0.020176, 0.456359, 173.3652, -34.1071, 96.5651],
#     [-0.079181, 0.020345, 0.457171, 173.7308, -32.9965, 104.0110],
#     [-0.073306, -0.018439, 0.450568, 173.1295, -36.4348, 104.9549],
#     [-0.070738, -0.062891, 0.440106, 171.8625, -40.3432, 106.3822],
#     [-0.108693, -0.010571, 0.446935, 172.6786, -37.9047, 90.5852],
#     [-0.118013, 0.024912, 0.451235, 172.6367, -35.7722, 85.5024],
#     [-0.091349, 0.025540, 0.455759, 176.9826, -36.3273, 75.5295],
#     [-0.074503, 0.023892, 0.457433, -179.7996, -36.6186, 67.7460],
#     [-0.092890, 0.031511, 0.456898, 174.4702, -34.2791, 88.9321],
# ]
    

    assert len(base_from_end_all) == len(cam_from_target_id0_all)

    # -------------------------
    # Segment A: pure translation (indices 0..10)
    # -------------------------
    trans_slice = slice(0, 11)
    base_tool_trans = base_from_end_all[trans_slice]
    cam_target_trans = cam_from_target_id0_all[trans_slice]

    # -------------------------
    # Segment B: position fixed, rotation changes (indices 11..18)
    # -------------------------
    rot_slice = slice(11, 19)
    base_tool_rot = base_from_end_all[rot_slice]
    cam_target_rot = cam_from_target_id0_all[rot_slice]

    # Run
    verify_translation(base_tool_trans, cam_target_trans, robot_euler_order, cam_euler_order)
    verify_rotation(base_tool_rot, cam_target_rot, robot_euler_order, cam_euler_order)


if __name__ == "__main__":
    main()
