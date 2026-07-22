

def inverse_kinematics(target_pose, initial_joints=None,
                       representation='euler', max_iter=200, tol=1e-6):
    '''
    数值逆运动学
    :param target_pose: 目标位姿 (与正解格式对应)
    :param initial_joints: 初始关节角（度），None 则取各轴0
    :param representation: 'euler' 或 'rotvec'
    :param max_iter: 最大迭代次数
    :param tol: 收敛容差
    :return: 关节角列表（度）
    '''
    N = len(a_list)  # 默认 6 轴
    if initial_joints is None:
        joints = np.zeros(N)
    else:
        joints = np.array(initial_joints, dtype=float)

    # 目标位姿矩阵
    target_pos = np.array(target_pose[:3])
    if representation == 'euler':
        rx, ry, rz = target_pose[3], target_pose[4], target_pose[5]
        target_R = R.from_euler('ZYX', [rz, ry, rx], degrees=True).as_matrix()
    elif representation == 'rotvec':
        target_R = R.from_rotvec(target_pose[3:6], degrees=True).as_matrix()
    else:
        raise ValueError('Unsupported representation')

    for it in range(max_iter):
        # 正向计算
        T = np.eye(4)
        T_list = []
        for i in range(N):
            a = a_list[i]
            d = d_list[i]
            alpha = np.deg2rad(alpha_deg_list[i])
            offset = np.deg2rad(offset_deg_list[i])
            theta = np.deg2rad(joints[i]) + offset
            T_i = dh_transform(a, alpha, d, theta)
            T = T @ T_i
            T_list.append(T)

        current_pos = T[:3, 3]
        current_R = T[:3, :3]

        # 位姿误差
        err_pos = target_pos - current_pos
        # 旋转误差用轴角表示
        R_diff = target_R @ current_R.T
        err_rot = R.from_matrix(R_diff).as_rotvec()
        error = np.concatenate([err_pos, err_rot])  # 6维误差

        if np.linalg.norm(error) < tol:
            print(f"IK 收敛，迭代次数: {it+1}")
            break

        # 雅可比矩阵 (6xN)
        J = np.zeros((6, N))
        p_end = current_pos
        for i in range(N):
            if i == 0:
                z = np.array([0, 0, 1])
                p = np.array([0., 0., 0.])
            else:
                z = T_list[i-1][:3, 2]
                p = T_list[i-1][:3, 3]
            # 位置雅可比分量：z × (p_end - p)
            J[:3, i] = np.cross(z, p_end - p)
            # 姿态雅可比分量：z
            J[3:, i] = z

        # 阻尼最小二乘法 (DLS) 求关节增量
        lamda = 0.1
        I = np.eye(6)
        delta_theta = J.T @ np.linalg.solve(J @ J.T + lamda * I, error)
        joints += np.rad2deg(delta_theta)

        # 归一化到 [-180, 180)
        joints = (joints + 180) % 360 - 180
    else:
        print("IK 未收敛，返回当前最佳估计")
    return joints.tolist()

# ---- 逆解测试：用正解结果反推 ----
print("\n逆解测试：")
ik_result = inverse_kinematics(target_pose, initial_joints=[0]*6, representation='euler')
print("逆解关节角：", [round(v, 4) for v in ik_result])
# 再用正解反算位姿，检查误差
pose_check = forward_kinematics(ik_result, 'euler')
print("逆解后正解校验位姿：", [round(v, 4) for v in pose_check])