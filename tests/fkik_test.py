import numpy as np
from scipy.spatial.transform import Rotation as R

def dh_transform(a, alpha_rad, d, theta_rad):
    '''
    标准 DH 齐次变换矩阵。
    公式: T = Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)
    '''
    sa = np.sin(alpha_rad)
    ca = np.cos(alpha_rad)
    st = np.sin(theta_rad)
    ct = np.cos(theta_rad)
    T = np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [ 0,       sa,      ca,      d],
        [ 0,        0,       0,      1]
    ])
    return T

# ====== 定义你的 DH 参数（根据最新补充） ======
# 为了兼容 crobotsdk 的 StdDHParam 对象，我们通过 getattr 读取；
# 若你直接使用列表或物理量，这里也给出了对应的直接列表方式。

# 直接列表定义（6轴）
a_list = [0, 621.415, 559.515, 0, 0, 0]
d_list = [0, 0, 0, -164.793, 119.58, 115.0]
alpha_deg_list = [90, 0, 0, 90, 90, 0]       # kalpha 前6项
offset_deg_list = [0, 0, -90, 90, -90, 0]    # koffset 前6项

def forward_kinematics(joints, representation='euler'):
    '''
    正运动学
    :param joints: 关节角（度），列表长度 N（通常为 6）
    :param representation: 'euler' -> [x,y,z,rx,ry,rz] (ZYX欧拉角，度)
                           'rotvec' -> [x,y,z,rx,ry,rz] (轴角，度)
                           'matrix' -> 4x4 齐次矩阵
    :return: 对应位姿
    '''
    N = len(joints)
    T = np.eye(4)
    for i in range(N):
        a = a_list[i]
        d = d_list[i]
        alpha = np.deg2rad(alpha_deg_list[i])
        offset = np.deg2rad(offset_deg_list[i])
        theta = np.deg2rad(joints[i]) + offset
        T = T @ dh_transform(a, alpha, d, theta)

    if representation == 'matrix':
        return T
    pos = T[:3, 3]
    rot = T[:3, :3]
    if representation == 'euler':
        rpy = R.from_matrix(rot).as_euler('ZYX', degrees=True)  # [rz, ry, rx]
        return [pos[0], pos[1], pos[2], rpy[2], rpy[1], rpy[0]]
    elif representation == 'rotvec':
        rotvec = R.from_matrix(rot).as_rotvec(degrees=True)
        return [pos[0], pos[1], pos[2], rotvec[0], rotvec[1], rotvec[2]]
    else:
        raise ValueError('representation must be euler, rotvec or matrix')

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

# ---- 自检：用你的数据验证 ----
current_joints = [72.46592990623033, 89.59913551318874, -44.56377550730532, 324.4218355872976, 167.9234057886537, -246.95960903700785]
target_pose = [-20.162048579980564, 563.0375013273075, 126.52995247763239, 65.6134596243703, 67.0986811033271, 152.03836581583943]
init_joint = [83.47621898020594, 89.59733579835077, -48.03031396420627, 330.7253224442641, 167.924539233091, -246.95961031044766]
print("正解验证（欧拉角格式）：")
pose_fk = forward_kinematics(current_joints, representation='euler')
print("计算值:", [round(v, 4) for v in pose_fk])
print("目标准:", [round(v, 4) for v in target_pose])


# ---- 逆解测试：用正解结果反推 ----
print("\n逆解测试：")
ik_result = inverse_kinematics(target_pose, initial_joints=init_joint, representation='euler')
print("逆解关节角：", [round(v, 4) for v in ik_result])
# 再用正解反算位姿，检查误差
pose_check = forward_kinematics(ik_result, 'euler')
print("逆解后正解校验位姿：", [round(v, 4) for v in pose_check])