import struct
import time
import threading
import logging
from typing import Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R
import math
import crobotsdk
from typing import Optional
from base import RobotBase
from crobotsdk import RobotMode,InstMoveJ,InstMoveC,InstMoveL,InstMoveAbsJ,MoveStrategy,MovePathResult,MotionType
# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RobotInterface")


class CartesianPose:
    """位姿数据类"""
    def __init__(self, pose:list):
        print(pose)
        self.from_list(pose)
    def __init__(self, x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0):
        self.x = x
        self.y = y
        self.z = z
        self.rx = rx
        self.ry = ry
        self.rz = rz

    

    def from_list(self,pose:list):
        self.x = pose[0]
        self.y = pose[1]
        self.z = pose[2]
        self.rx = pose[3]
        self.ry = pose[4]
        self.rz = pose[5]

    def __repr__(self):
        return f"CartesianPose(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f}, rx={self.rx:.3f}, ry={self.ry:.3f}, rz={self.rz:.3f})"
    
def pose_to_homogeneous_matrix(pose: CartesianPose, degrees=True) -> np.ndarray:

    # 从CartesianPose提取欧拉角（ZYX顺序：rz(yaw), ry(pitch), rx(roll)）
    euler_angles = [pose.rz, pose.ry, pose.rx]
    # 创建旋转对象
    r = R.from_euler('ZYX', euler_angles, degrees=degrees)
    rotation_matrix = r.as_matrix()

    # 构建4x4齐次矩阵
    T = np.eye(4)
    T[:3, :3] = rotation_matrix  # 旋转部分
    print(pose)
    T[:3, 3] = [pose.x, pose.y, pose.z]  # 平移部分

    return T


def homogeneous_matrix_to_pose(matrix: np.ndarray, degrees=True) -> CartesianPose:

    # 校验输入矩阵维度
    if matrix.shape != (4, 4):
        raise ValueError(f"输入矩阵维度错误，需为4x4，当前为{matrix.shape}")
    
    # 提取平移分量
    x = matrix[0, 3]
    y = matrix[1, 3]
    z = matrix[2, 3]
    
    # 提取并校验旋转矩阵
    rot_matrix = matrix[:3, :3]
    try:
        r = R.from_matrix(rot_matrix)
    except ValueError as e:
        raise ValueError(f"旋转矩阵不合法：{e}")
    
    # 旋转矩阵转ZYX欧拉角（rz, ry, rx）
    euler_angles = r.as_euler('ZYX', degrees=degrees)
    rz = euler_angles[0]  # yaw (Z轴)
    ry = euler_angles[1]  # pitch (Y轴)
    rx = euler_angles[2]  # roll (X轴)
    
    # 返回CartesianPose对象
    return CartesianPose(x=x, y=y, z=z, rx=rx, ry=ry, rz=rz)

class CRobot(RobotBase):
    def __init__(self, ip="192.168.1.133", port=502, unit_id=1):
        self.ip = ip
        self.port = port
        self.unit_id = unit_id

        self.a_list = [0, 621.415, 559.515, 0, 0, 0]
        self.d_list = [0, 0, 0, -164.793, 119.58, 115.0]
        self.alpha_deg_list = [90, 0, 0, 90, 90, 0]       # kalpha 前6项
        self.offset_deg_list = [0, 0, -90, 90, -90, 0]    # koffset 前6项
        self.sdk = crobotsdk.CRobotSDK(crobotsdk._get_sdk_lib_path())
        self.model_service = self.sdk.getModelService()
        self.file_service = self.sdk.getFileService()
        self.param_service = self.sdk.getModelService()
        self.motion_service = self.sdk.getMotionService()
        self.ut_service = self.sdk.getUTService()
        self.robot_service = self.sdk.getRobotService()
        
    def connect(self):
        """建立 SDK TCP 连接 """
        try:
            connection = self.robot_service.connect(self.ip)
            if not connection:
                logger.error(f"无法连接到机械臂 {self.ip}:{self.port}")
                return False
            logger.info(f"[Init] 成功连接至 {self.ip}:{self.port} (unit_id={self.unit_id})")
            return True
        except Exception as e:
            logger.error(f"连接异常: {e}")
            return False

    
    def disconnect(self) -> None:
        self.robot_service.disconnect()

    def get_tcp_pose(self) -> list:
        pose = self.robot_service.get_current_position(1,6)
        return pose
    
    def get_joint_pose(self) -> Optional[list]:
        """获取关节角度 [j1-j6] 单位：度"""
        return self.robot_service.get_current_joint().body

    def get_current_coord(self) -> any:
        return self.robot_service.get_coord_sys()

    def is_moving(self) -> bool:
        return self.robot_service.is_moving()
    def is_connected(self):
        return self.robot_service.is_connected()

    def move_linear(self, target:CartesianPose,speed=100) -> int:
        self.robot_service.get_work_mode()
        self.robot_service.set_work_mode(RobotMode.PLAYING)
        if self.robot_service.has_error:
            if self.robot_service.has_emergency_error():
                # logger.error(self.robot_service.get_error_message())
                logger.error("请手动清除紧急错误")
                return 0   
            # logger.warning(self.robot_service.get_error_message())
            self.robot_service.clear_error()
        if not self.robot_service.is_servo_on():
            power = self.robot_service.servo_power_on()
            if not power:
                logger.error("Servo Power on failed")
                return 0
        inst_movel = InstMoveL()
        inst_movel.target_pos.x = target.x
        inst_movel.target_pos.y = target.y
        inst_movel.target_pos.z = target.z
        inst_movel.target_pos.rx = target.rx
        inst_movel.target_pos.ry = target.ry
        inst_movel.target_pos.rz = target.rz
        inst_movel.strategy      = MoveStrategy.DISTANCE_FIRST
        inst_movel.param.acc     = 1
        inst_movel.param.dec     = 1
        inst_movel.param.pl      = 1
        # inst_movel.param.smooth  = 1
        inst_movel.param.speed   = speed
        if not self.robot_service.start_program("guidanceInst.pro", 0):
            print("Fail to start program\n")
            return 0
        while not self.motion_service.is_ready(MotionType.INSTRUCTION):
            time.sleep(5)
        self.motion_service.move_l(0,inst_movel)
        time.sleep(0.1)
        self.motion_service.finalize(MotionType.INSTRUCTION)
        
        while self.robot_service.is_moving():
            logger.info("Arm is moving")
            time.sleep(1)
        logger.info("Arm Stopped")
        # self.robot_service.servo_power_off()
        return 1
    
    def move_joint(self, joint:list,speed = 100) -> int:
        if len(joint) != 6:
            logger.error("the size of joint list must be 6")
            return 0
        self.robot_service.get_work_mode()
        self.robot_service.set_work_mode(RobotMode.PLAYING)
        if self.robot_service.has_error():
            if self.robot_service.has_emergency_error():
                # logger.error(self.robot_service.get_error_message(1))
                logger.error("请手动清除紧急错误")
                return 0    
            # logger.warning(self.robot_service.get_error_message(1))
            self.robot_service.clear_error()
        # power = self.robot_service.servo_power_on()
        if not self.robot_service.is_servo_on():
            power = self.robot_service.servo_power_on()
            if not power:
                logger.error("Servo Power on failed")
                return 0
        inst_move = InstMoveAbsJ()
        inst_move.joint.body = joint
        inst_move.param.acc     = 1
        inst_move.param.dec     = 1
        inst_move.param.pl      = 1
        # inst_movel.param.smooth  = 1
        inst_move.param.speed   = speed
        if not self.robot_service.start_program("guidanceInst.pro", 0):
            logger.error("Fail to start program\n")
            return 0
        while not self.motion_service.is_ready(MotionType.INSTRUCTION):
            time.sleep(5)
        self.motion_service.move_abs_j(0,inst_move)
        time.sleep(0.1)
        self.motion_service.finalize(MotionType.INSTRUCTION)
        
        while self.robot_service.is_moving():
            logger.info("Arm is moving")
            time.sleep(1)
        logger.info("Arm Stopped")
        # self.robot_service.servo_power_off()
        return 1


    def move_and_wait(self, target, timeout: float = 30) -> bool:
        return super().move_and_wait(target, timeout)
    
    def set_speed(self, speed_pct: int) -> bool:
        """设置运动速度比例 (0~100%)。默认 no-op,子类可覆盖。"""
        assert speed_pct >= 0 and speed_pct <= 100
        return self.robot_service.set_speed_ratio(speed_pct)




    # def arm_get_coord_sys(self):
    #     """读取当前坐标系"""
    #     with self.lock:
    #         try:
    #             result = self.client.read_holding_registers(
    #                 address=REG_COORD_SELECT,
    #                 count=1
    #             )
    #             if result.isError():
    #                 logger.error("[GetCoord] 读取坐标系失败")
    #                 return -1
    #             return result.registers[0]
    #         except ModbusException as e:
    #             logger.error(f"读取坐标系异常: {e}")
    #             return -1

    # def arm_set_coord_sys(self, coord):
    #     """设置坐标系"""
    #     with self.lock:
    #         try:
    #             result = self.client.write_register(
    #                 address=REG_COORD_SELECT,
    #                 value=coord
    #             )
    #             if result.isError():
    #                 logger.error(f"设置坐标系失败: {result}")
    #                 return -1
    #             return 0
    #         except ModbusException as e:
    #             logger.error(f"设置坐标系异常: {e}")
    #             return -1
            
    # def arm_set_coord_speed(self, speed):
    #     """设置移动速度"""
    #     with self.lock:
    #         try:
    #             result = self.client.write_register(
    #                 address=REG_SPEED_SELECT,
    #                 value= speed
    #             )
    #             if result.isError():
    #                 logger.error(f"设置速度失败: {result}")
    #                 return -1
    #             return 0
    #         except ModbusException as e:
    #             logger.error(f"设置速度异常: {e}")
    #             return -1
    

    # def arm_get_current_pose(self):
    #     """读取当前机械臂位姿"""
    #     with self.lock:
    #         try:
    #             result = self.client.read_holding_registers(
    #                 address=REG_CURRENT_POSE_START,
    #                 count=12  # 6个float，每个占2个寄存器，共12个
    #             )
    #             if result.isError():
    #                 logger.error(f"读取位姿失败: {result}")
    #                 return None
                
    #             r = result.registers
    #             # 解析6个float值（x/y/z/rx/ry/rz）
    #             return CartesianPose(
    #                 x=self._regs_to_float(r[0], r[1]),
    #                 y=self._regs_to_float(r[2], r[3]),
    #                 z=self._regs_to_float(r[4], r[5]),
    #                 rx=self._regs_to_float(r[6], r[7]),
    #                 ry=self._regs_to_float(r[8], r[9]),
    #                 rz=self._regs_to_float(r[10], r[11])
    #             )
    #         except ModbusException as e:
    #             logger.error(f"读取当前位姿异常: {e}")
    #             return None
    #         except IndexError as e:
    #             logger.error(f"位姿数据解析失败: {e}")
    #             return None


    # def arm_get_current_joint_pose(self):
    #     """读取当前机械臂位姿"""
    #     with self.lock:
    #         try:
    #             result = self.client.read_holding_registers(
    #                 address=REG_CURRENT_POSE_START,
    #                 count=12  # 6个float，每个占2个寄存器，共12个
    #             )
    #             if result.isError():
    #                 logger.error(f"读取位姿失败: {result}")
    #                 return None
                
    #             r = result.registers
    #             # 解析6个float值（x/y/z/rx/ry/rz）
    #             return CartesianPose(
    #                 x=self._regs_to_float(r[0], r[1]),
    #                 y=self._regs_to_float(r[2], r[3]),
    #                 z=self._regs_to_float(r[4], r[5]),
    #                 rx=self._regs_to_float(r[6], r[7]),
    #                 ry=self._regs_to_float(r[8], r[9]),
    #                 rz=self._regs_to_float(r[10], r[11])
    #             )
    #         except ModbusException as e:
    #             logger.error(f"读取当前关节角: {e}")
    #             return None
    #         except IndexError as e:
    #             logger.error(f"位姿数据解析失败: {e}")
    #             return None

    # def arm_move_linear(self, target: CartesianPose):
    #     """触发直线运动"""
    #     if not self._write_pose_registers(target):
    #         return -1

    #     logger.info("等待触发寄存器就绪...")
    #     if self.wait_until_idle(REG_TRIGGER_LINEAR) != 0:
    #         return -1
        
    #     with self.lock:
    #         try:
    #             result = self.client.write_register(
    #                 address=REG_TRIGGER_LINEAR,
    #                 value=1
    #             )
    #             if result.isError():
    #                 logger.error("[MoveLinear] 触发失败")
    #                 return -1
    #             logger.info("[MoveLinear] 指令下发成功")
    #             return 0
    #         except ModbusException as e:
    #             logger.error(f"直线运动触发异常: {e}")
    #             return -1

    # def arm_move_joint(self, target: CartesianPose):
    #     """触发关节运动"""
    #     if not self._write_pose_registers(target):
    #         return -1
        
    #     logger.info("等待触发寄存器就绪...")
    #     if self.wait_until_idle(REG_TRIGGER_JOINT) != 0:
    #         return -1
            
    #     with self.lock:
    #         try:
    #             result = self.client.write_register(
    #                 address=REG_TRIGGER_JOINT,
    #                 value=1
    #             )
    #             if result.isError():
    #                 logger.error("[MoveJoint] 触发失败")
    #                 return -1
    #             logger.info("[MoveJoint] 指令下发成功")
    #             return 0
    #         except ModbusException as e:
    #             logger.error(f"关节运动触发异常: {e}")
    #             return -1
            
    def move_relative_tool(self, dx=0.0, dy=0.0, dz=0.0, drx=0.0, dry=0.0, drz=0.0, mode='linear', speed = 100, wait=True):
        """
        在当前法兰(工具)坐标系下进行增量移动
        :param dx/dy/dz: 位移增量 (单位通常为mm)
        :param drx/dry/drz: 旋转增量 (角度或弧度，需与类内统一)
        :param mode: 'linear' 为直线运动, 'joint' 为关节空间运动
        :param wait: 是否等待运动完成
        :return: 0 成功, -1 失败, -2 超时
        """
        # 1. 获取当前绝对位姿 (Base轴)
        current_pose = self.get_tcp_pose()
        if current_pose is None:
            logger.error("无法获取当前位姿，停止相对移动")
            return -1
        current_carpose = CartesianPose()
        current_carpose.from_list(current_pose)
        
        # 2. 构造变换矩阵
        # 注意：此处 degrees 参数需根据你机械臂的返回格式确定（通常Modbus返回角度，则设为True）
        T_base_tcp = pose_to_homogeneous_matrix(current_carpose, degrees=True)
        
        # 3. 构造增量矩阵 (在工具坐标系下的偏移)
        delta_pose = CartesianPose(x=dx, y=dy, z=dz, rx=drx, ry=dry, rz=drz)
        T_tool_delta = pose_to_homogeneous_matrix(delta_pose, degrees=True)

        # 4. 计算目标位姿矩阵: T_target = T_current * T_delta
        T_target_base = np.dot(T_base_tcp, T_tool_delta)
        
        # 5. 转换回 CartesianPose 对象
        target_pose_base = homogeneous_matrix_to_pose(T_target_base, degrees=True)

        # 6. 执行运动
        logger.info(f"执行法兰相对移动: dZ={dz}")
        
        res = self.move_linear(target_pose_base, speed)


        if res != 0:
            return -1

    
        return 0
    
    def calculate_pose_distance(self, pose1: CartesianPose, pose2: CartesianPose) -> float:
        """
        计算两个笛卡尔位姿的【空间直线距离】（仅 x/y/z，单位和输入一致）
        :return: 欧氏距离
        """
        dx = pose2.x - pose1.x
        dy = pose2.y - pose1.y
        dz = pose2.z - pose1.z
        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        return distance
    

    def dh_transform(self, a, alpha_rad, d, theta_rad):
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

    def forward_kinematics(self, joints, representation='euler'):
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
            a = self.a_list[i]
            d = self.d_list[i]
            alpha = np.deg2rad(self.alpha_deg_list[i])
            offset = np.deg2rad(self.offset_deg_list[i])
            theta = np.deg2rad(joints[i]) + offset
            T = T @ self.dh_transform(a, alpha, d, theta)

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

    def inverse_kinematics(self, target_pose, initial_joints=None,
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
        N = len(self.a_list)  # 默认 6 轴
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
                a = self.a_list[i]
                d = self.d_list[i]
                alpha = np.deg2rad(self.alpha_deg_list[i])
                offset = np.deg2rad(self.offset_deg_list[i])
                theta = np.deg2rad(joints[i]) + offset
                T_i = self.dh_transform(a, alpha, d, theta)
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
                # print(f"IK 收敛，迭代次数: {it+1}")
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
            # joints = (joints + 180) % 360 - 180
        else:
            print("IK 未收敛，返回当前最佳估计")
        return joints.tolist()

    def close(self):
        """关闭连接"""
        if self.client:
            self.robot_service.disconnect()
            logger.info("连接已关闭")

def main():
    arm = CRobot(ip='192.168.1.12')
    arm.connect()
    arm.set_speed(50)
    print("POSE: ",arm.get_tcp_pose())
    pose = arm.get_tcp_pose()
    print("Joint:",arm.get_joint_pose())
    joint = arm.get_joint_pose()
    
    carpose = CartesianPose()
    carpose.from_list(pose)
    
    carpose.z += 50
    # arm.move_linear(carpose,speed=100)
    # print("JOINT:",arm.arm_get_current_joint_pose())
    arm.move_relative_tool(dx=0.0, dy=0.0, dz=50.0, drx=0.0, dry=0.0, drz=0.0, mode='linear',speed=50, wait=True)
    pose1 = CartesianPose(x=519.455, y=-299.115, z=-14.601, rx=149.505, ry=67.225, rz=101.592) # 按压点
    pose2 = CartesianPose(x=465.633, y=-243.677, z=12.670, rx=149.526, ry=67.212, rz=101.612) # 初始点
    print("distance: ",arm.calculate_pose_distance(pose1, pose2))

    # arm.arm_move_linear(CartesianPose(x=401.080, y=-167.410, z=49.575, rx=149.482, ry=67.238, rz=101.566))

if __name__ == "__main__":
    main()

    