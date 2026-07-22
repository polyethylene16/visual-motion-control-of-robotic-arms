import logging
import os
import time
from typing import List, Optional

import numpy as np
from scipy.interpolate import make_interp_spline

from scipy.spatial.transform import Rotation as R,Slerp

import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from scripts.crobot_driver_interface import (
    CartesianPose,
    pose_to_homogeneous_matrix,
    homogeneous_matrix_to_pose,
)
from third_party.crp_robot_sdk.crp_robot import Robot
from third_party.crp_robot_sdk.crp_robot._types import JointPosition, RobotPosition, MotionParam, DHParam
from third_party.crp_robot_sdk.crp_robot._enums import MotionType, MoveStrategy, ProgramStatus, RobotMode, MovePathResult



logger = logging.getLogger("BridgeCRobotAdapter")

_POLL_INTERVAL_S = 0.5
_INSTRUCTION_READY_TIMEOUT_S = 30.0
_MOTION_COMPLETE_TIMEOUT_S = 60.0
import threading
import socket
import json
class MotionPauseController:
    def __init__(self, sock_path: str = "/tmp/auto_gun.sock"):
        self.pause_event = threading.Event()
        self.resume_event = threading.Event()
        self._sock_path = sock_path
        self._thread = None
        self._running = False
        
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True, name="uds-pause-ctrl")
        self._thread.start()
        logger.info(f"MotionPauseController started, listening on {self._sock_path}")
    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
    def _listen_loop(self):
        if os.path.exists(self._sock_path):
            os.unlink(self._sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.settimeout(1.0)
        try:
            srv.bind(self._sock_path)
            srv.listen(1)
        except Exception as e:
            logger.error(f"MotionPauseController: bind failed: {e}")
            self._running = False
            return
        while self._running:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    logger.error(f"MotionPauseController: accept failed: {e}")
                    time.sleep(1)
                continue
            try:
                with conn:
                    conn.settimeout(5.0)
                    try:
                        data = conn.recv(4096)
                        if data:
                            for line in data.decode(errors="ignore").split("\n"):
                                line = line.strip()
                                if not line:
                                    continue
                                try:
                                    payload = json.loads(line)
                                    cmd = payload.get("gun_pause", 0)
                                    if cmd == 1:
                                        self.pause_event.set()
                                        self.resume_event.clear()
                                        logger.info("MotionPauseController: pause signal received")
                                    elif cmd == 0:
                                        self.resume_event.set()
                                        self.pause_event.clear()
                                        logger.info("MotionPauseController: resume signal received")
                                except json.JSONDecodeError:
                                    logger.warning("MotionPauseController: JSON parse failed: %s", line)
                    except socket.timeout:
                        pass
            except Exception as e:
                if self._running:
                    logger.error(f"MotionPauseController: connection error: {e}")
        try:
            srv.close()
        except Exception:
            pass
        try:
            if os.path.exists(self._sock_path):
                os.unlink(self._sock_path)
        except Exception:
            pass
    def is_paused(self) -> bool:
        return self.pause_event.is_set()
    def wait_resume(self, timeout: float = None) -> bool:
        return self.resume_event.wait(timeout)


def interpolate_path(waypoints: List[List[float]],
                     num_points: int = 2000) -> List[List[float]]:
    n = len(waypoints)
    if n < 2:
        return []

    x = np.array([p[0] for p in waypoints])
    y = np.array([p[1] for p in waypoints])
    z = np.array([p[2] for p in waypoints])

    t = np.zeros(n)
    for i in range(1, n):
        dx, dy, dz = x[i] - x[i-1], y[i] - y[i-1], z[i] - z[i-1]
        t[i] = t[i-1] + np.sqrt(dx*dx + dy*dy + dz*dz)
    if t[-1] > 1e-6:
        t = t / t[-1]
    else:
        t = np.linspace(0, 1, n)

    t_new = np.linspace(0, 1, num_points)

    spl_x = make_interp_spline(t, x, k=3, bc_type='natural')
    spl_y = make_interp_spline(t, y, k=3, bc_type='natural')
    spl_z = make_interp_spline(t, z, k=3, bc_type='natural')

    eulers = np.array([[p[3], p[4], p[5]] for p in waypoints])
    key_rots = R.from_euler('XYZ', eulers, degrees=True)
    slerp = Slerp(t, key_rots)
    interp_rots = slerp(t_new)
    interp_eulers = interp_rots.as_euler('XYZ', degrees=True)

    result = []
    for i in range(num_points):
        result.append([float(spl_x(t_new[i])), float(spl_y(t_new[i])),
                       float(spl_z(t_new[i])),
                       float(interp_eulers[i, 0]),
                       float(interp_eulers[i, 1]),
                       float(interp_eulers[i, 2])])
    return result


def s_curve_profile(total_distance: float, total_time: float,
                    dt: float = 0.008):
    t = np.arange(0, total_time + dt, dt)
    s = np.sin(np.pi * t / total_time)
    s = s / np.sum(s)
    dist_cum = np.cumsum(s) * total_distance
    return dist_cum, t


def smooth_cartesian_traj(waypoints: List[List[float]],
                          total_time: float,
                          dt: float = 0.008) -> List[List[float]]:
    if len(waypoints) < 2:
        return []

    path = interpolate_path(waypoints, 2000)

    dists = [0.0]
    for i in range(1, len(path)):
        dx = path[i][0] - path[i-1][0]
        dy = path[i][1] - path[i-1][1]
        dz = path[i][2] - path[i-1][2]
        dists.append(dists[-1] + np.sqrt(dx*dx + dy*dy + dz*dz))
    dists = np.array(dists)

    s_curve_dist, _ = s_curve_profile(dists[-1], total_time, dt)

    xs = np.interp(s_curve_dist, dists, [p[0] for p in path])
    ys = np.interp(s_curve_dist, dists, [p[1] for p in path])
    zs = np.interp(s_curve_dist, dists, [p[2] for p in path])

    rxs = np.interp(s_curve_dist, dists, [p[3] for p in path])
    rys = np.interp(s_curve_dist, dists, [p[4] for p in path])
    rzs = np.interp(s_curve_dist, dists, [p[5] for p in path])

    return [[float(xs[i]), float(ys[i]), float(zs[i]),
             float(rxs[i]), float(rys[i]), float(rzs[i])]
            for i in range(len(xs))]


def load_trajectory(filepath: str) -> List[List[float]]:
    trajectory = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) >= 6:
                trajectory.append([float(v) for v in parts[:6]])
    logger.info(f"从 {filepath} 加载 {len(trajectory)} 个轨迹点")
    return trajectory


def save_trajectory(trajectory: List[List[float]], filepath: str,
                    separator: str = ' ') -> None:
    with open(filepath, 'w') as f:
        for p in trajectory:
            f.write(f"{p[0]:.6f}{separator}{p[1]:.6f}{separator}"
                    f"{p[2]:.6f}{separator}{p[3]:.6f}{separator}"
                    f"{p[4]:.6f}{separator}{p[5]:.6f}\n")
    logger.info(f"保存 {len(trajectory)} 个轨迹点至 {filepath}")


def visualize_trajectory(trajectory: List[List[float]],
                         waypoints: Optional[List[List[float]]] = None,
                         title: str = "轨迹可视化",
                         filepath: Optional[str] = None,
                         dt: float = 0.008) -> None:
    if not trajectory:
        logger.error("轨迹为空，无法可视化")
        return

    traj = np.array(trajectory)
    n = len(traj)
    t = np.arange(n) * dt

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], 'b-', linewidth=1.5, label='Path')
    ax1.scatter(traj[0, 0], traj[0, 1], traj[0, 2], c='green', s=80, marker='o', label='Start')
    ax1.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], c='red', s=80, marker='^', label='End')
    if waypoints and len(waypoints) > 0:
        wp = np.array(waypoints)
        ax1.scatter(wp[:, 0], wp[:, 1], wp[:, 2], c='orange', s=40, marker='s', label='Waypoints')
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.legend(fontsize=8)
    ax1.set_title('3D Path')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(t, traj[:, 0], 'r-', label='X')
    ax2.plot(t, traj[:, 1], 'g-', label='Y')
    ax2.plot(t, traj[:, 2], 'b-', label='Z')
    if waypoints and len(waypoints) > 0:
        wp = np.array(waypoints)
        t_wp = np.linspace(0, t[-1], len(wp))
        ax2.plot(t_wp, wp[:, 0], 'r^', markersize=6)
        ax2.plot(t_wp, wp[:, 1], 'g^', markersize=6)
        ax2.plot(t_wp, wp[:, 2], 'b^', markersize=6)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position (mm)')
    ax2.legend(fontsize=8)
    ax2.set_title('Position vs Time')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(t, traj[:, 3], 'r-', label='Rx')
    ax3.plot(t, traj[:, 4], 'g-', label='Ry')
    ax3.plot(t, traj[:, 5], 'b-', label='Rz')
    if waypoints and len(waypoints) > 0:
        wp = np.array(waypoints)
        t_wp = np.linspace(0, t[-1], len(wp))
        ax3.plot(t_wp, wp[:, 3], 'r^', markersize=6)
        ax3.plot(t_wp, wp[:, 4], 'g^', markersize=6)
        ax3.plot(t_wp, wp[:, 5], 'b^', markersize=6)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Orientation (deg)')
    ax3.legend(fontsize=8)
    ax3.set_title('Orientation vs Time')
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    if n > 1:
        vx = np.gradient(traj[:, 0], dt)
        vy = np.gradient(traj[:, 1], dt)
        vz = np.gradient(traj[:, 2], dt)
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        ax4.plot(t, speed, 'k-', linewidth=1.5, label='Speed')
        ax4.fill_between(t, speed, alpha=0.2)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Speed (mm/s)')
    ax4.legend(fontsize=8)
    ax4.set_title('Speed vs Time')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if filepath:
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        logger.info(f"轨迹图已保存至 {filepath}")
    else:
        plt.show()
    plt.close(fig)


class BridgeCRobotAdapter:
    def __init__(self, ip: str, so_path: str):
        self.ip = ip
        self.so_path = so_path
        self.bridge_robot = Robot(so_path)
        self._connected = False

        self.a_list = [0, 621.620, 559.133, 0, 0, 0]
        self.d_list = [0, 0, 0, -164.261, 119.327, 115.0]
        self.alpha_deg_list = [90, 0, 0, 90, 90, 0]
        self.offset_deg_list = [0, 0, -90, 90, -90, 0]
        # logger.info("="*60+"BridgeRobot Init!"+"="*60)
        self._pause_ctrl = MotionPauseController()
        self._pause_ctrl.start()

    def connect(self) -> bool:
        ok = self.bridge_robot.connect(self.ip, disable_hardware=True)
        self._connected = bool(ok)
        return self._connected

    def disconnect(self) -> None:
        self._pause_ctrl.stop()
        if self._connected:
            try:
                self.bridge_robot.disconnect()
            finally:
                self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self.bridge_robot.is_connected()

    def _ensure_ready_for_motion(self):
        self.bridge_robot.set_work_mode(RobotMode.Playing)
        if self.bridge_robot.has_error():
            if self.bridge_robot.has_emergency_error():
                errors = []
                try:
                    errors = self.bridge_robot.get_errors()
                except Exception as exc:
                    logger.error("get_errors failed while handling emergency error: %s", exc)
                if errors:
                    raise RuntimeError(f"robot has emergency error: {errors}")
                raise RuntimeError("robot has emergency error")
            self.bridge_robot.clear_error()
        if not self.bridge_robot.is_servo_on():
            if not self.bridge_robot.servo_on():
                raise RuntimeError("servo on failed")

    def _ensure_instruction_program(self):
        status = self.bridge_robot.get_program_status()
        if status == ProgramStatus.Stop:
            if not self.bridge_robot.start_program("guidanceInst.pro", 0):
                raise RuntimeError("start guidanceInst.pro failed")
        elif status == ProgramStatus.Pause:
            if not self.bridge_robot.resume_program("guidanceInst.pro"):
                raise RuntimeError("resume guidanceInst.pro failed")
        start = time.time()
        while not self.bridge_robot.motion.is_ready(MotionType.Instruction):
            if time.time() - start > _INSTRUCTION_READY_TIMEOUT_S:
                raise TimeoutError("waiting for instruction motion ready timed out")
            time.sleep(_POLL_INTERVAL_S)

    def _ensure_guidance_program(self):
        status = self.bridge_robot.get_program_status()
        if status == ProgramStatus.Stop:
            if not self.bridge_robot.start_program("guidancePos.pro", 0):
                raise RuntimeError("start guidancePos.pro failed")
        elif status == ProgramStatus.Pause:
            if not self.bridge_robot.resume_program("guidancePos.pro"):
                raise RuntimeError("resume guidancePos.pro failed")
        start = time.time()
        while not self.bridge_robot.motion.is_ready(MotionType.Path):
            if time.time() - start > _INSTRUCTION_READY_TIMEOUT_S:
                raise TimeoutError("waiting for guidance motion ready timed out")
            time.sleep(_POLL_INTERVAL_S)

    def switch_motion_model(self):
        """切换运动模式：停止程序 → 手动模式"""
        try:
            logger.info("切换运动模式：停止程序 → 手动模式")
            self.bridge_robot.stop_program()
            self.bridge_robot.set_work_mode(RobotMode.Manual)
            self.bridge_robot.stop_program()
            logger.info("运动模式切换完成")
        except Exception as exc:
            logger.error("切换运动模式失败: %s", exc)

    def _wait_for_motion_complete_bak(self,cb, timeout: float = _MOTION_COMPLETE_TIMEOUT_S) -> None:
        start = time.time()
        time.sleep(0.1)
        sleep_time = 0
        state = 1
        while state:
            if sleep_time > 4:
                logger.info("机械臂恢复")
                logger.info(f"当前状态：{self.bridge_robot.get_program_status()}")
                self.bridge_robot.resume_program("guidanceInst.pro")
                ok = cb()
                
                # self.bridge_robot.get_program_status()
                sleep_time = 0
                time.sleep(1)
                logger.info(f"当前状态：{self.bridge_robot.get_program_status()}")
                if self.is_moving():
                    state = 1
                    logger.info("机械臂确实恢复运动")
                    continue
                else:
                    state = 1
            if sleep_time > 2:
                logger.info("机械臂暂停")
                self.bridge_robot.stop_program()
                time.sleep(0.1)
                sleep_time += 0.1
                continue
            logger.info("机械臂正在执行运动序列...")
            sleep_time += 0.1
            if time.time() - start > timeout:
                raise TimeoutError("waiting for robot motion complete timed out")
            # time.sleep(_POLL_INTERVAL_S)
            time.sleep(0.1)
        logger.info("机械臂运动执行完成...")
    
    def _wait_for_motion_complete(self, timeout: float = _MOTION_COMPLETE_TIMEOUT_S) -> None:
        start = time.time()
        time.sleep(0.1)
        while self.is_moving():
            logger.info("机械臂正在执行运动序列...")
            if time.time() - start > timeout:
                raise TimeoutError("waiting for robot motion complete timed out")
            time.sleep(_POLL_INTERVAL_S)
        logger.info("机械臂运动执行完成...")

    def set_speed(self, speed_pct: int) -> bool:
        return self.bridge_robot.set_speed_ratio(speed_pct)

    def get_tcp_pose(self) -> Optional[List[float]]:
        try:
            pos = self.bridge_robot.get_position()
            return [pos.x, pos.y, pos.z, pos.Rx, pos.Ry, pos.Rz]
        except Exception as exc:
            logger.error("get_tcp_pose failed: %s", exc)
            return None

    def get_joint_pose(self) -> Optional[List[float]]:
        try:
            joints = self.bridge_robot.get_joint()
            return [round(v, 3) for v in joints.body]
        except Exception as exc:
            logger.warning("get_joint_pose first attempt failed: %s", exc)

        try:
            self._ensure_ready_for_motion()
            time.sleep(_POLL_INTERVAL_S)
            joints = self.bridge_robot.get_joint()
            return [round(v, 3) for v in joints.body]
        except Exception as exc:
            logger.error("get_joint_pose failed after retry: %s", exc)
            return None

    def is_moving(self) -> bool:
        try:
            return self.bridge_robot.is_moving()
        except Exception as exc:
            logger.error("is_moving failed: %s", exc)
            return False

    def move_linear(self, target: CartesianPose, speed: int = 100, start: bool = True, end: bool = True) -> int:
        try:
            if start:
                self._ensure_ready_for_motion()
                self._ensure_instruction_program()
            rp = RobotPosition(x=target.x, y=target.y, z=target.z, Rx=target.rx, Ry=target.ry, Rz=target.rz)
            ok = self.bridge_robot.motion.move_l(
                0,
                rp,
                MotionParam(speed=float(speed), pl=1.0, smooth=0, acc=1, dec=1),
                MoveStrategy.DistanceFirst,
            )
            if not ok:
                return 0
            if end:
                self.bridge_robot.motion.finalize(MotionType.Instruction)
                self._wait_for_motion_complete()
            return 1
        except Exception as exc:
            logger.error("move_linear failed: %s", exc)
            return 0
        
    def move_linear_new(self, target: CartesianPose, speed: int = 100,
                    pause_timeout: Optional[float] = None) -> int:
        try:
            self._ensure_ready_for_motion()
            self._ensure_instruction_program()
            rp = RobotPosition(x=target.x, y=target.y, z=target.z,
                            Rx=target.rx, Ry=target.ry, Rz=target.rz)
            param = MotionParam(speed=float(speed), pl=1.0, smooth=0, acc=1, dec=1)
            ok = self.bridge_robot.motion.move_l(
                0, rp, param, MoveStrategy.DistanceFirst)
            if not ok:
                return 0
            pause_start = None
            time.sleep(0.1)
            while self.is_moving():
                if self._pause_ctrl.pause_event.is_set():
                    logger.info("move_linear_new: pause signal received, stopping motion")
                    self.bridge_robot.stop_program()
                    self._pause_ctrl.pause_event.clear()
                    pause_start = time.time()
                    while not self._pause_ctrl.resume_event.is_set():
                        if pause_timeout and (time.time() - pause_start > pause_timeout):
                            logger.error("move_linear_new: pause timeout")
                            return 0
                        if not self.is_connected():
                            logger.error("move_linear_new: disconnected during pause")
                            return 0
                        time.sleep(0.1)
                    logger.info("move_linear_new: resume signal received, resuming motion")
                    self.bridge_robot.resume_program("guidanceInst.pro")
                    self.bridge_robot.motion.move_l(
                        0, rp, param, MoveStrategy.DistanceFirst)
                    self._pause_ctrl.resume_event.clear()
                    pause_start = None
                time.sleep(0.1)
            while(self.bridge_robot.is_moving()):
                logger.info("等待停止")
                pass
            self.bridge_robot.motion.finalize(MotionType.Instruction)
            logger.info("move_linear_new: motion completed")
            return 1
        except Exception as exc:
            logger.error("move_linear_new failed: %s", exc)
            return 0

    def move_joint(self, joint: List[float], speed: int = 100, start: bool = True, end: bool = True) -> int:
        try:
            if start:
                self._ensure_ready_for_motion()
                self._ensure_instruction_program()
            jp = JointPosition(body=list(joint))
            ok = self.bridge_robot.motion.move_abs_j(
                0,
                jp,
                MotionParam(speed=float(speed), pl=1.0, smooth=0, acc=1, dec=1),
            )
            if not ok:
                return 0
            if end:
                self.bridge_robot.motion.finalize(MotionType.Instruction)
                self._wait_for_motion_complete()
            return 1
        except Exception as exc:
            logger.error("move_joint failed: %s", exc)
            return 0

    def move_by_pose_list(self, poses: List[List[float]], speeds: List[int], end: bool = True) -> int:
        try:
            self._ensure_ready_for_motion()
            self._ensure_instruction_program()
            for idx, pose in enumerate(poses):
                rp = RobotPosition(x=pose[0], y=pose[1], z=pose[2], Rx=pose[3], Ry=pose[4], Rz=pose[5])
                ok = self.bridge_robot.motion.move_l(
                    idx,
                    rp,
                    MotionParam(speed=float(speeds[idx]), pl=0.0, smooth=0, acc=1, dec=1),
                    MoveStrategy.DistanceFirst,
                )
                if not ok:
                    return 0
            if end:
                logger.info('pose moving...')
                self._wait_for_motion_complete(lambda: self.bridge_robot.motion.move_l(
                    idx,                          # 捕获当前的 idx
                    rp,                           # 捕获当前的 RobotPosition
                    MotionParam(speed=float(speeds[idx]), pl=0.0, smooth=0, acc=1, dec=1),
                    MoveStrategy.DistanceFirst
                ))
                self.bridge_robot.motion.finalize(MotionType.Instruction)
            return 1
        except Exception as exc:
            logger.error("move_by_pose_list failed: %s", exc)
            return 0

    def move_by_joint_list(self, joints: List[List[float]], speeds: List[int]) -> int:
        try:
            self._ensure_ready_for_motion()
            self._ensure_instruction_program()
            for idx, joint in enumerate(joints):
                speed = speeds[idx]
                logger.info(f"发送第{idx + 1}/{len(joints)}个关节运动: 关节={joint}, 速度={speed}")
                ok = self.bridge_robot.motion.move_abs_j(
                    idx,
                    JointPosition(body=list(joint)),
                    MotionParam(speed=float(speeds[idx]), pl=0.0, smooth=0, acc=1, dec=1),
                )
                if not ok:
                    return 0
            self.bridge_robot.motion.finalize(MotionType.Instruction)
            self._wait_for_motion_complete()
            return 1
        except Exception as exc:
            logger.error("move_by_joint_list failed: %s", exc)
            return 0
    
    
        
    def move_circular(self,mid:CartesianPose,target:CartesianPose,speed:float,seq:int = 0,acc:int = 1 ,dec:int = 1,pl:int = 0):
        logger.info(f"执行圆弧运动到目标:中点{mid}，终点{target}, 速度: {speed}")
        try:
            self._ensure_ready_for_motion()
            self._ensure_instruction_program()
            p1 = RobotPosition()
            p1.set_pose(mid.to_list())
            
            p2 = RobotPosition(target)
            p2.set_pose(target.to_list())
            param = MotionParam(speed=float(speed), pl=1.0, smooth=0, acc=1, dec=1)
            

            # p_status = self.robot_service.get_program_status()
            # if p_status == ProgramStatus.STOP:
            #     if not self.robot_service.start_program("guidanceInst.pro", 0):
            #         logger.error("=====启动程序失败=====")
            #         return 0
            # elif p_status == ProgramStatus.PAUSE:
            #     if not self.robot_service.resume_program("guidanceInst.pro"):
            #         logger.error("=====恢复程序失败=====")
            #         return 0
            # else:
            #     logger.info("=====程序正在运行=====")
            
            # while not self.motion_service.is_ready(MotionType.INSTRUCTION):
            #     time.sleep(0.1)
            
            self.bridge_robot.motion.move_c(seq,p1,p2, param,MoveStrategy.DistanceFirst)
            time.sleep(0.1)

            
            while self.bridge_robot.is_moving():
                logger.info("机械臂正在运动...")
                time.sleep(1)
            
            logger.info("圆弧运动完成")
            return 1

        except Exception as e:
            logger.error(f"圆弧运动时发生异常: {e}")
            return 0
        
    def move_by_position_path(self, positions: List[List[float]], ratio: int = 1,
                               tool_no: int = 10, user_no: int = 0,
                               start: bool = True, end: bool = True) -> int:
        """
        按笛卡尔位姿路径连续运动（路径模式，区别于指令模式的 move_by_pose_list）

        Args:
            positions: 位姿点列表，每个元素为 [x, y, z, rx, ry, rz]
            ratio:     插补周期倍率 (movePath参数)，插补周期 = 2ms × ratio，取值范围 1~50
            tool_no:   工具坐标系编号（对应C++中的 toolNo=10）
            user_no:   用户坐标系编号（对应C++中的 userNo=0）
            start:     是否在运动前执行初始化
            end:       是否在运动后执行 finalize

        Returns:
            int: 成功返回1，失败返回0
        """
        if ratio < 1 or ratio > 50:
            logger.error(f"ratio 取值范围 1~50，当前: {ratio}")
            return 0
        if not positions:
            logger.error("位姿点列表为空")
            return 0

        for idx, pos in enumerate(positions):
            if len(pos) != 6:
                logger.error(f"第{idx}个位姿参数长度必须为6，当前长度: {len(pos)}")
                return 0

        logger.info(f"开始执行笛卡尔路径运动，共{len(positions)}个点, ratio={ratio}")

        try:
            if start:
                self._ensure_ready_for_motion()
                self._ensure_guidance_program()

            robot_positions = []
            for pos in positions:
                rp = RobotPosition(x=pos[0], y=pos[1], z=pos[2],
                                   Rx=pos[3], Ry=pos[4], Rz=pos[5])
                robot_positions.append(rp)

            if not self.bridge_robot.motion.send_path_pos(robot_positions, tool_no, user_no):
                logger.error("发送笛卡尔路径数据失败")
                return 0
            print("当前缓存区大小：",self.bridge_robot.motion.get_avail_buffer())
            result = self.bridge_robot.motion.move_path(ratio)
            if result != MovePathResult.Success:
                logger.error(f"启动路径运动失败: {result}")
                return 0
            
            
            logger.info("笛卡尔路径运动启动成功")

            state = 1
            times = 0
            while state:
                if times > 2:
                    logger.info("机械臂暂停运动")
                    self.bridge_robot.stop_program("guidancePos.pro")
                elif times > 4:
                    self.bridge_robot.resume_program("guidancePos.pro")
                    time.sleep(0.1)
                    while self.bridge_robot.is_moving():
                        logger.info("机械臂持续恢复运动")
                    state = 0
                times += 0.1

                




            # if end:
            #     self.bridge_robot.motion.finalize(MotionType.Path)
                # self._wait_for_motion_complete()

                # while self.bridge_robot.motion.get_avail_buffer() < 2047:
                #     time.sleep(0.1)
                # self.bridge_robot.motion.finalize(MotionType.PATH)

            logger.info("笛卡尔路径运动完成")
            return 1

        except Exception as e:
            logger.error(f"笛卡尔路径运动执行异常: {e}")
            return 0

    def move_servo_path(self, positions: List[List[float]],
                        ratio: int = 1, tool_no: int = 10, user_no: int = 0) -> int:
        """
        笛卡尔路径运动（路径模式）— 便捷方法，始终执行完整初始化和finalize
        """
        return self.move_by_position_path(positions, ratio=ratio,
                                          tool_no=tool_no, user_no=user_no,
                                          start=True, end=True)

    def move_by_joint_path(self, joints: List[List[float]], ratio: int = 1,
                        start: bool = True, end: bool = True) -> int:
        """
        关节路径运动（路径模式）

        Args:
            joints: 关节角点列表 [[j1,j2,j3,j4,j5,j6], ...]
            ratio:  插补周期倍率，周期=2ms*ratio，范围1~50
            start:  是否在运动前执行初始化
            end:    是否在运动后执行 finalize

        Returns:
            int: 成功返回1，失败返回0
        """
        if ratio < 1 or ratio > 50:
            logger.error(f"ratio 取值范围 1~50，当前: {ratio}")
            return 0
        if not joints:
            logger.error("关节角点列表为空")
            return 0

        for idx, joint in enumerate(joints):
            if len(joint) != 6:
                logger.error(f"第{idx}个关节角长度必须为6，当前: {len(joint)}")
                return 0

        logger.info(f"开始执行关节路径运动，共{len(joints)}个点, ratio={ratio}")

        try:
            if start:
                self._ensure_ready_for_motion()
                self._ensure_guidance_program()

            joint_positions = []
            for joint in joints:
                jp = JointPosition(body=joint)
                joint_positions.append(jp)

            if not self.bridge_robot.motion.send_path_joint(joint_positions):
                logger.error("发送关节路径数据失败")
                return 0

            result = self.bridge_robot.motion.move_path(ratio)
            if result != MovePathResult.Success:
                logger.error(f"启动路径运动失败: {result}")
                return 0
            logger.info("关节路径运动启动成功")

            if end:
                self.bridge_robot.motion.finalize(MotionType.PATH)
                self._wait_for_motion_complete()

            logger.info("关节路径运动完成")
            return 1

        except Exception as e:
            logger.error(f"关节路径运动执行异常: {e}")
            return 0

    # ── 轨迹规划 ──────────────────────────────────────────────────────────

    def plan_cartesian_traj(self, waypoints: List[List[float]],
                       total_time: float,
                       dt: float = 0.008) -> List[List[float]]:
        """
        S曲线笛卡尔轨迹规划

        Args:
            waypoints:  笛卡尔路径点 [[x,y,z,rx,ry,rz], ...]，需>=2个点
            total_time: 目标运动总时间 (s)
            dt:         插补周期 (s)，默认8ms

        Returns:
            时间参数化轨迹点，可传给 move_by_position_path / move_servo_path
        """
        return smooth_cartesian_traj(waypoints, total_time, dt)

    def cartesian_to_joint_traj(self, cartesian_traj: List[List[float]],
                                initial_joints: Optional[List[float]] = None
                                ) -> List[List[float]]:
        """
        将笛卡尔轨迹逐点逆解为关节角轨迹
        每点 IK 以前一点结果为初始值，保证相邻点逆解连续

        Args:
            cartesian_traj: 笛卡尔轨迹 [[x,y,z,rx,ry,rz], ...]
            initial_joints: IK 初始关节角，None 则取当前关节角

        Returns:
            List[List[float]]  关节角轨迹，可传给 move_by_joint_path()
        """
        if not cartesian_traj:
            logger.error("笛卡尔轨迹为空")
            return []

        ik_ref = initial_joints
        if ik_ref is None:
            ik_ref = self.get_joint_pose()
            if ik_ref is None:
                logger.error("无法获取当前关节角作为 IK 初始值")
                return []

        joint_traj = []
        for i, pose in enumerate(cartesian_traj):
            result = self.inverse_kinematics(pose, ik_ref)
            if result is None or len(result) != 6:
                logger.error(f"第{i}个点逆解失败: {pose}")
                return []
            joint_traj.append(result)
            ik_ref = result

        logger.info(f"逆解完成，{len(joint_traj)}个关节角点")
        return joint_traj

    def plan_and_move_position(self, waypoints: List[List[float]],
                                total_time: float, dt: float = 0.008,
                                tool_no: int = 10, user_no: int = 0,
                                start: bool = True, end: bool = True) -> int:
        """
        S曲线规划 + 笛卡尔路径执行

        Returns:
            int: 1=成功, 0=失败
        """
        traj = self.plan_cartesian_traj(waypoints, total_time, dt)
        if not traj:
            return 0
        ratio = int(dt / 0.002)
        return self.move_by_position_path(traj, ratio=ratio,
                                           tool_no=tool_no, user_no=user_no,
                                           start=start, end=end)

    def plan_and_move_joint(self, waypoints: List[List[float]],
                             total_time: float, dt: float = 0.008,
                             initial_joints: Optional[List[float]] = None,
                             start: bool = True, end: bool = True) -> int:
        """
        S曲线规划 + 逆解 + 关节路径执行

        Returns:
            int: 1=成功, 0=失败
        """
        traj = self.plan_cartesian_traj(waypoints, total_time, dt)
        if not traj:
            return 0
        joint_traj = self.cartesian_to_joint_traj(traj, initial_joints)
        if not joint_traj:
            return 0
        ratio = int(dt / 0.002)
        return self.move_by_joint_path(joint_traj, ratio=ratio,
                                        start=start, end=end)

    def plan_and_save(self, waypoints: List[List[float]],
                      total_time: float, filepath: str,
                      dt: float = 0.008) -> int:
        """
        规划轨迹并保存到文件，不执行运动

        Returns:
            int: 轨迹点数量，0=失败
        """
        traj = self.plan_cartesian_traj(waypoints, total_time, dt)
        if not traj:
            return 0
        save_trajectory(traj, filepath)
        return len(traj)

    def load_and_servo(self, filepath: str, ratio: int = 1,
                       tool_no: int = 10, user_no: int = 0) -> int:
        """
        从文件加载笛卡尔轨迹并执行

        Returns:
            int: 1=成功, 0=失败
        """
        traj = load_trajectory(filepath)
        if not traj:
            return 0
        return self.move_servo_path(traj, ratio=ratio,
                                    tool_no=tool_no, user_no=user_no)

    def load_and_joint(self, filepath: str, ratio: int = 1) -> int:
        """
        从文件加载关节轨迹并执行

        Returns:
            int: 1=成功, 0=失败
        """
        traj = load_trajectory(filepath)
        if not traj:
            return 0
        return self.move_by_joint_path(traj, ratio=ratio) 

    def move_and_wait(self, target, timeout: float = 30) -> bool:
        if self.move_linear(target, start=True, end=True) != 1:
            return False
        start = time.time()
        while self.is_moving():
            if time.time() - start > timeout:
                return False
            time.sleep(0.1)
        return True

    def move_joint_and_wait(self, target, speed, timeout: float = 30) -> bool:
        ik_ref_joint = self.get_joint_pose()
        joint_pose = self.inverse_kinematics(target.to_list(), ik_ref_joint)
        if self.move_by_joint_list(joints=[joint_pose], speeds=[speed]) != 1:
            return False
        start = time.time()
        while self.is_moving():
            if time.time() - start > timeout:
                return False
            time.sleep(0.1)
        return True

    def relative_tool_pose(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                           drx: float = 0.0, dry: float = 0.0, drz: float = 0.0, init_pose: list = None,
                           mode: str = 'linear', speed: int = 100, wait: bool = True):
        if init_pose is None:
            return -1
        current_carpose = CartesianPose(*init_pose[:6])
        T_base_tcp = pose_to_homogeneous_matrix(current_carpose, degrees=True)
        delta_pose = CartesianPose(x=dx, y=dy, z=dz, rx=drx, ry=dry, rz=drz)
        T_tool_delta = pose_to_homogeneous_matrix(delta_pose, degrees=True)
        T_target_base = np.dot(T_base_tcp, T_tool_delta)
        return homogeneous_matrix_to_pose(T_target_base, degrees=True)

    def dh_transform(self, a: float, alpha_rad: float, d: float, theta_rad: float) -> np.ndarray:
        sa = np.sin(alpha_rad)
        ca = np.cos(alpha_rad)
        st = np.sin(theta_rad)
        ct = np.cos(theta_rad)
        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0,        sa,       ca,      d],
            [0,         0,        0,      1],
        ])

    def forward_kinematics(self, joints: List[float], representation: str = 'euler'):
        T = np.eye(4)
        for i in range(len(joints)):
            T = T @ self.dh_transform(
                self.a_list[i],
                np.deg2rad(self.alpha_deg_list[i]),
                self.d_list[i],
                np.deg2rad(joints[i]) + np.deg2rad(self.offset_deg_list[i]),
            )
        if representation == 'matrix':
            return T
        pos = T[:3, 3]
        rot = T[:3, :3]
        rpy = R.from_matrix(rot).as_euler('ZYX', degrees=True)
        return [pos[0], pos[1], pos[2], rpy[2], rpy[1], rpy[0]]

    def inverse_kinematics(self, target_pose: List[float], initial_joints: Optional[List[float]] = None,
                           representation: str = 'euler', max_iter: int = 200, tol: float = 1e-6) -> List[float]:
        joint_count = len(self.a_list)
        if initial_joints is None:
            joints = np.zeros(joint_count)
        else:
            joints = np.array(initial_joints, dtype=float)

        target_pos = np.array(target_pose[:3], dtype=float)
        if representation == 'euler':
            rx, ry, rz = target_pose[3], target_pose[4], target_pose[5]
            target_rot = R.from_euler('ZYX', [rz, ry, rx], degrees=True).as_matrix()
        elif representation == 'rotvec':
            target_rot = R.from_rotvec(target_pose[3:6], degrees=True).as_matrix()
        else:
            raise ValueError(f'Unsupported representation: {representation}')

        for _ in range(max_iter):
            transform = np.eye(4)
            transform_list = []
            for i in range(joint_count):
                transform = transform @ self.dh_transform(
                    self.a_list[i],
                    np.deg2rad(self.alpha_deg_list[i]),
                    self.d_list[i],
                    np.deg2rad(joints[i]) + np.deg2rad(self.offset_deg_list[i]),
                )
                transform_list.append(transform.copy())

            current_pos = transform[:3, 3]
            current_rot = transform[:3, :3]

            err_pos = target_pos - current_pos
            rot_diff = target_rot @ current_rot.T
            err_rot = R.from_matrix(rot_diff).as_rotvec()
            error = np.concatenate([err_pos, err_rot])

            if np.linalg.norm(error) < tol:
                break

            jacobian = np.zeros((6, joint_count))
            p_end = current_pos
            for i in range(joint_count):
                if i == 0:
                    z_axis = np.array([0.0, 0.0, 1.0])
                    p_axis = np.array([0.0, 0.0, 0.0])
                else:
                    z_axis = transform_list[i - 1][:3, 2]
                    p_axis = transform_list[i - 1][:3, 3]
                jacobian[:3, i] = np.cross(z_axis, p_end - p_axis)
                jacobian[3:, i] = z_axis

            lamda = 0.1
            identity = np.eye(6)
            delta_theta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + lamda * identity, error)
            joints = joints + np.rad2deg(delta_theta)

        return joints.tolist()
    
def main():

    bridge_robot = BridgeCRobotAdapter(ip='192.168.1.12', so_path='/home/nvidia/Downloads/HD/HD_0701/third_party/crp_robot_sdk/libRobotService.so')
    bridge_robot.connect()
    bridge_robot.set_speed(50)
    pose = bridge_robot.get_tcp_pose()
    joint = bridge_robot.get_joint_pose()
    if pose and joint:
        base_pose = pose
        waypoints = [
            base_pose,
            [base_pose[0] + 20, base_pose[1],         base_pose[2],
                base_pose[3],         base_pose[4],         base_pose[5]],
            [base_pose[0] + 20.0, base_pose[1] , base_pose[2] + 20.0,
                base_pose[3],         base_pose[4],         base_pose[5]],
            base_pose,
        ]
        # bridge_robot.move_by_pose_list(poses=waypoints, speeds=[50, 50, 50, 50])
        # bridge_robot.move_linear_new(CartesianPose(*waypoints[1]),speed=100)

    #     forward_pose = bridge_robot.relative_tool_pose(dz = 50, init_pose = pose).to_list()
    #     bridge_robot.move_by_pose_list(poses=[forward_pose, pose], speeds=[50, 50])
    #     start_time = time.time()
    #     bridge_robot.switch_motion_model()
    #     end_time = time.time()
    #     print("time: ", end_time - start_time)
        bridge_robot.plan_and_move_position(waypoints, total_time=5.0, dt=0.008, tool_no=10, user_no=0)
    #     bridge_robot.switch_motion_model()
    #     bridge_robot.move_by_pose_list(poses=[forward_pose,pose], speeds=[50, 50])

    # target_pose =  [-775.3937383948448, 781.6924120558483, -69.80050462569193, 99.87115777295497, 19.744255861168373, -158.38591186339445]
    # bridge_robot.move_by_pose_list(poses=[target_pose],speeds=[50])
    # target_joint = bridge_robot.inverse_kinematics(target_pose = pose, initial_joints=joint)
    # print("目标关节角: ",target_joint)
    # bridge_robot.move_joint([112.196, 99.884, -56.131, 128.446, -5.912, -17.849], speed=40)


        # bridge_robot.close()
          
    # else:
    #     logger.error("连接失败")




if __name__=='__main__':
    main()
    
