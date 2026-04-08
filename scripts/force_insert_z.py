#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
沿工具坐标系 Z 轴力控移动 5cm —— 最小可运行脚本

与 force_insert_smoke.py 的区别见文件末尾注释。

运行：
    /home/nvidia/data/conda/envs/transfuser/bin/python scripts/force_insert_z.py

前提：
    [ ] 充电枪 TCP 已在 APP 中配置
    [ ] 力传感器已启用、负载已配置
    [ ] Z+ 方向已通过 smoke 的 Step 2 确认是插入方向
    [ ] 运动路径无障碍，急停在手边

注意：jkrc linear_move 的 INCR 模式（move_mode=1）相对哪个坐标系，
SDK 文档没有明确说明。为保证沿工具 Z 轴移动的可靠性，本脚本采用
读当前 TCP → offset_pose_along_tool_axis 计算绝对目标 → ABS 模式
（move_mode=0）的方式运动。
"""

import os
import sys
import time

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from robovision.geometry.transforms import offset_pose_along_tool_axis

# ── 配置 ──────────────────────────────────────────────────────────────────
ROBOT_IP        = "192.168.1.106"
SDK_PATH        = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "third_party", "jaka-python-sdk"
))

DZ_MM           = 50.0    # 沿工具 Z 轴移动距离 (mm)
SPEED_MMPS      = 20.0    # 运动速度 (mm/s)
TARGET_FORCE_N  = 10.0    # Z 轴恒力目标 (N)
DAMPING         = 80.0    # 阻尼系数（ft_user）
# ─────────────────────────────────────────────────────────────────────────


def _ensure_sdk(path):
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if path not in ld:
        os.environ["LD_LIBRARY_PATH"] = path + ":" + ld
        os.execv(sys.executable, [sys.executable] + sys.argv)
    if path not in sys.path:
        sys.path.insert(0, path)


_ensure_sdk(SDK_PATH)
import jkrc  # noqa: E402


def check(ret, label):
    code = ret[0] if isinstance(ret, tuple) else ret
    if code != 0:
        print(f"[FAIL] {label}: {ret}")
        sys.exit(2)
    print(f"[ OK ] {label}")


robot = jkrc.RC(ROBOT_IP)

# 1. 连接
check(robot.login(),        "login")
check(robot.power_on(),     "power_on")
check(robot.enable_robot(), "enable_robot")

# 2. 力控初始化
check(robot.set_torque_sensor_mode(1), "set_torque_sensor_mode(1)")
check(robot.set_ft_ctrl_frame(1),      "set_ft_ctrl_frame(工具坐标系)")  # 1=工具坐标系
check(robot.zero_end_sensor(),         "zero_end_sensor")
time.sleep(0.5)

# 3. 柔顺参数：只开 Z 轴 (axis=3)
# set_ft_ctrl_config(tuple): (axis, opt, ft_user/阻尼, ft_rebound, ft_constant/恒力, ft_normal_track)
# axis: 1=Fx 2=Fy 3=Fz 4=Mx 5=My 6=Mz
for axis in [1, 2, 4, 5, 6]:
    check(robot.set_ft_ctrl_config((axis, 0, DAMPING, 0.0, 0.0, 0.0)), f"ft_ctrl_config axis={axis} off")
check(robot.set_ft_ctrl_config((3, 1, DAMPING, 0.0, TARGET_FORCE_N, 0.0)), "ft_ctrl_config axis=3(Z) on")

# 4. 开柔顺
check(robot.set_ft_ctrl_mode(1), "set_ft_ctrl_mode(1) 开恒力柔顺")
time.sleep(0.2)

# 5. 沿工具 Z 轴移动（offset_pose_along_tool_axis + ABS 模式）
ret = robot.get_tcp_position()
if ret[0] != 0:
    print(f"[FAIL] get_tcp_position: {ret}")
    sys.exit(2)
tcp_raw = ret[1]  # [x_mm, y_mm, z_mm, rx_rad, ry_rad, rz_rad]
print(f"当前位姿(raw): {tcp_raw}")

# 转为 [x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg] 给 offset_pose_along_tool_axis 使用
tcp_deg = [
    tcp_raw[0], tcp_raw[1], tcp_raw[2],
    float(np.degrees(tcp_raw[3])),
    float(np.degrees(tcp_raw[4])),
    float(np.degrees(tcp_raw[5])),
]
target_deg = offset_pose_along_tool_axis(tcp_deg, DZ_MM, axis='z')
print(f"目标位姿(deg): {target_deg}")

# jkrc linear_move 需要弧度
target_rad = [
    target_deg[0], target_deg[1], target_deg[2],
    float(np.radians(target_deg[3])),
    float(np.radians(target_deg[4])),
    float(np.radians(target_deg[5])),
]

print(f"→ 沿工具 Z 轴移动 {DZ_MM} mm @ {SPEED_MMPS} mm/s (ABS 模式) ...")
check(robot.linear_move(target_rad, 0, True, SPEED_MMPS), "linear_move ABS")
ret = robot.get_tcp_position()
print(f"到达位姿(raw): {ret[1]}")

# 6. 关闭力控
check(robot.set_ft_ctrl_mode(0),       "set_ft_ctrl_mode(0) 关柔顺")
check(robot.set_torque_sensor_mode(0), "set_torque_sensor_mode(0) 关传感器")

robot.logout()
print("完成。")


# ═══════════════════════════════════════════════════════════════════════════
# 与 force_insert_smoke.py 的区别
# ═══════════════════════════════════════════════════════════════════════════
#
# 维度              force_insert_smoke.py              force_insert_z.py（本脚本）
# ──────────────── ──────────────────────────────── ──────────────────────────────
# 目的             验证 API / 探明字段顺序 / 确认方向  直接执行力控移动，假设上述已知
# 交互性           每步需按 ENTER 确认              全自动，无交互
# 步骤数           5 个 Step，覆盖完整生命周期        单一流程，连接→力控→移动→断开
# 运动量           Step2: Z+30mm 纯位置验证方向       Z+50mm 力控运动
#                 Step4: Z+5mm @ 2mm/s 静态手推测试
# API 验证         set 后立即 get 读回比对字段顺序     不验证，直接用
# 旋转柔顺         可选 Rx/Ry 柔顺（USE_ROT_COMPLIANCE）  仅 Fz，其余刚性
# 软限位           设置 30N / 5N·m                  未设置（依赖 APP 里的配置）
# 用途定位         首次调试 / 机制不确定时跑           smoke 通过后的日常集成调用
# 运动模式         INCR (move_mode=1)               offset_pose + ABS (move_mode=0)
#                                                  原因: jkrc INCR 模式参考系不明确
