#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
恒力柔顺插入 —— 机械臂主动施加恒力推进

方式：开启恒力柔顺控制，Z 方向施加恒力，机械臂自己往前推。
      XY 方向开柔顺允许被动对中，力超过阈值判定插到底。
      不发任何运动指令（linear_move / servo_p），纯靠恒力驱动。

与 force_insert_step.py 的区别：
    - 本脚本：恒力柔顺驱动，主动施力，XY 柔顺可被动对中
    - force_insert_step.py：位置控制步进，被动读力判停，无柔顺对中

运行：
    /home/nvidia/data/conda/envs/transfuser/bin/python scripts/force_insert_constant.py

前提：
    - 力传感器已在 APP 中配置好型号和负载
    - Z+ 方向确认是插入方向
    - 运动路径无障碍，急停在手边
"""

import os
import sys
import time

# ── SDK 路径 ─────────────────────────────────────────────────────────────
SDK_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "third_party", "jaka-python-sdk"
))


def _ensure_sdk(path):
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if path not in ld:
        os.environ["LD_LIBRARY_PATH"] = path + ":" + ld
        os.execv(sys.executable, [sys.executable] + sys.argv)
    if path not in sys.path:
        sys.path.insert(0, path)


_ensure_sdk(SDK_PATH)
import jkrc  # noqa: E402

# ── 配置 ─────────────────────────────────────────────────────────────────
ROBOT_IP = "192.168.1.106"

# 恒力柔顺参数
CONSTANT_FORCE_N = 30.0     # Z 方向恒力 (N)，正值 = 工具 Z+ 方向推进
DAMPING = 100               # 阻尼系数
REBOUND = 0                 # 回弹力

# 停止条件
FORCE_THRESHOLD_N = 50.0    # Z 方向力超过此值则判定插到底
TIMEOUT_S = 15.0            # 最大等待时间 (s)
POLL_INTERVAL_S = 0.1       # 力检测轮询间隔 (s)


def check(ret, label):
    code = ret[0] if isinstance(ret, tuple) else ret
    if code != 0:
        print(f"[FAIL] {label}: {ret}")
        sys.exit(2)
    print(f"[ OK ] {label}")


def read_fz(robot):
    """读取 Z 方向力 (N)"""
    ret = robot.get_torque_sensor_data(3)
    if ret[0] != 0 or len(ret) < 2:
        raise RuntimeError(f"读取力传感器失败: {ret}")
    payload = ret[1]
    # 兼容不同返回格式
    if isinstance(payload, (list, tuple)) and len(payload) >= 3:
        if isinstance(payload[2], (list, tuple)):
            return float(payload[2][2])  # 嵌套格式
        return float(payload[2])         # 平铺格式
    raise RuntimeError(f"无法解析力传感器返回: {ret}")


def main():
    robot = jkrc.RC(ROBOT_IP)

    try:
        # ── 1. 连接 ──
        check(robot.login(), "login")
        check(robot.power_on(), "power_on")
        check(robot.enable_robot(), "enable_robot")

        # ── 2. 开传感器 ──
        check(robot.set_torque_sensor_mode(1), "开传感器")
        time.sleep(1)

        # ── 3. 设恒力柔顺坐标系 = 工具坐标系 ──
        check(robot.set_cst_force_ctrl_frame(0), "恒力坐标系=工具")

        # ── 4. 校零 ──
        check(robot.zero_end_sensor(), "传感器校零")
        time.sleep(0.5)

        # ── 5. 设恒力柔顺参数 ──
        # set_cst_force_ctrl_config(axis, opt, damping, target_force, rebound)
        # 1.7.2+ 接口，无 normal_track 参数
        # XY + 旋转方向：开柔顺但不施加恒力（允许被动对中）
        for axis in [0, 1, 3, 4, 5]:
            check(
                robot.set_cst_force_ctrl_config(axis, 1, DAMPING, 0, 0),
                f"axis={axis} 柔顺(无恒力)"
            )
        # Z 方向：恒力推进
        check(
            robot.set_cst_force_ctrl_config(2, 1, DAMPING, CONSTANT_FORCE_N, REBOUND),
            f"axis=Z 恒力={CONSTANT_FORCE_N}N"
        )

        # ── 6. 开启恒力柔顺 ──
        check(robot.enable_cst_force_ctrl(1), "开启恒力柔顺")
        time.sleep(0.2)

        # ── 7. 等待插入完成 ──
        print(f"\n恒力 {CONSTANT_FORCE_N}N 推进中，等待力超过 {FORCE_THRESHOLD_N}N 停止...")
        print(f"超时: {TIMEOUT_S}s\n")

        start_time = time.time()
        while True:
            elapsed = time.time() - start_time
            fz = read_fz(robot)
            print(f"  t={elapsed:.1f}s  fz={fz:+.2f}N")

            if abs(fz) >= FORCE_THRESHOLD_N:
                print(f"\n[ OK ] 力阈值触发: fz={fz:+.2f}N，插入完成")
                break

            if elapsed >= TIMEOUT_S:
                print(f"\n[WARN] 超时 {TIMEOUT_S}s，未达到力阈值")
                break

            time.sleep(POLL_INTERVAL_S)

    except Exception as exc:
        print(f"[FAIL] {exc}")
        try:
            robot.motion_abort()
        except Exception:
            pass
        raise

    finally:
        # ── 8. 关闭力控 ──
        try:
            robot.enable_cst_force_ctrl(0)
            print("[ OK ] 关闭恒力柔顺")
        except Exception as exc:
            print(f"[WARN] 关闭力控失败: {exc}")
        try:
            robot.logout()
            print("[ OK ] logout")
        except Exception:
            pass


if __name__ == "__main__":
    main()
