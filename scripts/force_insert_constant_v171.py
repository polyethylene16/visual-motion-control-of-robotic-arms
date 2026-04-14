#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
恒力柔顺插入 —— 1.7.1 兼容接口版本

使用 1.7.1 老接口（set_admit_ctrl_config / set_compliant_type / set_ft_ctrl_frame）。
适用于控制器版本 < 1.7.2 的机械臂。

1.7.2+ 控制器请使用 force_insert_constant.py。

运行：
    /home/nvidia/data/conda/envs/transfuser/bin/python scripts/force_insert_constant_v171.py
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
FORCE_THRESHOLD_N = 40.0    # Z 方向力超过此值则判定插到底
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
    if isinstance(payload, (list, tuple)) and len(payload) >= 3:
        if isinstance(payload[2], (list, tuple)):
            return float(payload[2][2])
        return float(payload[2])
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

        # ── 3. 设力控坐标系 = 工具坐标系（1.7.1 统一接口）──
        check(robot.set_ft_ctrl_frame(0), "力控坐标系=工具")

        # ── 4. 校零 ──
        check(robot.zero_end_sensor(), "传感器校零")
        time.sleep(0.5)

        # ── 5. 设恒力柔顺参数（1.7.1 接口）──
        # set_admit_ctrl_config(axis, opt, damping, rebound, constant_force, normal_track)
        # XY + 旋转方向：开柔顺但不施加恒力（允许被动对中）
        for axis in [0, 1, 3, 4, 5]:
            check(
                robot.set_admit_ctrl_config(axis, 1, DAMPING, 0, 0, 0),
                f"axis={axis} 柔顺(无恒力)"
            )
        # Z 方向：恒力推进
        check(
            robot.set_admit_ctrl_config(2, 1, DAMPING, REBOUND, CONSTANT_FORCE_N, 0),
            f"axis=Z 恒力={CONSTANT_FORCE_N}N"
        )

        # ── 6. 开启恒力柔顺（1.7.1 接口，分两步兼容 1.7.2）──
        check(robot.set_compliant_type(1, 0), "校零+初始化")
        time.sleep(1)
        check(robot.set_compliant_type(0, 1), "开启恒力柔顺")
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
        # ── 8. 关闭力控（1.7.1 接口）──
        try:
            robot.set_compliant_type(0, 0)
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
