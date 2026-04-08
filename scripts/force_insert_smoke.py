#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
节卡 SDK 力控功能 —— 烟雾测试 | JAKA Force Control Smoke Test

目的（不验证业务逻辑，只钉住基础设施）：
    1. 节卡 Python SDK 的力控 API 在 jkrc 里调用方式正确
    2. set_ft_ctrl_config 的 tuple 字段顺序到底是什么（**直接 set 后 get 回来比对**）
    3. 工具坐标系的 Z+ 是否就是充电枪的插入方向
    4. 校零后传感器读数是否归零
    5. 开启平移+转动柔顺后，手动推/扭机械臂能否在对应方向上让
    6. soft_limit 触发后会发生什么、如何恢复

设计原则：
    - 单文件、零依赖、硬编码参数（除 IP/SDK 路径之外）
    - 每一步都 print，每一步都需要人工按 ENTER 确认才执行下一步
    - 出错立刻停（不要 try/except 兜底，bug 就是要被看到）
    - 全程站在急停按钮旁边手动盯！

运行：
    /home/nvidia/data/conda/envs/transfuser/bin/python \
        scripts/force_insert_smoke.py

第一次跑之前手动确认：
    [ ] 充电枪已装上 TCP，TCP 偏移已在 APP 中配好
    [ ] 末端力传感器已在 APP 中正确启用、负载已辨识/配置好
    [ ] 机械臂周围至少 30cm 自由空间，没有任何东西可以撞到充电枪
    [ ] 急停按钮在手边
"""

import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from robovision.robot.force_control import (
    AXIS_FX,
    AXIS_FY,
    AXIS_FZ,
    AXIS_MX,
    AXIS_MY,
    AXIS_MZ,
    FT_FRAME_TOOL,
    apply_ft_ctrl_config,
    ft_ctrl_config_args,
    prepare_force_control,
)

# ─────────────────────────────────────────────────────────────────────────
# 配置区（改这里）
# ─────────────────────────────────────────────────────────────────────────
ROBOT_IP   = "192.168.1.106"
SDK_PATH   = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "third_party", "jaka-python-sdk"
))

# 测试参数 —— 故意保守
TEST_DZ_MM             = 30.0   # 测试位移：只走 3cm，留足回退空间
TEST_SPEED_MMPS        = 5.0    # 测试速度：5mm/s，慢到可以人工干预
TARGET_FORCE_N         = 10.0   # 柔顺控制目标接触力
DAMPING                = 80.0   # 阻尼系数 ft_user，越大越粘
SOFT_LIMIT_F_N         = 30.0   # 软限位 力 (N)
SOFT_LIMIT_T_NM        = 5.0    # 软限位 力矩 (N·m)
TOOL_FRAME_FOR_FT      = FT_FRAME_TOOL  # 力控坐标系：0=工具坐标系

# 转动柔顺
ROT_DAMPING            = 60.0   # 旋转轴阻尼系数（单位与平移略有不同，60 是保守起点）
USE_ROT_COMPLIANCE     = True   # Step 3/4 是否开启 Rx/Ry 柔顺
                                # False → 退回到原版"只 Z 平移柔顺"做回归对比
# ─────────────────────────────────────────────────────────────────────────


# ─── SDK 路径加载（与 robovision/robot/jaka.py 一致的方式）─────────────────
def _ensure_sdk_path(sdk_path: str) -> None:
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if sdk_path not in ld:
        os.environ["LD_LIBRARY_PATH"] = sdk_path + ":" + ld
        # SDK 要求重启进程让 LD_LIBRARY_PATH 生效
        os.execv(sys.executable, [sys.executable] + sys.argv)
    if sdk_path not in sys.path:
        sys.path.insert(0, sdk_path)


_ensure_sdk_path(SDK_PATH)
import jkrc  # noqa: E402  延迟导入


# ─── 小工具 ──────────────────────────────────────────────────────────────
def hr(title: str = "") -> None:
    bar = "─" * 70
    print(f"\n{bar}")
    if title:
        print(f"  {title}")
        print(bar)


def pause(prompt: str = "按 ENTER 继续，Ctrl+C 退出 ...") -> None:
    try:
        input(f"\n>>> {prompt}")
    except KeyboardInterrupt:
        print("\n用户中止。")
        sys.exit(130)


def check(ret, what: str) -> None:
    """jkrc 的接口几乎都返回 (errno, ...)。统一检查。"""
    if isinstance(ret, tuple):
        code = ret[0]
    elif isinstance(ret, int):
        code = ret
    else:
        code = -999
    print(f"  [{what}] -> {ret}")
    if code != 0:
        print(f"  ❌ {what} 失败 (code={code})。停止。")
        sys.exit(2)


def print_pose(robot, label: str = "TCP") -> list:
    ret = robot.get_tcp_position()
    if ret[0] != 0:
        print(f"  ⚠ get_tcp_position 失败: {ret}")
        return None
    p = ret[1]
    print(f"  {label}: x={p[0]:8.2f} y={p[1]:8.2f} z={p[2]:8.2f}  "
          f"rx={p[3]:7.4f} ry={p[4]:7.4f} rz={p[5]:7.4f}  (mm, rad)")
    return list(p)


def print_force(robot, label: str = "F/T") -> tuple:
    """
    读取末端力传感器数据。jkrc 里通常返回 (errno, [fx, fy, fz, tx, ty, tz])
    具体字段顺序由本步骤的输出来确认。
    """
    try:
        ret = robot.get_torque_sensor_data()
    except Exception as e:
        print(f"  ⚠ get_torque_sensor_data 异常: {e}")
        return None
    print(f"  {label}: {ret}")
    return ret


# ═════════════════════════════════════════════════════════════════════════
# Step 0  连接、上电、使能
# ═════════════════════════════════════════════════════════════════════════
def step0_connect(robot):
    hr("Step 0  连接 / 上电 / 使能")
    print("目标：基础连接打通，确认机械臂在线。")
    pause()
    check(robot.login(),         "login")
    check(robot.power_on(),      "power_on")
    check(robot.enable_robot(),  "enable_robot")
    print_pose(robot, "起始位姿")


# ═════════════════════════════════════════════════════════════════════════
# Step 1  读取力传感器原始数据 + 校零
# ═════════════════════════════════════════════════════════════════════════
def step1_sensor_basic(robot):
    hr("Step 1  力传感器基本读数 + 校零")
    print("目标：")
    print("  (a) 确认 get_torque_sensor_data 返回什么格式 (errno + 6 路 F/T)")
    print("  (b) 校零后六路读数应当 ≈ 0（充电枪悬空、不接触任何东西时）")
    print()
    print("⚠ 校零前请确保充电枪不受外力（不要扶它，不要接触任何物体）")
    pause()

    print("  → 校零前的读数：")
    print_force(robot, "before zero")

    print("\n  → reset 力控状态并调用 zero_end_sensor() ...")
    check(prepare_force_control(robot, frame=TOOL_FRAME_FOR_FT), "prepare_force_control")
    time.sleep(0.5)

    print("\n  → 校零后的读数（理论上应该 ≈ 0）：")
    print_force(robot, "after zero")


# ═════════════════════════════════════════════════════════════════════════
# Step 2  纯位置运动验证 Z+ 方向（不开力控）
# ═════════════════════════════════════════════════════════════════════════
def step2_verify_z_direction(robot):
    hr("Step 2  纯位置运动 —— 确认 Z+ 是充电枪的插入方向")
    print("目标：在不开力控的前提下，命令 Z+30mm 增量直线运动，肉眼确认")
    print("      机械臂确实朝『充电枪向前插』的方向运动。")
    print()
    print(f"  动作：linear_move INCR [0,0,+{TEST_DZ_MM:.0f},0,0,0] @ {TEST_SPEED_MMPS}mm/s")
    print("  ⚠ 这是【纯位置】运动，不开柔顺。如果方向错了，立刻按急停！")
    pause()

    p_before = print_pose(robot, "运动前")
    # linear_move(end_pos, move_mode, is_block, speed)
    #   move_mode: 0=ABS, 1=INCR
    ret = robot.linear_move([0, 0, TEST_DZ_MM, 0, 0, 0], 1, True, TEST_SPEED_MMPS)
    check(ret, "linear_move Z+")
    p_after = print_pose(robot, "运动后")

    if p_before and p_after:
        dz = p_after[2] - p_before[2]
        print(f"\n  实际 Δz = {dz:+.2f} mm  (期望约 {TEST_DZ_MM:+.2f} mm)")
        if abs(dz - TEST_DZ_MM) > 2:
            print("  ⚠ Δz 偏差超过 2mm，说明工具坐标系 Z 可能不是想象中的方向！")
        else:
            print("  ✅ Z+ 方向看起来是对的")

    print("\n现在准备退回原点：linear_move Z−30mm")
    pause()
    check(robot.linear_move([0, 0, -TEST_DZ_MM, 0, 0, 0], 1, True, TEST_SPEED_MMPS),
          "linear_move Z- (return)")
    print_pose(robot, "回到")


# ═════════════════════════════════════════════════════════════════════════
# Step 3  软限位 + 力控参数配置（关键：探明 tuple 字段顺序）
# ═════════════════════════════════════════════════════════════════════════
def step3_configure_ft(robot):
    hr("Step 3  设置软限位 + 力控参数（探明字段顺序）")
    print("目标：")
    print("  (a) 设软限位 (Fxyz=30N, Txyz=5N·m) 作为最后一道安全防线")
    print("  (b) 给 Z 轴设柔顺：opt=1, ft_user(damping)=80, ft_constant=10N")
    if USE_ROT_COMPLIANCE:
        print(f"  (c) 给 Rx/Ry 设柔顺：opt=1, ft_user={ROT_DAMPING}, 目标力矩=0")
        print("       → 充电枪可被外部力矩'拨'到正确角度（自适应对正姿态）")
        print("       → Rz 仍刚性，防止充电枪绕自身轴线被扭转")
    else:
        print("  (c) Rx/Ry/Rz 全部 opt=0 刚性  (USE_ROT_COMPLIANCE=False)")
    print("  (d) 立刻 get_ft_ctrl_config 把它读回来，验证字段顺序对不对")
    print("       ⚠ 重点核对 axis=4、axis=5 的 opt 是否为 1")
    pause()

    # ── soft limit ──
    # 节卡 Python 通常接受 6 元素 list/tuple: [Fx, Fy, Fz, Tx, Ty, Tz]
    soft_limit = [SOFT_LIMIT_F_N] * 3 + [SOFT_LIMIT_T_NM] * 3
    print(f"  → set_torque_sensor_soft_limit({soft_limit})")
    ret = robot.set_torque_sensor_soft_limit(soft_limit)
    check(ret, "set_torque_sensor_soft_limit")

    # ── 力控坐标系 ──
    print(f"\n  → set_ft_ctrl_frame({TOOL_FRAME_FOR_FT})  # 0=工具坐标系")
    ret = robot.set_ft_ctrl_frame(TOOL_FRAME_FOR_FT)
    check(ret, "set_ft_ctrl_frame")

    # ── 设置 6 个轴的 admittance 参数 ──
    # ⚠ 节卡 Python 绑定的字段顺序需要本步骤验证。
    #   PDF C++ struct 字段顺序: { axis, opt, ft_user, ft_rebound, ft_constant, ft_normal_track }
    #   Python 我们假设是同样顺序，先 set 再 get 比对
    #
    # 本轮柔顺策略：
    #   Z (axis=2)    : opt=1, ft_constant=10N → 主动压紧 (插入推力)
    #   Rx/Ry (3,4)   : opt=1, ft_constant=0   → 任意外力矩都让步 → 端口角度偏差自动吸收
    #                                            （仅当 USE_ROT_COMPLIANCE=True 时）
    #   Rz (axis=5)   : opt=0 (刚性)           → 防止充电枪绕自身轴线被扭转损坏接口
    #   X/Y (0,1)     : 本轮仍 opt=0           → 保持"一次只引入一个新维度"的烟雾节奏
    #                                            （X/Y 平移柔顺留给下一次迭代）
    print("\n  → 配置 6 个轴的力控参数：")
    for axis in range(6):
        if axis == AXIS_FZ:  # Z 平移：目标力 10N
            cfg = ft_ctrl_config_args(axis, 1, DAMPING, 0.0, TARGET_FORCE_N, 0.0)
        elif axis in (AXIS_MX, AXIS_MY) and USE_ROT_COMPLIANCE:  # Rx, Ry：目标力矩 0（自适应对正）
            cfg = ft_ctrl_config_args(axis, 1, ROT_DAMPING, 0.0, 0.0, 0.0)
        else:  # X/Y/Rz 保持刚性
            cfg = ft_ctrl_config_args(axis, 0, DAMPING, 0.0, 0.0, 0.0)
        print(f"     set_ft_ctrl_config(axis={axis}) -> {cfg}")
        ret = apply_ft_ctrl_config(robot, *cfg)
        check(ret, f"set_ft_ctrl_config axis={axis}")

    # ── 读回来核对 ──
    print("\n  → 读回 6 个轴的配置（关键步骤！比对 set 进去的内容）：")
    for axis in range(6):
        try:
            ret = robot.get_ft_ctrl_config(axis)
            print(f"     axis={axis}: {ret}")
        except Exception as e:
            print(f"     axis={axis}: 读取异常 {e}")

    print("\n  ✅ 核对要点：")
    print("     - axis=2 那一行的 ft_constant 是不是 10？damping 是不是 80？opt=1?")
    if USE_ROT_COMPLIANCE:
        print(f"     - axis=3 / axis=4 的 opt 是不是 1？damping 是不是 {ROT_DAMPING}？")
        print("     - axis=5 (Rz) 的 opt 必须仍是 0")
    print("     - opt 字段位置对不对？")
    print("     - 如果字段顺序不对，回来改 cfg tuple 的字段顺序再跑一遍")


# ═════════════════════════════════════════════════════════════════════════
# Step 4  开启柔顺模式 —— 静态测试（机械臂不动，用手推）
# ═════════════════════════════════════════════════════════════════════════
def step4_static_compliance(robot):
    hr("Step 4  开启柔顺 —— 静态推动 + 扭动测试")
    print("目标：开启 ft_ctrl_mode 后，发一个【极小】的运动指令把伺服环跑起来，")
    print("      然后【用手对充电枪施加】不同方向的力 / 力矩，观察机械臂的反应。")
    print()
    print("预期反应（USE_ROT_COMPLIANCE=True 时）：")
    print("  • 横推 X 或 Y 方向    → 推不动（X/Y 仍 opt=0 刚性）")
    print("  • Z 方向手压          → 让步直到 ≈10N（Z opt=1, 目标力 10N）")
    print("  • 轻扭枪头绕 X 或 Y   → 能感到明显让步（Rx/Ry opt=1, 目标力矩 0）")
    print("  • 试图绕 Z 自转枪头   → 扭不动（Rz 仍 opt=0 刚性，保护接口）")
    print()
    print("⚠ 你将真正接触机械臂。先确认：")
    print("  - 急停在手边")
    print("  - 充电枪没顶到任何东西")
    print("  - 旁边没有杂物")
    pause()

    print("  → 重新 reset 力控状态并校零（防止上次柔顺/告警残留）")
    check(prepare_force_control(robot, frame=TOOL_FRAME_FOR_FT), "prepare_force_control")
    time.sleep(0.3)

    # 节卡有两种模式：
    #   方案 a: 用 servo 模式 + 柔顺（PDF 例程 1）—— 必须连续发 servo_p
    #   方案 b: 用普通 linear_move + 柔顺（PDF 例程 2）—— 简单但不易"原地不动"
    # 这里走方案 b，发一个极小的动作（Z+5mm 慢速）让运动指令存在期间用手推
    print("\n  → set_ft_ctrl_mode(1) 开柔顺")
    check(robot.set_ft_ctrl_mode(1), "set_ft_ctrl_mode(1)")
    time.sleep(0.2)

    print(f"\n  → linear_move INCR Z+5mm @ 2 mm/s （极慢，留 ~2.5 秒给你推/扭）")
    print("     ⚠ 在这 2.5 秒内对充电枪施力：")
    print("        - 第一次跑：试 Z 方向手压（应该让到 ≈10N）")
    print("        - 第二次跑：试横推 X/Y（应推不动）")
    print("        - 第三次跑：轻扭枪头绕 X 或 Y 轴（应能感到让步）")
    print("        - 第四次跑：试绕 Z 自转枪头（应扭不动）")
    pause()
    check(robot.linear_move([0, 0, 5, 0, 0, 0], 1, True, 2.0),
          "linear_move slow Z+5")
    print_pose(robot, "运动后")
    # 完整 6 路 F/T —— 转动柔顺验证的关键：tx/ty 在手扭时应有非零读数
    print("  → 完整 6 路 F/T 读数（fx/fy/fz/tx/ty/tz）：")
    print_force(robot, "运动后 F/T")

    print("\n  → set_ft_ctrl_mode(0) 关柔顺")
    check(robot.set_ft_ctrl_mode(0), "set_ft_ctrl_mode(0)")

    print("\n  → 退回原位 Z-5mm")
    pause()
    check(robot.linear_move([0, 0, -5, 0, 0, 0], 1, True, 5.0),
          "linear_move return")


# ═════════════════════════════════════════════════════════════════════════
# Step 5  收尾
# ═════════════════════════════════════════════════════════════════════════
def step5_cleanup(robot):
    hr("Step 5  收尾")
    print("  → 确认柔顺模式已关闭")
    try:
        ret = robot.get_ft_ctrl_mode()
        print(f"     get_ft_ctrl_mode -> {ret}")
    except Exception:
        pass
    try:
        robot.set_ft_ctrl_mode(0)
    except Exception:
        pass

    print("\n  → logout")
    try:
        robot.logout()
    except Exception:
        pass
    print("\n✅ 烟雾测试结束。把上面所有 print 输出复制下来给我，我们一起核对字段顺序。")


# ═════════════════════════════════════════════════════════════════════════
# 主入口
# ═════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 70)
    print("  JAKA 力控烟雾测试")
    print(f"  IP: {ROBOT_IP}    SDK: {SDK_PATH}")
    print(f"  测试位移: {TEST_DZ_MM} mm    速度: {TEST_SPEED_MMPS} mm/s")
    print(f"  目标力: {TARGET_FORCE_N} N    阻尼: {DAMPING}")
    print(f"  软限位: 力 {SOFT_LIMIT_F_N}N / 力矩 {SOFT_LIMIT_T_NM}N·m")
    print("=" * 70)
    print()
    print("⚠⚠⚠ 安全检查 ⚠⚠⚠")
    print("  [ ] 充电枪 TCP 已配置")
    print("  [ ] 力传感器在 APP 中已启用、负载已配置")
    print("  [ ] 机械臂周围 30cm 内无障碍")
    print("  [ ] 急停按钮在手边")
    pause("以上全部确认后按 ENTER 开始")

    robot = jkrc.RC(ROBOT_IP)

    try:
        step0_connect(robot)
        step1_sensor_basic(robot)
        step2_verify_z_direction(robot)
        step3_configure_ft(robot)
        step4_static_compliance(robot)
    finally:
        step5_cleanup(robot)


if __name__ == "__main__":
    main()
