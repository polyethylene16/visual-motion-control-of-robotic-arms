"""
机械臂工具坐标系切换 + 安全检查 helper | Tool Coordinate Helpers

与具体 driver 无关，只依赖 RobotBase 的 set_tool_id / get_tool_id 接口。
"""

import logging
import time

from robovision.robot.base import RobotBase

logger = logging.getLogger(__name__)

TOOL_SWITCH_TIMEOUT = 2.0
TOOL_SWITCH_SETTLE_SEC = 0.1


def get_tool_id(robot):
    """读取当前工具 ID。robot 为 None 或无此接口时返回 None。"""
    if robot is None or not hasattr(robot, 'get_tool_id'):
        return None
    try:
        return robot.get_tool_id()
    except Exception as exc:
        logger.warning("读取工具 ID 失败: %s", exc)
        return None


def set_tool_id(robot, tool_id, label=None):
    """单次切换尝试。返回 True/False。"""
    if robot is None or not hasattr(robot, 'set_tool_id'):
        return True
    try:
        ret = robot.set_tool_id(tool_id)
    except Exception as exc:
        logger.warning("set_tool_id(%d) 异常: %s", tool_id, exc)
        return False
    ok = (ret == 0 or ret is True)
    desc = label or str(tool_id)
    if ok:
        logger.info("工具 ID 设置 → %s", desc)
    else:
        logger.warning("工具 ID 设置失败 → %s (%s)", desc, ret)
    return ok


def _has_real_tool_method(robot, method_name):
    """Return whether robot really overrides the RobotBase tool API method."""
    if robot is None:
        return False

    bound = getattr(robot, method_name, None)
    if not callable(bound):
        return False

    impl = getattr(type(robot), method_name, None)
    base_impl = getattr(RobotBase, method_name, None)
    return impl is not None and impl is not base_impl


def ensure_tool_id(robot, tool_id, label=None,
                   timeout=TOOL_SWITCH_TIMEOUT,
                   settle_sec=TOOL_SWITCH_SETTLE_SEC):
    """切换并轮询确认生效，避免读位姿或发运动时仍处于旧工具系。

    如果机器人不支持工具坐标系切换（没有 set_tool_id 和 get_tool_id），
    或者 set_tool_id 返回失败值，则直接返回 True，跳过相关操作。
    """
    if robot is None:
        return False
    # 检查机器人是否支持工具坐标系切换
    has_set = _has_real_tool_method(robot, 'set_tool_id')
    has_get = _has_real_tool_method(robot, 'get_tool_id')
    if not has_set:
        # 机器人未实现真实的工具切换接口，跳过
        return True

    if not set_tool_id(robot, tool_id, label=label):
        return False
    if not has_get:
        # 机器人支持设置但不支持读取，无法确认，直接返回
        return True
    deadline = time.time() + float(timeout)
    last_id = None
    while time.time() < deadline:
        last_id = get_tool_id(robot)
        if last_id == tool_id:
            if settle_sec > 0:
                time.sleep(float(settle_sec))
            return True
        time.sleep(0.05)
    logger.warning("工具 ID 切换超时，期望=%s 实际=%s", tool_id, last_id)
    return False


def get_tcp_pose_in_tool(robot, tool_id, label=None):
    """临时切到指定工具读 TCP，读完恢复原工具。"""
    prev = get_tool_id(robot)
    changed = prev is not None and prev != tool_id
    if changed and not ensure_tool_id(robot, tool_id, label=label):
        return None
    try:
        pose = robot.get_tcp_pose()
    except Exception as exc:
        logger.warning("读取 tool %s TCP 失败: %s", label or tool_id, exc)
        pose = None
    if changed and prev is not None:
        ensure_tool_id(robot, prev, label=f"恢复到 tool {prev}")
    return pose


def check_oneshot_safety(trans_mm, rot_deg, max_trans, max_rot):
    """检查单次运动是否超出安全阈值。返回 (safe, reason)。"""
    if trans_mm > max_trans:
        return False, (f"平移 {trans_mm:.1f} mm 超过阈值 {max_trans:.1f} mm，"
                       "请手动移近后重试或增大 --max-trans")
    if rot_deg > max_rot:
        return False, (f"旋转 {rot_deg:.2f} deg 超过阈值 {max_rot:.1f} deg，"
                       "请手动调整姿态后重试或增大 --max-rot")
    return True, ""
