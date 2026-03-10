"""
机械臂接口 | Robot Interfaces

支持的驱动：
- jaka: JAKA 协作机器人（jkrc SDK）
- modbus: Modbus TCP 通用机械臂（pymodbus）
"""

from robovision.robot.base import RobotBase


def build_robot(robot_cfg) -> RobotBase:
    """
    根据配置创建机械臂实例。

    Args:
        robot_cfg: RobotConfig 实例，包含 driver/ip/sdk_path/port 等字段

    Returns:
        RobotBase 子类实例
    """
    driver = getattr(robot_cfg, 'driver', 'jaka')
    if driver == 'jaka':
        from robovision.robot.jaka import JAKARobot
        return JAKARobot(ip=robot_cfg.ip, sdk_path=robot_cfg.sdk_path)
    elif driver == 'modbus':
        from robovision.robot.modbus import ModbusRobot
        port = getattr(robot_cfg, 'port', 502)
        return ModbusRobot(ip=robot_cfg.ip, port=port)
    else:
        raise ValueError(f"未知 robot driver: {driver}")
