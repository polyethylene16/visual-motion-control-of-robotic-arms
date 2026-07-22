from pathlib import Path

from crp_robot import Robot

# SDK .so 路径
# In this vendored copy the runtime library is bundled alongside test.py.
SO_PATH = str(Path(__file__).resolve().with_name("libRobotService.so"))

with Robot(SO_PATH) as robot:
    if not robot.connect("192.168.1.133"):   # 控制器 IP 地址
        raise RuntimeError(
            "Failed to connect to robot controller at 192.168.1.133. "
            "Check controller IP, host network configuration, and cable."
        )
    robot.servo_on()

    pos    = robot.get_position()   # → RobotPosition(x, y, z, Rx, Ry, Rz)
    joints = robot.get_joint()      # → JointPosition(body, ext, cfg)
    print(pos)
    print(joints)

    robot.servo_off()