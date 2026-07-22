from gripper_controller import GripperController
import time

gripper = GripperController()
gripper.connect()

# 测试读寄存器（例如读取位置反馈 0x0202）
t0 = time.perf_counter()
pos = gripper.get_current_position()
t1 = time.perf_counter()
print(f"读位置耗时: {(t1-t0)*1000:.2f} ms")

# 测试写寄存器（例如写位置控制 0x0103 = 500）
t0 = time.perf_counter()
success = gripper.set_position(500)
t1 = time.perf_counter()
print(f"写位置耗时: {(t1-t0)*1000:.2f} ms, 成功={success}")

gripper.disconnect()