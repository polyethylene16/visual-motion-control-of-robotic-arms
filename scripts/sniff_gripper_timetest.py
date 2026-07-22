from sniff_gripper import ModbusRTU
import time

mb = ModbusRTU(port='/dev/ttysWK3', timeout=0.05)
mb.connect()
t0 = time.perf_counter()
mb.write_register(0x0103, 500)   # 写入位置
t1 = time.perf_counter()
print(f"写耗时: {(t1-t0)*1000:.2f} ms")
mb.disconnect()