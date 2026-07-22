#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import time
import threading
import argparse
import argcomplete
from threading import Lock

# ─────────────────────────────────────────────
# 高性能 Modbus RTU 类
# ─────────────────────────────────────────────
class ModbusRTU:
    def __init__(self, port, baudrate=115200, slave_id=4, timeout=0.05):
        self.port = port
        self.baudrate = baudrate
        self.slave_id = slave_id
        self.timeout = timeout
        self.ser = None
        self._lock = Lock()

    @staticmethod
    def crc16(data: bytes) -> int:
        crc = 0xFFFF
        for b in data:
            crc ^= b
            for _ in range(8):
                if crc & 1:
                    crc = (crc >> 1) ^ 0xA001
                else:
                    crc >>= 1
        return crc

    def connect(self):
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            return True
        except Exception as e:
            print(f"串口打开失败: {e}")
            return False

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            self.ser = None

    def _send_raw(self, data: bytes) -> bytes:
        with self._lock:
            if not self.ser or not self.ser.is_open:
                raise RuntimeError("串口未连接")
            self.ser.reset_input_buffer()
            crc = self.crc16(data)
            frame = data + bytes([crc & 0xFF, (crc >> 8) & 0xFF])
            self.ser.write(frame)
            header = self.ser.read(3)
            if len(header) < 3:
                raise TimeoutError("无响应或响应头不足")
            slave, func, third = header[0], header[1], header[2]
            if slave != self.slave_id:
                raise ValueError(f"从站ID不匹配: {slave}")
            if func == 0x03:
                rest_len = third + 2
            elif func == 0x06:
                rest_len = 5
            elif func in (0x83, 0x86):
                rest_len = 2
            else:
                raise ValueError(f"未知功能码响应: {func}")
            rest = self.ser.read(rest_len)
            if len(rest) < rest_len:
                raise TimeoutError("响应数据不完整")
            full = header + rest
            recv_crc = full[-2] | (full[-1] << 8)
            calc_crc = self.crc16(full[:-2])
            if recv_crc != calc_crc:
                raise ValueError("CRC校验失败")
            return full[:-2]

    def read_holding_registers(self, addr, count):
        if count < 1:
            return []
        req = bytes([
            self.slave_id, 0x03,
            (addr >> 8) & 0xFF, addr & 0xFF,
            (count >> 8) & 0xFF, count & 0xFF
        ])
        try:
            resp = self._send_raw(req)
            if len(resp) < 3 + 2*count:
                return None
            if resp[0] != self.slave_id or resp[1] != 0x03:
                return None
            byte_count = resp[2]
            if byte_count != 2 * count:
                return None
            values = []
            for i in range(count):
                high = resp[3 + 2*i]
                low  = resp[3 + 2*i + 1]
                values.append((high << 8) | low)
            return values
        except Exception:
            return None

    def write_register(self, addr, value):
        req = bytes([
            self.slave_id, 0x06,
            (addr >> 8) & 0xFF, addr & 0xFF,
            (value >> 8) & 0xFF, value & 0xFF
        ])
        try:
            resp = self._send_raw(req)
            if len(resp) >= 6 and resp[:6] == req[:6]:
                return True
            else:
                return False
        except Exception:
            return False


# ─────────────────────────────────────────────
# GripperController
# ─────────────────────────────────────────────
class GripperController:
    REG_INIT         = 0x0100
    REG_FORCE        = 0x0101
    REG_POSITION     = 0x0103
    REG_SPEED        = 0x0104
    REG_INIT_STATUS  = 0x0200
    REG_GRIP_STATUS  = 0x0201
    REG_POS_FEEDBACK = 0x0202

    INIT_STATUS_MSG = {0: "未初始化", 1: "初始化成功", 2: "初始化中"}
    GRIP_STATUS_MSG = {0: "运动中", 1: "到达位置", 2: "夹住物体", 3: "物体掉落"}

    def __init__(self, port='/dev/ttysWK3', baudrate=115200, slave_id=4, timeout=0.05):
        self.port = port
        self.baudrate = baudrate
        self.slave_id = slave_id
        self.timeout = timeout
        self.mb = ModbusRTU(port, baudrate, slave_id, timeout)
        self.connected = False

    def connect(self):
        if self.mb.connect():
            self.connected = True
            print(" 夹爪连接成功")
            return True
        return False

    def disconnect(self):
        self.mb.disconnect()
        self.connected = False
        print("夹爪已断开")

    def _read_register(self, reg_addr):
        vals = self.mb.read_holding_registers(reg_addr, 1)
        if vals is not None and len(vals) == 1:
            return vals[0]
        return None

    def _write_register(self, reg_addr, value):
        return self.mb.write_register(reg_addr, value)

    def home(self):
        success = self._write_register(self.REG_INIT, 1)
        if success:
            print("回零命令已发送 (写1)")
        else:
            print("回零命令发送失败")
        return success

    def recalibrate(self):
        success = self._write_register(self.REG_INIT, 0xA5)
        if success:
            print("重新标定命令已发送 (写0xA5)")
        else:
            print("重新标定命令发送失败")
        return success

    def set_force(self, percent):
        if not 20 <= percent <= 100:
            print(f"力值 {percent} 超出范围 20-100")
            return False
        success = self._write_register(self.REG_FORCE, percent)
        if success:
            print(f"设定力值: 写入 {percent}% 成功")
        else:
            print(f"设定力值: 写入 {percent}% 失败")
        return success

    def set_position(self, permille):
        if not 0 <= permille <= 1000:
            print(f"位置 {permille} 超出范围 0-1000")
            return False
        success = self._write_register(self.REG_POSITION, permille)
        if success:
            print(f"设定位置: 写入 {permille}‰ 成功")
        else:
            print(f"设定位置: 写入 {permille}‰ 失败")
        return success

    def set_speed(self, percent):
        if not 1 <= percent <= 100:
            print(f"速度 {percent} 超出范围 1-100")
            return False
        success = self._write_register(self.REG_SPEED, percent)
        if success:
            print(f"设定速度: 写入 {percent}% 成功")
        else:
            print(f"设定速度: 写入 {percent}% 失败")
        return success

    def get_initialization_status(self):
        return self._read_register(self.REG_INIT_STATUS)

    def get_grip_status(self):
        return self._read_register(self.REG_GRIP_STATUS)

    def get_current_position(self):
        return self._read_register(self.REG_POS_FEEDBACK)

    def get_set_force(self):
        return self._read_register(self.REG_FORCE)

    def get_set_position(self):
        return self._read_register(self.REG_POSITION)

    def get_set_speed(self):
        return self._read_register(self.REG_SPEED)

    def get_initialization_status_str(self):
        s = self.get_initialization_status()
        return self.INIT_STATUS_MSG.get(s, f"未知({s})") if s is not None else "读取失败"

    def get_grip_status_str(self):
        s = self.get_grip_status()
        return self.GRIP_STATUS_MSG.get(s, f"未知({s})") if s is not None else "读取失败"

    def print_all_status(self):
        print("\n========== 夹爪状态 ==========")
        print(f"初始化状态: {self.get_initialization_status()} - {self.get_initialization_status_str()}")
        print(f"夹持状态:   {self.get_grip_status()} - {self.get_grip_status_str()}")
        pos = self.get_current_position()
        print(f"实时位置:   {pos}‰" if pos is not None else "实时位置: 读取失败")
        print(f"设定力值:   {self.get_set_force()}%")
        print(f"设定位置:   {self.get_set_position()}‰")
        print(f"设定速度:   {self.get_set_speed()}%")
        print("===============================\n")

    def open(self, speed: int = 20, force: int = 50) -> bool:
        self.set_speed(speed)
        self.set_force(force)
        return self.set_position(0)

    def open_cover(self, speed: int = 20, force: int = 50) -> bool:
        self.set_speed(speed)
        self.set_force(force)
        return self.set_position(25)

    def close_cover(self, speed: int = 20, force: int = 20) -> bool:
        self.set_speed(speed)
        self.set_force(force)
        return self.set_position(45)

    def close(self, speed: int = 20, force: int = 100) -> bool:
        self.set_speed(speed)
        self.set_force(force)
        return self.set_position(1000)


# ─────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["home", "open", "open_cover", "close", "status", "calib", "close_cover"],
                        help="要执行的操作")
    argcomplete.autocomplete(parser)
    args = parser.parse_args()

    gripper = GripperController(port='/dev/ttysWK3', baudrate=115200, slave_id=4)
    if gripper.connect():
        if args.command == "home":
            gripper.home()
        elif args.command == "open":
            gripper.open()
        elif args.command == "open_cover":
            gripper.open_cover()
        elif args.command == "close":
            gripper.close()
        elif args.command == "close_cover":
            gripper.close_cover()
        elif args.command == "status":
            gripper.print_all_status()
        elif args.command == "calib":
            gripper.recalibrate()
    gripper.disconnect()