#!/usr/bin/env python3
"""
夹爪 Modbus RTU 寄存器采集脚本（纯 serial，无外部依赖）
用法: python3 sniff_gripper.py [采集次数] [csv文件]
      python3 sniff_gripper.py                 # 默认50ms周期, 无限循环, 自动生成csv
      python3 sniff_gripper.py 200             # 50ms周期, 采集200轮后退出
      python3 sniff_gripper.py 200 data.csv    # 50ms周期, 采集200轮并写入data.csv
"""

import argparse
import csv
import os
import struct
import sys
import time
import serial
from datetime import datetime, timedelta, timezone
from threading import Lock

BEIJING_TZ = timezone(timedelta(hours=8))

# ── Modbus RTU 纯实现 ──
class ModbusRTU:
    def __init__(self, port, baudrate=115200, slave_id=4, timeout=0.2):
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
            if func == 0x03:          # 正常读响应
                byte_count = third
                rest_len = byte_count + 2
            elif func == 0x06:        # 正常写响应，固定6字节，但已读1字节地址高，剩余5字节
                rest_len = 5
            elif func == 0x83 or func == 0x86:  # 异常响应
                rest_len = 2
            else:
                raise ValueError(f"未知功能码响应: {func}")
            rest = self.ser.read(rest_len)
            if len(rest) < rest_len:
                raise TimeoutError("响应数据不完整")
            full = header + rest
            # 验证CRC
            recv_crc = full[-2] | (full[-1] << 8)
            calc_crc = self.crc16(full[:-2])
            if recv_crc != calc_crc:
                raise ValueError("CRC校验失败")
            return full[:-2]  # 返回不含CRC

    def read_holding_registers(self, addr, count):
        """读取 count 个保持寄存器，返回 list[int] 或 None"""
        if count < 1:
            return []
        req = bytes([
            self.slave_id,
            0x03,
            (addr >> 8) & 0xFF, addr & 0xFF,
            (count >> 8) & 0xFF, count & 0xFF
        ])
        try:
            resp = self._send_raw(req)
            # 解析响应
            if len(resp) < 3 + 2*count:
                print("响应长度不足")
                return None
            if resp[0] != self.slave_id or resp[1] != 0x03:
                print("响应功能码或从站ID不匹配")
                return None
            byte_count = resp[2]
            if byte_count != 2 * count:
                print(f"字节数不匹配: 期望 {2*count}, 实际 {byte_count}")
                return None
            values = []
            for i in range(count):
                high = resp[3 + 2*i]
                low  = resp[3 + 2*i + 1]
                values.append((high << 8) | low)
            return values
        except Exception as e:
            print(f"读取寄存器失败: {e}")
            return None

    def write_register(self, addr, value):
        """写单个寄存器，返回 bool"""
        req = bytes([
            self.slave_id,
            0x06,
            (addr >> 8) & 0xFF, addr & 0xFF,
            (value >> 8) & 0xFF, value & 0xFF
        ])
        try:
            resp = self._send_raw(req)
            if len(resp) >= 6 and resp[:6] == req[:6]:
                return True
            else:
                print("写响应异常")
                return False
        except Exception as e:
            print(f"写寄存器异常: {e}")
            return False

# ── 寄存器定义与辅助函数 ──
REGISTER_DEFS = [
    {"addr": 0x0202, "key": "0x0202", "name": "位置反馈", "width": 16, "signed": False, "unit": ""},
    {"addr": 0x0203, "key": "0x0203", "name": "速度反馈", "width": 16, "signed": False, "unit": ""},
    {"addr": 0x0204, "key": "0x0204", "name": "电流反馈", "width": 16, "signed": False, "unit": ""},
    {"addr": 0x0600, "key": "0x0600", "name": "母线电压", "width": 16, "signed": False, "unit": ""},
    {"addr": 0x1300, "key": "0x1300", "name": "控制器1当前电流", "width": 16, "signed": False, "unit": ""},
    {"addr": 0x1302, "key": "0x1302_0x1303", "name": "控制器1当前位置", "width": 32, "signed": True, "unit": ""},
    {"addr": 0x1308, "key": "0x1308", "name": "夹爪编码器读数", "width": 16, "signed": False, "unit": ""},
]

def ts():
    return datetime.now().strftime('%H:%M:%S.%f')[:-3]

def beijing_time():
    return datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

def parse_int_auto_base(text):
    return int(str(text), 0)

def default_prefix():
    return f"gripper_registers_{datetime.now(BEIJING_TZ).strftime('%Y%m%d_%H%M%S')}"

def col_prefix(reg):
    return f"{reg['key']}_{reg['name']}"

def combine_32bit(regs, byteorder='big', wordorder='little'):
    if wordorder == 'little':
        combined = (regs[1] << 16) | regs[0]
    else:
        combined = (regs[0] << 16) | regs[1]
    if byteorder == 'big':
        packed = struct.pack('>I', combined)
        return struct.unpack('>i', packed)[0]
    else:
        packed = struct.pack('<I', combined)
        return struct.unpack('<i', packed)[0]

def parse_registers(registers_text):
    if not registers_text:
        return REGISTER_DEFS
    defs = []
    names = {reg["addr"]: reg for reg in REGISTER_DEFS if reg.get("width") == 16}
    for item in registers_text.split(','):
        addr = parse_int_auto_base(item.strip())
        if addr in names:
            defs.append(dict(names[addr]))
        else:
            defs.append({
                "addr": addr,
                "key": f"0x{addr:04X}",
                "name": f"寄存器0x{addr:04X}",
                "width": 16,
                "signed": False,
                "unit": "",
            })
    return defs

def build_read_groups(registers, max_gap=0):
    spans = []
    for reg in registers:
        addr = reg["addr"]
        n = reg.get("width", 16) // 16
        spans.append((addr, addr + n - 1, reg))
    spans.sort(key=lambda s: s[0])
    groups = []
    for start, end, reg in spans:
        if groups and start <= groups[-1]["end"] + 1 + max_gap:
            groups[-1]["end"] = max(groups[-1]["end"], end)
            groups[-1]["regs"].append(reg)
        else:
            groups.append({"start": start, "end": end, "regs": [reg]})
    return groups

def extract_group_values(group, regs_arr):
    result = {}
    start = group["start"]
    for reg in group["regs"]:
        offset = reg["addr"] - start
        width = reg.get("width", 16)
        scale = reg.get("scale", 1)
        off = reg.get("offset", 0)
        if width == 32:
            if offset + 1 >= len(regs_arr):
                result[reg["key"]] = (None, None)
                continue
            sub = [regs_arr[offset], regs_arr[offset+1]]
            combined = combine_32bit(sub, reg.get("byteorder","big"), reg.get("wordorder","little"))
            result[reg["key"]] = (f"{sub[0]},{sub[1]}", combined * scale + off)
        else:
            if offset >= len(regs_arr):
                result[reg["key"]] = (None, None)
                continue
            val = regs_arr[offset]
            if reg.get("signed") and val > 0x7FFF:
                val = val - 0x10000
            result[reg["key"]] = (val, val * scale + off)
    return result

def fmt_val(addr, val):
    if val is None:
        return "读取失败"
    return f"{val}"

def probe_registers(mb, groups):
    plan = []
    skipped = []
    print("=== 寄存器探测 ===")
    for group in groups:
        count = group["end"] - group["start"] + 1
        values = mb.read_holding_registers(group["start"], count)
        if values is not None:
            plan.append(("group", group))
            members = ", ".join(reg["key"] for reg in group["regs"])
            print(f"  [批量] 0x{group['start']:04X}-0x{group['end']:04X} (count={count}) OK  -> {members}")
            continue
        print(f"  [批量] 0x{group['start']:04X}-0x{group['end']:04X} 失败，改为逐个探测:")
        for reg in group["regs"]:
            vals = mb.read_holding_registers(reg["addr"], reg.get("width",16)//16)
            if vals is not None:
                plan.append(("single", reg))
                print(f"    [单独] {reg['key']} {reg['name']} OK")
            else:
                skipped.append(reg)
                print(f"    [跳过] {reg['key']} {reg['name']} 无响应")
    print(f"=== 探测完成: 可用读取项 {len(plan)} 项, 跳过 {len(skipped)} 项 ===\n")
    return plan, skipped

def read_round(mb, plan, row):
    t0 = time.monotonic()
    for kind, item in plan:
        if kind == "group":
            count = item["end"] - item["start"] + 1
            regs_arr = mb.read_holding_registers(item["start"], count)
            if regs_arr is None:
                vals = {reg["key"]: (None, None) for reg in item["regs"]}
            else:
                vals = extract_group_values(item, regs_arr)
            for reg in item["regs"]:
                raw, value = vals.get(reg["key"], (None, None))
                prefix = col_prefix(reg)
                row[f"{prefix}_raw"] = "" if raw is None else raw
                row[f"{prefix}_value"] = "" if value is None else value
                print(f"{ts()}  {reg['key']:<11} {reg['name']:<18} = {fmt_val(reg['addr'], value)}")
        else:
            reg = item
            count = reg.get("width",16)//16
            vals = mb.read_holding_registers(reg["addr"], count)
            if vals is None:
                raw = None
                value = None
                raw_str = ""
            else:
                if count == 2:
                    combined = combine_32bit(vals, reg.get("byteorder","big"), reg.get("wordorder","little"))
                    raw = combined
                    raw_str = f"{vals[0]},{vals[1]}"
                else:
                    raw = vals[0]
                    raw_str = str(raw)
                    if reg.get("signed") and raw > 0x7FFF:
                        raw = raw - 0x10000
                value = raw * reg.get("scale", 1) + reg.get("offset", 0)
            prefix = col_prefix(reg)
            row[f"{prefix}_raw"] = "" if raw is None else raw_str
            row[f"{prefix}_value"] = "" if value is None else value
            print(f"{ts()}  {reg['key']:<11} {reg['name']:<18} = {fmt_val(reg['addr'], value)}")
    return (time.monotonic() - t0) * 1000.0

def build_fieldnames(registers):
    fieldnames = ["round", "北京时间", "timestamp_iso", "elapsed_ms"]
    for reg in registers:
        prefix = col_prefix(reg)
        fieldnames.append(f"{prefix}_raw")
        fieldnames.append(f"{prefix}_value")
    return fieldnames

def write_control(mb, args):
    if args.position is not None:
        success = mb.write_register(args.position_register, args.position)
        print(f"{ts()}  写位置控制 0x{args.position_register:04X} = {args.position} {'成功' if success else '失败'}")
    if args.force is not None:
        success = mb.write_register(args.force_register, args.force)
        print(f"{ts()}  写力控制   0x{args.force_register:04X} = {args.force} {'成功' if success else '失败'}")

def parse_args():
    prefix = default_prefix()
    parser = argparse.ArgumentParser(description="夹爪寄存器50ms采集、控制写入，输出CSV（纯serial实现）")
    parser.add_argument("legacy_samples", nargs="?", type=int, help="兼容旧用法：采集次数，0表示无限")
    parser.add_argument("legacy_csv", nargs="?", help="兼容旧用法：CSV文件")
    parser.add_argument("--samples", type=int, default=None, help="采集次数，0表示无限")
    parser.add_argument("--interval-ms", type=int, default=50, help="采集周期ms，默认50")
    parser.add_argument("--csv", default=None, help="CSV输出路径")
    parser.add_argument("--fsync", action="store_true", help="每轮CSV写入后执行fsync")
    parser.add_argument("--port", default="/dev/ttysWK3", help="串口设备")
    parser.add_argument("--baudrate", type=int, default=115200, help="波特率")
    parser.add_argument("--slave-id", type=int, default=4, help="Modbus从站ID")
    parser.add_argument("--timeout", type=float, default=0.2, help="串口读写超时(秒)，默认0.2")
    parser.add_argument("--max-gap", type=int, default=0, help="合并连续寄存器时允许的空缺地址数")
    parser.add_argument("--no-probe", action="store_true", help="禁用启动探测，每轮读取全部寄存器")
    parser.add_argument("--registers", help="覆盖默认采集寄存器，逗号分隔，如 0x0202,0x0203")
    parser.add_argument("--position", type=int, help="位置控制目标值")
    parser.add_argument("--position-register", type=parse_int_auto_base, default=0x1003, help="位置控制寄存器，默认0x1003")
    parser.add_argument("--force", type=int, help="力控制目标值")
    parser.add_argument("--force-register", type=parse_int_auto_base, default=0x1001, help="力控制寄存器，默认0x1001")
    parser.add_argument("--write-timing", choices=("before", "each", "none"), default="before", help="控制写入时机")
    args = parser.parse_args()
    if args.samples is None:
        args.samples = args.legacy_samples if args.legacy_samples is not None else 0
    if args.csv is None:
        args.csv = args.legacy_csv if args.legacy_csv else f"{prefix}.csv"
    if args.position is not None and not 0 <= args.position <= 1000:
        parser.error("--position 范围应为 0-1000")
    if args.force is not None and not 0 <= args.force <= 1000:
        parser.error("--force 范围应为 0-1000")
    if args.interval_ms <= 0:
        parser.error("--interval-ms 必须大于0")
    return args

def main():
    args = parse_args()
    registers = parse_registers(args.registers)
    interval_s = args.interval_ms / 1000.0

    print(f"=== 夹爪寄存器采集 周期={args.interval_ms}ms 次数={'无限' if args.samples==0 else args.samples} "
          f"串口={args.port} 从站ID={args.slave_id} 超时={args.timeout}s csv={args.csv} ===")
    print("采集寄存器: " + ", ".join(f"{reg['key']}({reg['name']})" for reg in registers))

    mb = ModbusRTU(port=args.port, baudrate=args.baudrate, slave_id=args.slave_id, timeout=args.timeout)
    if not mb.connect():
        print("连接串口失败")
        return

    fieldnames = build_fieldnames(registers)
    round_num = 0
    start_time = time.monotonic()

    try:
        if args.write_timing == "before":
            write_control(mb, args)

        if args.no_probe:
            plan = [("single", reg) for reg in registers]
        else:
            groups = build_read_groups(registers, max_gap=args.max_gap)
            plan, _ = probe_registers(mb, groups)

        with open(args.csv, "w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            while args.samples == 0 or round_num < args.samples:
                loop_start = time.monotonic()
                round_num += 1

                if args.write_timing == "each":
                    write_control(mb, args)

                row = {
                    "round": round_num,
                    "北京时间": beijing_time(),
                    "timestamp_iso": datetime.now(BEIJING_TZ).isoformat(timespec="milliseconds"),
                    "elapsed_ms": f"{(loop_start - start_time) * 1000:.3f}",
                }
                read_ms = read_round(mb, plan, row)

                writer.writerow(row)
                csv_file.flush()
                if args.fsync:
                    os.fsync(csv_file.fileno())

                print(f"--- round {round_num} end  读取耗时={read_ms:.1f}ms ---")
                if args.samples == 0 or round_num < args.samples:
                    sleep_s = interval_s - (time.monotonic() - loop_start)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    else:
                        print(f"警告: 本轮采集耗时超过{args.interval_ms}ms ({(time.monotonic() - loop_start) * 1000:.1f}ms)")

    except KeyboardInterrupt:
        print(f"\n中断，共 {round_num} 轮")
    finally:
        mb.disconnect()
        print(f"csv文件: {args.csv}")

if __name__ == "__main__":
    main()