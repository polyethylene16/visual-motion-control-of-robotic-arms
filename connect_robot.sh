#!/bin/bash
# 机械臂连接脚本 - 配置 eth1 并验证与 JAKA 机械臂的连接
# 机械臂 IP: 192.168.1.106  本机 eth1 IP: 192.168.1.105

ROBOT_IP="192.168.1.106"
ETH_IFACE="eth0"
LOCAL_IP="192.168.1.105/24"

sudo ip link set "$ETH_IFACE" up
ip addr show "$ETH_IFACE" | grep -q "192.168.1." || sudo ip addr add "$LOCAL_IP" dev "$ETH_IFACE"
sudo ip route replace "$ROBOT_IP/32" dev "$ETH_IFACE"
# 删除 eth1 的 DHCP 默认路由，防止其 metric 比 wlan0 低而抢占默认网关，导致 VPN 断连
sudo ip route del default dev "$ETH_IFACE" 2>/dev/null && echo "已删除 eth1 默认路由（保护VPN）" || true

ping -c 3 -W 2 -I "$ETH_IFACE" "$ROBOT_IP" && echo "✓ 机械臂可达" || echo "✗ ping 失败，检查网线"
