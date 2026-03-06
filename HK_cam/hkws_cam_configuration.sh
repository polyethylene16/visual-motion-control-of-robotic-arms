sudo ip link set eth0 up
# 只有地址不存在时才添加，避免 flush 破坏默认路由
ip addr show eth0 | grep -q "192.168.1.100" || sudo ip addr add 192.168.1.100/24 dev eth0
ping -c 3 192.168.1.64
# 机械臂路由由 connect_robot.sh 负责，此处不添加
