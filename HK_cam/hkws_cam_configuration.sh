sudo ifconfig eth0 up
sudo ip addr flush dev eth4
sudo ip addr flush dev eth3
sudo ip addr add 192.168.1.100/24 dev eth0 
ping -c 3 192.168.1.10
sudo ip route replace 192.168.1.106/32 dev wlan0
