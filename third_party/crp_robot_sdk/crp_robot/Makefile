SDK_ROOT ?= /home/nvidia/CrobotpOSSDK-1.3.4-Linux-armv8-ubuntu20
SDK_INC = $(SDK_ROOT)/cpp/include
SDK_LIB = $(SDK_ROOT)/bin

.PHONY: all clean

all: robot_bridge.so

robot_bridge.so: robot_bridge.cpp
	g++ -std=c++17 -shared -fPIC -o $@ $< \
		-I$(SDK_INC) \
		-L$(SDK_LIB) -lRobotService \
		-Wl,-rpath,$(abspath $(SDK_LIB))

clean:
	rm -f robot_bridge.so
