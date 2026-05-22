# crp-robot

CrobotpOS 机械臂 SDK 的 Python 封装（成都柔博机器人）。

通过一个轻量 C 桥接层（`robot_bridge.so`），将 C++ 虚接口 SDK 封装为简洁的 Python API。

---

## 架构

```
libRobotService.so   （CrobotpOS SDK，由厂商提供）
        ↓
robot_bridge.so      （C 桥接层，编译一次即可）
        ↓
crp_robot/           （Python 包，基于 ctypes）
        ↓
你的 Python 代码
```

---

## 环境要求

### 硬件
- CrobotpOS 机器人控制器，通过**有线网线（RJ45）**连接上位机
- 上位机（PC / NVIDIA Jetson）与控制器在同一局域网网段

### 软件
- Linux（已在 Ubuntu 20.04 aarch64 / Jetson 上测试）
- Python 3.8+（CPython 或 PyPy）
- 支持 C++17 的 g++ 编译器
- CrobotpOS SDK（`libRobotService.so` + 头文件）— 需从厂商获取

---

## 安装步骤

### 第一步：获取 SDK

从厂商（成都柔博）获取 `CrobotpOSSDK`，按如下目录结构放置：

```
your_project/
├── CrobotpOSSDK/
│   ├── bin/
│   │   └── libRobotService.so
│   └── cpp/
│       └── include/
│           ├── IRobotService.h
│           ├── IIOService.h
│           ├── IMotionService.h
│           ├── IModelService.h
│           ├── IFileService.h
│           ├── CSDKLoader.h
│           └── RobotTypes.h
└── crp_robot/          ← 本仓库
```

### 第二步：编译 C 桥接层

```bash
make -C crp_robot
```

生成 `crp_robot/robot_bridge.so`。

### 第三步：安装 Python 包（可选）

```bash
pip install -e .
```

或者直接将项目根目录添加到 `PYTHONPATH`。

---

## 快速开始

```python
from crp_robot import Robot

# SDK .so 路径
# 如果你使用当前仓库里的 third_party/crp_robot_sdk 布局，
# 直接指向同目录下的 libRobotService.so。
SO_PATH = "libRobotService.so"

with Robot(SO_PATH) as robot:
    robot.connect("192.168.1.10")   # 控制器 IP 地址
    robot.servo_on()

    pos    = robot.get_position()   # → RobotPosition(x, y, z, Rx, Ry, Rz)
    joints = robot.get_joint()      # → JointPosition(body, ext, cfg)
    print(pos)
    print(joints)

    robot.servo_off()
```

---

## API 总览

### Robot（主类）

```python
robot = Robot(so_path, bridge_path=None)

# 连接
robot.connect(ip, disable_hardware=True)
robot.disconnect()
robot.is_connected()

# 伺服上下电
robot.servo_on()
robot.servo_off()
robot.is_servo_on()

# 位置读取
robot.get_position(coord=CoordSystem.Base)  # → RobotPosition
robot.get_joint()                           # → JointPosition

# 手动运动（仅手动模式）
robot.jog_joint(joint_index, offset_deg)    # 关节点动
robot.jog_linear(axis_index, offset_mm)     # 直线点动
robot.move_j(joint_target)
robot.move_l(cart_target)
robot.stop_move()

# 程序控制
robot.start_program("prog.pro", line=0)
robot.stop_program()
robot.get_program_status()                  # → ProgramStatus

# 报警与急停
robot.has_error()
robot.clear_error()
robot.get_errors()                          # → [(error_id, message), ...]
robot.emergency_stop(True)

# 全局变量
robot.get_gi(index)    # 整型
robot.get_gr(index)    # 浮点型
robot.set_gi(index, value)
robot.set_gr(index, value)

# 位置变量
robot.get_gp(index)    # → RobotPosition
robot.get_gj(index)    # → JointPosition
robot.set_gp(index, pos)
robot.set_gj(index, jp)
```

### 本次新增：共享底层上下文导出接口

为支持 `third_party/force_control_crp` 复用同一套 CRP 会话，这次在 bridge 路线里补了两类接口：

```python
robot.raw_ctx
robot.get_service_ptrs()
```

其中：

- `raw_ctx`：bridge 内部维护的原生上下文指针
- `get_service_ptrs()`：返回当前上下文中的底层 service 指针

返回内容形如：

```python
{
    "robot":  <IRobotService*>,
    "motion": <IMotionService*>,
    "file":   <IFileService*>,
}
```

这几个指针不是给业务层直接操作的，而是给像 `force_control_crp` 这样的 native 模块做 attach 使用。

---

## 本次改动说明

这次对 `crp_robot_sdk` 的修改，目标不是扩展更多机器人功能，而是为 `v4.3` 力控改造提供“共享 CRP 底层上下文”的能力。

### 改了哪些地方

1. 修改了 `crp_robot/robot_bridge.cpp`
   新增导出函数：
   - `crp_get_robot_service_ptr`
   - `crp_get_motion_service_ptr`
   - `crp_get_file_service_ptr`

2. 修改了 `crp_robot/_lib.py`
   为以上导出函数补充了 `ctypes` 签名。

3. 修改了 `crp_robot/robot.py`
   新增：
   - `raw_ctx` 属性
   - `get_service_ptrs()` 方法

4. 修改了 `crp_robot/Makefile`
   将 SDK 路径改成可配置的 `SDK_ROOT`，默认指向：
   - `/home/nvidia/CrobotpOSSDK-1.3.4-Linux-armv8-ubuntu20`

### 为什么要这样改

原来这套 bridge 只负责把 CRP SDK 封装成 Python API，但没有提供“把当前会话借给另一个 native 模块”的能力。

而 `force_control_crp` 需要的不是再新建一套连接，而是：

- 复用主流程已经建立好的 CRP 会话
- 直接使用同一个 `IRobotService / IMotionService / IFileService`

所以这里新增的导出接口，本质上就是把 bridge 内部已经创建好的 service 指针安全地暴露出来，供 force-control 模块 attach。

### 这部分改动和 `force_control_crp` 的关系

可以把职责分成两层理解：

- `crp_robot_sdk` 负责“创建并持有唯一的 CRP bridge 上下文”
- `force_control_crp` 负责“把这份上下文接进 native 力控代码”

也就是说，这边新增的接口是“提供共享句柄”，另一边的改动是“消费共享句柄”。

两者配合之后，`v4.3` 才能做到：

- 普通运动使用 bridge 会话
- 力控运动也使用同一份 bridge 会话
- 不再出现普通运动一套、力控一套的双会话问题

### 子服务（懒加载属性）

```python
# IO 服务
robot.io.get_x(index)               # 数字输入
robot.io.set_y(index, True/False)   # 数字输出
robot.io.get_ain(index)             # 模拟输入（浮点）
robot.io.set_aot(index, value)      # 模拟输出
robot.io.get_gin(index)             # 组输入（uint32）
robot.io.set_got(index, value)      # 组输出

# 引导运动服务（路径引导 / 指令引导）
robot.motion.is_available()
robot.motion.move_abs_j(index, joint, param)    # 关节运动
robot.motion.move_j(index, target, param)       # 关节插补到笛卡尔点
robot.motion.move_l(index, target, param)       # 直线运动
robot.motion.move_c(index, p2, p3, param)       # 圆弧运动
robot.motion.move_jump(index, target, param)    # 门型运动
robot.motion.send_path_joint(joints_list)       # 发送关节位置流
robot.motion.send_path_pos(positions_list)      # 发送笛卡尔位置流
robot.motion.move_path(ratio)
robot.motion.finalize(MotionType.Instruction)

# 运动学服务
robot.model.fkine(dh, joints)                   # 正解（离线）
robot.model.ikine(dh, target)                   # 反解（离线）
robot.model.joint2pos(joints, tool, user, coord) # 关节→笛卡尔（在线）
robot.model.pos2joint(pos, tool, user, coord)    # 笛卡尔→关节（在线）
robot.model.convert_coord(pos, ...)             # 坐标系转换

# 文件服务
robot.file.upload(local_path, remote_path)
robot.file.download(remote_path, local_path)
robot.file.exists(path)
robot.file.mkdir(path, recursive=True)
robot.file.remove(path)
```

---

## 数据类型

```python
from crp_robot import RobotPosition, JointPosition, MotionParam, DHParam

# 笛卡尔位置（单位：mm / 度）
pos = RobotPosition(x=482, y=34, z=298, Rx=-177, Ry=0, Rz=0)

# 关节位置（单位：度）
jp = JointPosition(body=[0, -30, 90, 0, 90, 0])

# 运动参数
param = MotionParam(speed=50, pl=0, smooth=0, acc=1, dec=1)

# DH 参数（从示教器菜单 → 参数设置 → 机构参数 查看）
dh = DHParam(a=[...], d=[...])
```

## 枚举类型

```python
from crp_robot import (
    RobotMode,       # Manual（手动）, Playing（自动）, Remote（远程）
    CoordSystem,     # Joint（关节）, World（世界）, Base（基坐标）, User（用户）, Tool（工具）
    ProgramStatus,   # Stop, Running, Pause
    MotionType,      # Path（路径引导）, Instruction（指令引导）
    MoveStrategy,    # TimeFirst, DistanceFirst, PoseFirst
    DryRunMode,      # Single（单行）, Continuous（连续）, Empty（空运行）
    AutoRunMode,     # SingleLine, SingleLoop, ContinuousLoop
)
```

---

## 网络连接

控制器通过标准 **RJ45 网线**连接上位机。上位机可同时使用 WiFi 上网，互不干扰。

```
上位机（Jetson）
├── eth0  192.168.1.100  ──网线──► 控制器  192.168.1.10
└── wlan0 192.168.0.xxx  ──WiFi──► 路由器 ──► 互联网
```

配置有线静态 IP（不设默认网关，保留 WiFi 上网）：

```bash
sudo nmcli connection add \
  type ethernet ifname eth0 con-name robot-arm \
  ip4 192.168.1.100/24
  # 不填 gw4，网络流量继续走 WiFi

sudo nmcli connection up robot-arm
ping 192.168.1.10   # 验证控制器可达
```

---

## 注意事项

- SDK 启动时会打印 `[warning] unlicensed`，这是 SDK 内部的硬件 License 检查，**不影响功能使用**。
- `robot_bridge.so` 内置了 `__libc_single_threaded` 弱符号，解决 glibc 2.31（Ubuntu 20.04）与 SDK 的兼容性问题，`_lib.py` 会自动以 `RTLD_GLOBAL` 方式加载桥接库。
- `disableHardware=True`（默认）会屏蔽示教器安全开关，SDK 控制时需要此选项才能正常上使能。

---

## License

本仓库（`crp_robot/`）代码可自由用于研究和自动化开发。

底层 **CrobotpOS SDK**（`libRobotService.so`）为成都柔博机器人科技有限公司的专有软件。

在上游 `crp-robot` 仓库中，它通常不随源码分发，需要单独向厂商获取。
在当前项目的 `third_party/crp_robot_sdk/` 中，如果已经存在 `libRobotService.so`，则可直接使用该本地副本。
