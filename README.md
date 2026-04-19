# robovision

机器人手眼标定与视觉位姿估计系统 | Robot Hand-Eye Calibration & Vision Pose Estimation

## 功能概述

- **内参标定**：基于棋盘格的相机内参标定与验证
- **手眼标定**：支持 Eye-in-Hand / Eye-to-Hand，多方法自动对比（TSAI/PARK/HORAUD/ANDREFF/DANIILIDIS）、异常点剔除、非线性优化、留一法分析
- **位姿估计**：ArUco 多标记检测，卡尔曼滤波平滑，多方法 PnP 最优选择
- **视觉伺服**：PBVS 手动步进 + 自动收敛，自适应 gain，安全检查
- **精度验证**：坐标链一致性检验，平移/旋转分量独立验证

## 支持相机

| 相机 | 类型 | 接口 |
|------|------|------|
| 海康威视工业相机 | GigE / MVS SDK | `robovision.cameras.hikvision` |
| 4K USB 相机 | V4L2 | `robovision.cameras.usb` |
| IP 网络相机 | RTSP | `robovision.cameras.rtsp` |
| Mech-Eye 3D 相机 | mecheye SDK | `robovision.cameras.mecheye` |
| Orbbec 双目/RGBD 相机 | pyorbbecsdk | `robovision.cameras.orbbec` |

## 硬件环境

- 平台：NVIDIA Jetson (ARM64 / Tegra)
- 机械臂：JAKA 协作机器人 / Modbus TCP 机械臂
- 操作系统：Linux (Ubuntu)

## 网络拓扑与自动配置

系统运行需要两个以太网接口分别连接相机和机械臂。网络配置**已集成到代码中**，运行脚本时自动完成，无需手动执行 shell 脚本。

| 接口 | 本机 IP | 目标设备 | 目标 IP | 配置来源 |
|------|---------|----------|---------|----------|
| eth0 | 192.168.1.132/24 | Modbus 机械臂 | 192.168.1.133 | `config/robot.yaml` |
| eth1 | 192.168.1.100/24 | 海康威视相机 | 192.168.1.64 | `config/cameras.yaml` |

两个接口处于同一子网 `192.168.1.x`，通过 host route (`/32`) 区分流量走向。

自动配网流程（`robovision/network.py` → `ensure_interface()`）：
1. `ip link set <iface> up` — 启用接口
2. `ip addr add` — 分配本机 IP（已存在则跳过）
3. `ip route replace <target>/32 dev <iface>` — 添加 host route
4. 可选：删除默认路由（防止 VPN 冲突）
5. `ping -c 1` — 验证可达性

> **注意**：需要 `sudo` 权限执行网络配置命令。

### 验证网络连通性

```bash
# 检查接口 IP 分配
ip addr show eth0 | grep inet
ip addr show eth1 | grep inet

# 检查 host route
ip route | grep 192.168.1

# 手动测试可达性
ping -c 1 -I eth0 192.168.1.133   # 机械臂
ping -c 1 -I eth1 192.168.1.64    # 相机
```

## 机械臂驱动选择

支持两种机械臂驱动，在 `config/robot.yaml` 中同时配置，运行时按名选择：

| 驱动 | IP | 说明 | 依赖 |
|------|-----|------|------|
| `modbus` | 192.168.1.133 | Modbus TCP 通用机械臂 | pymodbus |
| `jaka` | 192.168.1.106 | JAKA 协作机器人 | jkrc SDK |

`robot.yaml` 中通过 `default_driver` 设置默认驱动（当前为 `modbus`），每个驱动有独立的 IP、端口、SDK 路径和网络配置。运行时可通过命令行 `--robot-driver` 覆盖：

```bash
# 使用配置文件默认驱动（当前为 modbus）
python scripts/collect_aruco_poses.py --camera hikvision_normal

# 命令行指定 JAKA 驱动
python scripts/collect_aruco_poses.py --camera hikvision_normal --robot-driver jaka

# 命令行指定 Modbus + 自定义 IP
python scripts/collect_aruco_poses.py --camera hikvision_normal --robot-driver modbus --robot-ip 192.168.1.200

# 不连接机械臂
python scripts/collect_aruco_poses.py --camera hikvision_normal --no-robot
```

优先级：**命令行 `--robot-driver` / `--robot-ip` > `config/robot.yaml`**。

## 快速开始

```bash
# 采集 ArUco 位姿数据（海康相机 + 机械臂，自动配网）
python scripts/collect_aruco_poses.py --camera hikvision_normal

# 采集 ArUco 位姿数据（RTSP网络相机，不连接机械臂）
python scripts/collect_aruco_poses.py --camera rtsp_webcam --no-robot

# 采集手眼标定数据（棋盘格）
python scripts/collect_handeye_data.py --camera hikvision_normal

# 手眼标定（必须显式指定模式）
python scripts/run_handeye_calib.py --mode eye-to-hand

# 在线估计目标位姿并验证（充电口场景）
python scripts/estimate_target_pose.py --camera hikvision_normal
```

## 内参标定流程

内参标定分三步，依次执行：

### 第 1 步：C++ 标定工具采集并计算内参

使用 `intrinsic_calib/` 目录下的 C++ 工具对棋盘格图片进行标定。
标定结果写入 `intrinsic_calib/intrinsic.txt`（Tab 分隔，可存多组参数）。

### 第 2 步：`import_intrinsics.py` — 将结果写入 cameras.yaml

```bash
# 预览（不写入文件）
python scripts/import_intrinsics.py \
    --camera hikvision_normal \
    --from-file intrinsic_calib/intrinsic.txt \
    --index 0 --dry-run

# 写入，同时修正分辨率
python scripts/import_intrinsics.py \
    --camera hikvision_normal \
    --from-file intrinsic_calib/intrinsic.txt \
    --index 0 --width 2448 --height 2048

# 黑白相机（intrinsic.txt 第二组，index=1）
python scripts/import_intrinsics.py \
    --camera hikvision_mono \
    --from-file intrinsic_calib/intrinsic.txt \
    --index 1 --dry-run
```

> **注意**：写入时 `yaml.dump` 会丢失 YAML 注释，写完后用 `git diff config/cameras.yaml` 确认变更符合预期。

主要参数：

| 参数 | 说明 |
|------|------|
| `--camera` | `cameras.yaml` 中的相机名称（必填）|
| `--from-file` | `intrinsic.txt` 路径（必填）|
| `--index` | 文件中第几组参数，从 0 开始（默认 0）|
| `--width / --height` | 同步更新传感器分辨率（可选）|
| `--dry-run` | 只打印对比，不写文件 |

### 第 3 步：`verify_intrinsic.py` — 验证重投影误差

读取 `cameras.yaml` 中已更新的内参，用棋盘格图片计算重投影误差，确认标定质量。

```bash
# 离线验证：遍历图片文件夹，自动统计
python scripts/verify_intrinsic.py \
    --camera hikvision_normal \
    --image-dir intrinsic_calib/data800/

# 实时验证：打开相机预览，s=采集样本，q=退出后输出统计
python scripts/verify_intrinsic.py --camera hikvision_normal
```

重投影误差参考标准：`< 0.5 px` 为优秀，`< 1.0 px` 为可用。

## 手眼标定流程

**配置**：支持 Eye-in-Hand（相机固定在机械臂末端）和 Eye-to-Hand（相机固定在外部）两种模式。
Eye-in-Hand 求解相机→末端的固定变换 `cam2gripper`；Eye-to-Hand 求解相机→基座的固定变换 `base_from_cam`。
**算法**：支持 OpenCV 全部 5 种闭式方法（TSAI/PARK/HORAUD/ANDREFF/DANIILIDIS），可自动选最优；支持迭代异常点剔除、Levenberg-Marquardt 非线性精炼、留一法诊断。最少需要 15 组配对姿态数据。

### 第 1 步：`collect_handeye_data.py` — 采集配对数据

手眼标定数据按模式分目录保存：

| 模式 | 适用安装 | 数据目录 | 结果文件 |
|------|----------|----------|----------|
| `eye-in-hand` | 相机固定在机械臂末端 | `data/handeye_eye_in_hand/` | `hand_eye_result.txt` (`cam2gripper`) |
| `eye-to-hand` | 相机固定在外部 | `data/handeye_eye_to_hand/` | `base_from_cam_result.txt` (`base_from_cam`) |

`--mode` 是必填参数。漏传时脚本会直接退出，避免把两种模式的数据写到错误目录。

#### 自动采集（推荐）

当前默认配置使用 KEBA 机械臂和 Orbbec 相机。眼在手外时，先 dry-run 检查轨迹：

```bash
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/auto_handeye_collect.py \
    --mode eye-to-hand \
    --motion-frame tool \
    --dry-run
```

确认安全后开始采集：

```bash
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/auto_handeye_collect.py \
    --mode eye-to-hand \
    --motion-frame tool \
    --no-display
```

采集成功后自动写入：

- `data/handeye_eye_to_hand/board_to_cam.txt` — 棋盘格→相机位姿
- `data/handeye_eye_to_hand/robot_tcp.txt` — 机械臂末端→基座位姿

眼在手上时把模式切换为 `eye-in-hand`，数据会写入 `data/handeye_eye_in_hand/`：

```bash
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/auto_handeye_collect.py \
    --mode eye-in-hand \
    --motion-frame tool \
    --no-display
```

#### 手动采集

连接相机与机械臂，将棋盘格固定在桌面，手动移动机械臂到不同姿态后按 `s` 同步保存。手动脚本默认用于 eye-in-hand 数据目录：

```bash
python scripts/collect_handeye_data.py --camera hikvision_normal
```

| 按键 | 操作 |
|------|------|
| `s` | 保存当前棋盘格位姿 + 机械臂 TCP（需同时检测到棋盘格）|
| `c` | 清空已保存数据重新采集 |
| `q` / `ESC` | 退出 |

采集结果：
- `data/handeye_eye_in_hand/board_to_cam.txt` — 棋盘格→相机位姿
- `data/handeye_eye_in_hand/robot_tcp.txt` — 机械臂末端→基座位姿

### 第 2 步：`run_handeye_calib.py` — 计算标定结果

```bash
# 眼在手外：相机固定在外部，棋盘格固定在工具端
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand

# 全量优化：多方法对比 + 异常点剔除 + 非线性精炼
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand \
    --full

# 眼在手外 + 留一法诊断
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand \
    --full \
    --loo

# 眼在手上
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-in-hand \
    --full

# 眼在手外 + 自定义数据路径
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand \
    --board data/handeye_eye_to_hand/board_to_cam.txt \
    --robot data/handeye_eye_to_hand/robot_tcp.txt \
    --output data/handeye_eye_to_hand/base_from_cam_result.txt

# 仅多方法对比（自动选最优）
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand \
    --compare-methods

# 指定方法 + 异常点剔除（阈值 3mm）
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand \
    --method horaud \
    --outlier-rejection \
    --max-error 3.0

# 留一法分析（定位坏点）
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-to-hand \
    --loo

# 自定义数据路径
/home/nvidia/miniconda3/envs/fisheye_env/bin/python scripts/run_handeye_calib.py \
    --mode eye-in-hand \
    --board data/handeye_eye_in_hand/board_to_cam.txt \
    --robot data/handeye_eye_in_hand/robot_tcp.txt \
    --output data/handeye_eye_in_hand/hand_eye_result.txt
```

#### 优化参数

| 参数 | 说明 |
|------|------|
| `--mode` | 标定模式：`eye-in-hand` 输出 `cam2gripper`，`eye-to-hand` 输出 `base_from_cam` |
| `--compare-methods` | 尝试所有 5 种方法，按误差排序，自动选最优 |
| `--method NAME` | 指定方法（tsai/park/horaud/andreff/daniilidis）|
| `--outlier-rejection` | 迭代剔除误差最大的位姿，直到所有点误差 < 阈值 |
| `--max-error MM` | 剔除阈值（默认 5.0 mm）|
| `--min-poses N` | 最少保留组数（默认 8），防止过度剔除 |
| `--refine` | 在闭式解基础上用 Levenberg-Marquardt 非线性优化 |
| `--loo` | 留一法分析：逐个去掉每组数据，看对误差的影响 |
| `--full` | 等效于 `--compare-methods --outlier-rejection --refine` |

#### 优化流程

使用 `--full` 时的处理流程：

1. **多方法对比**：5 种方法各跑一次，按误差排序，选最优方法
2. **异常点剔除**：用最优方法迭代标定，每轮剔除误差最大的点（> 阈值）
3. **非线性精炼**：在闭式解基础上用 LM 优化 6 个参数（Rodrigues 3 + 平移 3），若精炼后误差反而变大则自动放弃
4. **结果报告**：输出方法对比表、逐点误差、剔除摘要

#### 留一法分析

`--loo` 用于诊断坏点：依次去掉每组数据重新标定，若去掉某点后误差显著下降（delta < -0.5 mm），说明该点是坏点。N=20 时仅需 20 次标定（每次 <1ms），完全可行。

输出结果包含：
- 标定外参平移向量（mm）和旋转矩阵（ZYX 内旋欧拉角）
- **误差分析**：Eye-in-Hand 检验棋盘格在 base 坐标系下的一致性；Eye-to-Hand 检验棋盘格在 gripper 坐标系下的一致性
- **多方法对比表**（使用 `--compare-methods` 时）：排名、方法名、误差、质量
- **逐点误差表**：各位姿的误差，标记异常点
- **异常点剔除摘要**（使用 `--outlier-rejection` 时）

标定质量参考标准：

| 平均误差 | 等级 |
|----------|------|
| < 2 mm | 优秀 |
| < 5 mm | 良好 |
| < 10 mm | 一般 |
| ≥ 10 mm | 较差（建议重新采集）|

默认保存路径按模式分开，避免两种外参混用：

- Eye-in-Hand：`data/handeye_eye_in_hand/hand_eye_result.txt`，文件头标记 `transform: cam2gripper`
- Eye-to-Hand：`data/handeye_eye_to_hand/base_from_cam_result.txt`，文件头标记 `transform: base_from_cam`

`--full` 会启用多方法对比、异常点剔除和非线性精炼。若它需要剔除大量样本，或者优化后外参平移量明显不符合现场相机安装距离，即使最终一致性误差较小，也应视为数据或坐标约定存在问题，而不是直接采用该结果。

Eye-to-Hand 数据约定：

- `board_to_cam.txt`：棋盘格到相机的位姿 `target2cam`，单位 mm，ZYX 内旋欧拉角
- `robot_tcp.txt`：末端到基座的位姿 `gripper2base/base_from_gripper`，单位 mm，ZYX 内旋欧拉角
- 脚本内部会将 `gripper2base` 反成 `base2gripper` 后传给 OpenCV，并输出 `base_from_cam`

## 位姿估计流程

手眼标定完成后，用 `collect_aruco_poses.py` 实时检测 ArUco Marker，估计其相对相机的位姿。
支持多 Marker 同时检测、卡尔曼滤波平滑、多方法 PnP 最优选择。

```bash
# 海康相机 + 机械臂（同步保存 ArUco 位姿 + 机械臂 TCP）
python scripts/collect_aruco_poses.py --camera hikvision_normal

# 不连接机械臂（仅保存 ArUco 位姿）
python scripts/collect_aruco_poses.py --camera hikvision_normal --no-robot

# Mech-Eye 离线图片文件夹
python scripts/collect_aruco_poses.py --camera mecheye --image-folder ./mech_images
```

| 按键 | 操作 |
|------|------|
| `s` | 保存当前帧所有检测到的 ArUco 位姿 + 机械臂 TCP |
| `c` | 清空所有已保存的位姿文件和图片 |
| `r` | 重新连接机械臂 |
| `p` | 打印当前帧位姿到终端 |
| `q` / `ESC` | 退出 |

采集结果（保存到 `--output-dir`，默认当前目录）：
- `aruco_pose_id{N}.txt` — 每个 Marker ID 对应一个文件，每行一组位姿（米，XYZ内旋）
- `robot_tcp_id{N}.txt` — 每个 Marker ID 独立的 TCP 文件，与 `aruco_pose_id{N}.txt` **严格行对行对齐**（多 Marker 场景必须使用此文件做精度验证）
- `robot_tcp.txt` — 全局 TCP 文件（向后兼容，单 Marker 场景可用）
- `images/` — 每次保存时对应的原始图片

主要参数：

| 参数 | 说明 |
|------|------|
| `--no-temporal-filter` | 关闭 Kalman 角点滤波和位姿时序平滑 |
| `--output-dir` | 输出目录（默认 `.`）|
| `--image-folder` | Mech-Eye 离线模式：指定图片文件夹路径 |

## 视觉伺服 (PBVS / Hybrid)

基于手眼标定 + ArUco 检测，实现 Position-Based Visual Servoing（PBVS），并逐步扩展到 PBVS + IBVS 的混合控制。
当前工程分三阶段推进：

- Stage 1：手动 PBVS 步进，用于看目标位姿、验证手眼链路和安全步长
- Stage 2：自动 PBVS 闭环，用于远距离自动逼近
- Stage 3：Hybrid 状态机，远距离 PBVS，近距离切到精对齐阶段；当前先支持 `pbvs-fine`，并接入第一版 `ibvs-corners`

从这次版本开始，PBVS 控制前会统一做目标质量门控，使用：

- `target_data['reproj_err']`
- `target_data['status']`
- `target_data['method']`

门控策略：

- `OK`：允许手动/自动伺服
- `WARN`：允许显示和手动参考，但自动伺服不会继续追踪
- `REJECT`：禁止用于控制和运动（例如 `HOLD` 或重投影误差过大）

### Stage 1：`visual_servo.py` — 按键手动步进

实时检测 ArUco，按键控制机械臂逐步逼近参考位置。适合调试和验证。

```bash
python scripts/visual_servo.py --camera hikvision_normal

# 不连机械臂，仅打印计算结果
python scripts/visual_servo.py --camera hikvision_normal --no-robot

# 加载已有参考位姿
python scripts/visual_servo.py --camera hikvision_normal \
    --aruco-ref data/aruco/aruco_pose_ref.txt
```

| 按键 | 操作 |
|------|------|
| `r` | 记录当前 ArUco 位姿为参考（基准位置）|
| `m` | 计算目标 TCP，执行一步运动 |
| `+` / `-` | 调节 gain（步幅系数，默认 0.3）|
| `q` / `ESC` | 退出 |

### Stage 2：`visual_servo_auto.py` — 自动 PBVS 循环

在 Stage 1 基础上增加自动伺服：按 `a` 启动后，机械臂自动迭代逼近直到收敛。

```bash
python scripts/visual_servo_auto.py --camera hikvision_normal

# dry-run 模式
python scripts/visual_servo_auto.py --camera hikvision_normal --no-robot
```

| 按键 | 操作 |
|------|------|
| `r` | 设参考位置 |
| `a` | 启动/停止自动伺服 |
| `m` | 手动单步（自动未启动时）|
| `+` / `-` | 调节 base gain |
| `q` / `ESC` | 退出 |

自动伺服参数：

| 参数 | 说明 |
|------|------|
| `--gain` | 初始 base gain（默认 0.3）|
| `--conv-trans` | 收敛平移阈值 mm（默认 1.0）|
| `--conv-rot` | 收敛旋转阈值 deg（默认 0.5）|
| `--max-steps` | 最大迭代步数（默认 50）|
| `--timeout` | 总超时秒数（默认 120）|

安全机制：
- 单次移动超 50mm 或 5° 时拒绝执行
- 自适应 gain（误差大时小步，误差小时大步，防抖动）
- 连续检测丢失自动暂停（默认 10 帧）
- 运动失败立即停止

### Stage 3：`visual_servo_hybrid.py` — PBVS Approach + Fine Align

Hybrid 脚本用于渐进式接入 IBVS：

- `PBVS_APPROACH`：远距离粗逼近
- `ALIGN`：近距离精对齐

当前 `ALIGN` 支持两种模式：

- `pbvs-fine`：继续使用更小步长的 PBVS
- `ibvs-corners`：第一版基于 ArUco 四角点的 IBVS，仅控制 `x / y / rz`

```bash
# 默认：PBVS 粗逼近 + PBVS 精对齐
python scripts/visual_servo_hybrid.py --camera hikvision_normal

# 近距离对齐阶段切到第一版 IBVS
python scripts/visual_servo_hybrid.py \
    --camera hikvision_normal \
    --align-mode ibvs-corners
```

| 参数 | 说明 |
|------|------|
| `--gain` | 粗逼近阶段 PBVS base gain（默认 0.3）|
| `--fine-gain` | 精对齐阶段 gain（默认 0.12）|
| `--approach-trans` | 从 PBVS 进入 ALIGN 的平移阈值 mm（默认 15）|
| `--approach-rot` | 从 PBVS 进入 ALIGN 的旋转阈值 deg（默认 2.0）|
| `--fine-trans` | 完成对齐的平移阈值 mm（默认 2.0）|
| `--fine-rot` | 完成对齐的旋转阈值 deg（默认 0.5）|
| `--align-mode` | `pbvs-fine` 或 `ibvs-corners` |

第一版 `ibvs-corners` 的边界：

- 使用 ArUco 四角点作为图像特征
- 用当前 marker 深度近似全部特征点深度
- 当前只控制 `x / y / rz`
- 仍然复用现有安全检查和阻塞式 `move_and_wait()`

这意味着它已经能作为近距离精对齐入口，但还不是最终插枪控制器；后续仍需要现场调参和更细的特征/限幅设计。

## 自动充电主流程

`scripts/auto_charge_main.py` 是端到端的全场景自动充电状态机，串联鱼眼来车检测、ArUco 视觉定位、力控插入和归枪流程。鱼眼/双目/力控等尚未集成的模块用 stub 接口预留，方便后续替换。

### 整体流程

```
IDLE (等待来车)
  → MOVE_TO_GUN_PRE          运动到取枪预定位
  → ARUCO_GUN_ALIGN          ArUco 对准枪座定位码
  → GUN_PICKUP_INSERT        沿工具 Z 轴磁吸取枪
  → GUN_PICKUP_RETRACT       后退离开枪座
  → MOVE_TO_CHARGE_PRE       运动到双目粗定位 / 充电预定位
  → ARUCO_CHARGE_ALIGN       ArUco 对准充电口定位码
  → FORCE_INSERT             开力控 + 插入充电口
  → WAIT_CHARGING            保持力控等待充电
  → FORCE_RETRACT            力控状态下回退
  → FORCE_TEARDOWN           关闭力控
  → MOVE_TO_GUN_RETURN_PRE   运动到归枪预定位
  → GUN_RETURN_INSERT        沿工具 Z 轴归枪（无需视觉）
  → GUN_RETURN_RETRACT       后退离开枪座
  → MOVE_TO_HOME             回默认位
  → DONE
```

每个状态出错会按 `retry.max_retries_per_step` 重试，超限则进入 `ABORTED` 并执行安全清理（关力控 → 断连）。

### 关键设计

- **沿工具 Z 轴移动统一用 `offset_pose_along_tool_axis()` + ABS 模式**：JAKA `linear_move` INCR 模式的参考坐标系 SDK 文档没有明确说明，因此读当前 TCP → 计算工具 Z 方向上的绝对目标 → ABS 模式运动，数学严格、不依赖 INCR 行为。`scripts/force_insert_z.py` 也已同步改为该方案。
- **归枪不需要视觉定位**：归枪时手上带枪会遮挡 marker，且枪座位置固定，直接到预设位 + Z 轴插入即可。只有取枪需要 ArUco 对准。
- **力控贯穿插入→保持→回退全程**：`FORCE_INSERT` 前 setup，`FORCE_RETRACT` 完成后才 teardown，回退也带力控，可安全脱离。
- **两套独立的 ArUco reference**：取枪用 marker ID 1（枪座），充电口用 marker ID 2，分别保存 `aruco_ref` + `tcp_ref`。

### 准备工作

1. **采集两套 ArUco reference**（用现有 `oneshot_move_insert.py`，按 `r` 保存）：

```bash
# 采集枪座 reference
python scripts/oneshot_move_insert.py --target-marker 1 \
    --aruco-ref data/charging/gun_dock_aruco_ref.txt

# 采集充电口 reference
python scripts/oneshot_move_insert.py --target-marker 2 \
    --aruco-ref data/charging/charge_port_aruco_ref.txt
```

`tcp_ref` 路径会自动从 `aruco_ref` 派生（替换 `aruco_pose_ref` → `tcp_ref`）。

2. **示教各预设位姿**并保存到 `data/charging/`：
   - `home_pose.txt` — 默认位
   - `gun_pre_pose.txt` — 取枪预定位
   - `gun_return_pre_pose.txt` — 归枪预定位
   - `charge_pre_pose.txt` — 充电口粗定位（双目 stub 数据）

格式：CSV 一行 `x_mm,y_mm,z_mm,rx_deg,ry_deg,rz_deg`。

3. **配置 stub 数据**：
   - `data/charging/vehicle_signal.txt` — 内容 `1` 表示有车
   - `data/charging/stereo_coarse_pose.txt` — 双目粗定位姿（同上格式）

### 运行

```bash
# 全流程正式运行
python scripts/auto_charge_main.py

# Dry run：不连接机械臂，仅打印动作
python scripts/auto_charge_main.py --dry-run

# 单步调试：每个状态前暂停等待 Enter
python scripts/auto_charge_main.py --single-step --skip-vehicle

# 跳过来车检测，立即开始
python scripts/auto_charge_main.py --skip-vehicle

# 从指定状态开始（调试用）
python scripts/auto_charge_main.py --start-state MOVE_TO_CHARGE_PRE
```

主要参数：

| 参数 | 说明 |
|------|------|
| `--config` | 流程配置文件路径（默认 `config/auto_charge.yaml`）|
| `--dry-run` | 不执行运动，仅打印日志 |
| `--start-state` | 从指定状态开始，状态名见 `ChargeState` 枚举 |
| `--single-step` | 每步暂停等待 Enter |
| `--skip-vehicle` | 跳过车辆检测立即开始 |
| `--robot-ip` | 覆盖机械臂 IP |

### 配置文件 `config/auto_charge.yaml`

集中管理所有参数：

| 节 | 说明 |
|----|------|
| `positions` | 各预设位姿文件路径（home / gun_pre / gun_return_pre / charge_pre）|
| `aruco` | 取枪和充电口的 marker ID + reference 文件路径 |
| `motion` | 速度分档（`speed_fast/approach/insert`）+ 安全阈值（`max_trans_mm/max_rot_deg`）|
| `distances` | 各阶段插入/后退距离（mm）|
| `force_control` | 目标力、阻尼、速度、X/Y/旋转柔顺开关、力超限阈值 |
| `detection` | ArUco 检测帧数、稳定帧数、RAW 模式开关 |
| `retry` | 每步最大重试次数 |
| `vehicle_detection` | 鱼眼 stub：`preset` 直接返回，`file` 读文件 |
| `stereo_camera` | 双目 stub：`file` 模式从文件读 6DOF 粗定位 |

### 集成接口（待替换）

| 模块 | 当前 stub | 接入点 |
|------|----------|--------|
| 鱼眼来车检测 | `VehicleDetector` 类，preset/file 模式 | 替换 `is_vehicle_present()` 实现 |
| 双目粗定位 | `StereoPositioner` 类，file 模式 | 替换 `get_coarse_pose()` 实现 |
| 充电完成检测 | `_handle_wait_charging` 直接 pass-through | 接入 BMS 信号或外部 IO |
| 取枪到位检测 | TCP Z 位移量间接判断 | 加 DIO 检测磁吸状态 |

## 自动手眼采样

`auto_handeye_collect.py` 现在不再依赖写死的绝对轨迹点，而是围绕一个给定的 TCP 中心位姿自动生成采样点。

```bash
# 用当前 TCP 作为采样中心
python scripts/auto_handeye_collect.py \
    --mode eye-to-hand \
    --camera orbbec_335lg \
    --robot-driver keba

# 显式指定采样中心
python scripts/auto_handeye_collect.py \
    --mode eye-to-hand \
    --camera orbbec_335lg \
    --robot-driver keba \
    --start-pose -350 750 350 -177.5 -1.6 89.5

# 先看采样点，不实际运动
python scripts/auto_handeye_collect.py \
    --mode eye-to-hand \
    --camera orbbec_335lg \
    --robot-driver keba \
    --start-pose -350 750 350 -177.5 -1.6 89.5 \
    --dry-run

# 沿中心 TCP 的工具坐标系生成采样点
python scripts/auto_handeye_collect.py \
    --mode eye-to-hand \
    --camera orbbec_335lg \
    --robot-driver keba \
    --motion-frame tool
```

默认采样策略：

- 空间范围：围绕中心位姿形成约 `200mm x 200mm x 130mm` 的采样块
- 位置模板：中心点、6 个轴点、4 个 XY 角点、4 个补点
- 姿态模板：原姿态、`Rx+`、`Rx-`、`Ry+`、`Rz-`
- 总采样点数：默认 51 个

`--motion-frame base` 是默认行为，偏移量按基坐标系解释。`--motion-frame tool` 时，平移偏移沿中心 TCP 的工具坐标轴解释，旋转增量也按工具局部轴构造，适合自动采集 eye-to-hand 数据时保持工具端棋盘格的局部运动方向一致。

## 精度验证

### 离线一：`verify_aruco_motion.py` — ArUco 检测精度（与手眼解耦）

自动从 TCP 数据中检测**纯平移段**（角度不变）和**纯旋转段**（位置不变），
每段内部做 C(n,2) 全配对比较。不同段之间不跨组配对。
**与手眼标定完全解耦**，单独反映 ArUco 检测精度。

支持混合数据：同一文件中既有纯平移数据也有纯旋转数据，甚至多组不同角度下的纯平移，
脚本会自动识别并分组独立验证。

```bash
python scripts/verify_aruco_motion.py
python scripts/verify_aruco_motion.py \
    --aruco-file aruco_pose_id0.txt \
    --tcp-file robot_tcp_id0.txt -v
```

| 参数 | 说明 |
|------|------|
| `--aruco-file` | ArUco 位姿文件（默认 `aruco_pose_id0.txt`）|
| `--tcp-file` | 与 aruco-file 行对行对齐的 TCP 文件（默认 `robot_tcp_id0.txt`）|
| `--angle-tol` | 角度变化容差（度，默认 0.05），相邻帧角度差 < 此值视为纯平移 |
| `--pos-tol` | 位置变化容差（米，默认 0.0005），相邻帧位移 < 此值视为纯旋转 |
| `--marker-id` | Marker ID，仅用于日志提示（默认 0）|
| `-v` | 打印每对配对的详细信息 |

误差定义：
- **平移**：`|d_tool - d_cam|`（mm），C(n,2) 全配对
- **旋转**：`|theta_tool - theta_cam|`（°），C(n,2) 全配对

### 离线二：`verify_pose_chain.py` — 全链路联合精度

利用配对数据 `(aruco_i, tcp_i)` 和手眼标定结果预测 `tcp_j`，与真值对比。
反映**手眼标定 + ArUco 检测的联合误差**。

```bash
python scripts/verify_pose_chain.py
python scripts/verify_pose_chain.py \
    --aruco-file aruco_pose_id0.txt \
    --tcp-file robot_tcp_id0.txt \
    --hand-eye data/handeye_eye_in_hand/hand_eye_result.txt
```

| 参数 | 说明 |
|------|------|
| `--aruco-file` | ArUco 位姿文件（默认 `aruco_pose_id0.txt`）|
| `--tcp-file` | 与 aruco-file 行对行对齐的 TCP 文件（默认 `robot_tcp_id0.txt`）|
| `--hand-eye` | Eye-in-Hand 手眼标定结果（默认 `data/handeye_eye_in_hand/hand_eye_result.txt`）|
| `--marker-id` | Marker ID，仅用于日志提示（默认 0）|

配对方式：全组合 N*(N-1)/2 对（充分利用所有数据）。

### 在线：`estimate_target_pose.py` — 实时全链路一致性

实时估算目标位置（如充电口正前方）的机械臂 TCP，通过在不同机械臂位置多次采样检验整条链路的一致性。

```bash
python scripts/estimate_target_pose.py --camera hikvision_normal

# 加载已有参考位姿（跳过步骤 1）
python scripts/estimate_target_pose.py \
    --camera hikvision_normal \
    --aruco-ref aruco_pose_ref.txt
```

| 按键 | 操作 |
|------|------|
| `r` | 将机械臂移到参考位置（充电口前方），按 r 保存当前 ArUco 位姿为参考 |
| `s` | 采集当前估算的目标 TCP（移到不同位置多次采集，统计一致性）|
| `q` / `ESC` | 退出并打印汇总统计 |

屏幕实时显示：当前 ArUco 位姿、估算目标 TCP、多次采样的位置一致性（标准差，单位 mm）。

> **注意**：一致性标准差反映的是**手眼标定精度**与**相机 ArUco 估计精度**的联合误差，不能单独归因。若标准差偏大，建议先用 `verify_aruco_motion.py` 隔离 ArUco 检测误差，再用手眼标定误差分析排查。

## 项目结构

```
robovision/          # 核心库
├── cameras/         # 相机抽象层
├── detection/       # ArUco / 棋盘格 / 黑色方块检测
├── tracking/        # 卡尔曼滤波 / 位姿平滑
├── geometry/        # 坐标变换工具
├── calibration/     # 内参 / 手眼标定算法
├── robot/           # 机械臂接口（JAKA / Modbus）+ build_robot() 工厂
├── servo/           # PBVS 视觉伺服（步进计算 / 会话管理 / OSD 显示）
├── network.py       # 网络接口自动配置
├── io/              # 文件读写工具
├── visualization/   # 位姿可视化
└── config/          # 配置加载器

config/              # YAML 配置（相机内参、标记尺寸、检测参数）
scripts/             # 入口脚本（替代原有各独立脚本）

_deprecated_*.py     # 归档的旧脚本（已被 scripts/ 替代）
HK_cam/              # 海康 MVS SDK 参考代码（保留）
Handeyecalib/        # 手眼标定数据目录（_deprecated_*.py 已归档）
mecheye_python_samples/  # Mech-Eye 厂商 Python 示例
jaka-python-sdk/     # JAKA 机械臂 Python SDK
intrinsic_calib/     # 内参标定 C++ 工具链
```

## 数据文件格式

以下格式完全向后兼容，已有数据集可直接使用：

| 文件 | 格式 |
|------|------|
| `intrinsic_calib/intrinsic.txt` | Tab分隔，两组相机参数 |
| `robot_tcp.txt` | CSV：`x,y,z,rx,ry,rz`（米，度，XYZ内旋）|
| `aruco_pose_id{N}.txt` | CSV：`x,y,z,rx,ry,rz`（米，度，XYZ内旋）|
| `data/handeye_eye_in_hand/hand_eye_result.txt` | Eye-in-Hand 手眼标定结果 |
| `data/handeye_eye_in_hand/board_to_cam.txt` | Eye-in-Hand 标定板到相机位姿 |
| `data/handeye_eye_to_hand/base_from_cam_result.txt` | Eye-to-Hand 手眼标定结果 |
| `data/handeye_eye_to_hand/board_to_cam.txt` | Eye-to-Hand 标定板到相机位姿 |

## 坐标约定

- **机械臂 TCP 位姿**：`[x(m), y(m), z(m), rx(°), ry(°), rz(°)]`，XYZ内旋（JAKA格式）
- **相机位姿**：`[tx(m), ty(m), tz(m), rx(°), ry(°), rz(°)]`，XYZ内旋
- **手眼标定输出**：`cam2gripper`（相机到机械臂末端的变换）

## 版本说明

- `v0.1-legacy`：原始脚本集合，功能完整，作为重构基准线（标签：`v0.1-legacy`）
- `v0.2`：重构完成，模块化库结构，旧脚本已归档为 `_deprecated_` 前缀

### 重构概览（v0.1 → v0.2）

| 旧脚本 | 新入口 |
|--------|--------|
| `aruco_pose_from_hkws_cam_multi_aruco.py` 等 7 个 | `scripts/collect_aruco_poses.py --camera <name>` |
| `Handeyecalib/chessboard_est_*.py` 等 4 个 | `scripts/collect_handeye_data.py --camera <name>` |
| `Handeyecalib/hand_eye_calib.py` | `scripts/run_handeye_calib.py` |
| `verification_*.py` 等 6 个 | `scripts/estimate_target_pose.py` |
| `intrinsic_calib/verifyintrin.py` | `scripts/verify_intrinsic.py`（验证）+ `scripts/import_intrinsics.py`（导入）|

旧脚本归档在原位置，文件名以 `_deprecated_` 开头，可通过 `v0.1-legacy` 标签恢复完整原始版本。

## 配置

相机内参、标记尺寸、检测参数均集中在 `config/` 目录的 YAML 文件中管理，
替代原先分散在 20+ 个脚本中的硬编码。

## 依赖

- Python >= 3.8
- OpenCV (with contrib, for ArUco)
- NumPy
- SciPy
- PyYAML
- Mech-Eye Python SDK (for Mech-Eye 3D camera)
- MVS SDK (for Hikvision camera, system-installed)
- pymodbus (for Modbus TCP robot)
- JAKA Python SDK (jkrc, optional)
