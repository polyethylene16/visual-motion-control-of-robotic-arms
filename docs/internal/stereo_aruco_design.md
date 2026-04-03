# 双目相机 ArUco 位姿估计方案

## 概述

本方案支持使用 RGBD 双目相机（如奥比中光 Gemini 335LG）进行 ArUco 标记位姿估计。
相比传统单目 solvePnP 方法，利用深度图直接获取角点 3D 坐标，
通过 SVD 刚体配准求解位姿，显著提升低分辨率场景下的平移精度。

### 应用场景

- 充电枪自动插入（eye-in-hand，近距离 0.1-0.5m）
- 低分辨率相机（~1MP）+ 小尺寸 ArUco 码（1.5cm）
- 精度要求：+-1mm / +-0.5 度

---

## 算法设计

### 传统单目 PnP vs 深度 SVD 配准

| | solvePnP（单目） | SVD 刚体配准（双目） |
|---|---|---|
| **输入** | 3D 模型点 + 2D 图像点 | 3D 模型点 + 3D 观测点 |
| **深度来源** | 几何推算（依赖焦距精度） | 深度传感器实测 |
| **数学方法** | 非线性迭代优化 | SVD 分解（闭式解） |
| **平移精度瓶颈** | 2D 角点精度 + 内参精度 | 深度传感器精度 |
| **小目标表现** | Z 方向误差大（共面退化） | 各方向误差均匀 |

### 核心流程

```
RGB 图像 + 深度图（已对齐）
        |
        v
[1] ArUco 2D 检测（不变）
    - CLAHE 预处理 + 多尺度检测
    - 角点亚像素精化 (cornerSubPix)
    - 可选卡尔曼滤波
        |
        v
[2] 深度查询（新增）
    - 每个角点取 7x7 邻域 patch
    - 过滤无效深度（=0）
    - 取中值深度（抗边缘飞点）
    - 反投影: (u,v,Z) -> (X,Y,Z)
        |
        v
[3] SVD 刚体配准（新增）
    - 输入: 模型 3D 点 (4x3) + 观测 3D 点 (4x3)
    - 去中心化 -> H = P_obj^T @ P_obs
    - SVD(H) = U S V^T
    - R = V^T @ diag(1,1,det) @ U^T
    - t = centroid_obs - R @ centroid_obj
    - 输出: R (3x3), t (3x1), RMSE (mm)
        |
        v
[4] 质量检查 + 自动回退
    - 有效深度点 >= 3 ?
    - RMSE < 3mm ?
    - 不满足 -> 回退到传统 PnP
        |
        v
[5] 位姿平滑（复用现有）
    - SLERP 旋转平滑
    - EMA 平移平滑
    - 异常帧门控 (WARN/REJECT/HOLD)
```

### 深度查询策略

为什么用**中值**而不是均值：ArUco 角点位于黑白边界，
深度传感器在此类边缘容易产生飞点（flying pixels），
中值滤波可以有效剔除这些异常值。

```
角点 (u, v)
    |
    v
取 7x7 邻域深度值
    |
    v
过滤 depth == 0（无效）
    |
    v
取中值 -> Z_median
    |
    v
反投影:
  X = (u - cx) * Z / fx
  Y = (v - cy) * Z / fy
```

### 精度分析

在 Gemini 335LG 典型参数下（0.3m 工作距离）：

- **深度精度**: +-1mm（结构光在近距离表现良好）
- **角点 2D 精度**: +-1-2 像素（1MP 分辨率）
- **X/Y 反投影误差**: 2px x 300mm / 600(fx) = +-1mm
- **单帧总误差**: +-1-2mm 平移，+-1-2 度旋转
- **时域滤波后**: +-0.5-1mm 平移，+-0.5-1 度旋转

### 回退机制

系统在以下情况自动回退到传统 PnP：

1. 深度图全为 0（传感器故障或超出范围）
2. 4 个角点中有效深度 < 3 个（部分遮挡或边缘缺失）
3. SVD 配准 RMSE > 3mm（配准质量不佳）

回退时输出的 `method` 字段会标注为 `PNP_FALLBACK(IPPE_SQ)` 等。

---

## 使用方法

### 1. 硬件准备

- 奥比中光 Gemini 335LG（或其他支持 pyorbbecsdk 的型号）
- 安装 pyorbbecsdk：参考 Orbbec SDK v2 官方文档
- USB3.0 连接到 Jetson

### 2. 相机标定

将 RGB 相机标定后的内参填入 `config/cameras.yaml` 的 `orbbec_335lg` 条目：

```yaml
orbbec_335lg:
  type: orbbec
  connection:
    device_id: 0
  intrinsics:
    camera_matrix:
      - [fx, 0.0, cx]
      - [0.0, fy, cy]
      - [0.0, 0.0, 1.0]
    dist_coeffs: [k1, k2, p1, p2, k3]
    width: 1280
    height: 800
  depth:
    align_to_color: true     # 深度对齐到 RGB
    min_depth_mm: 100        # 最小有效深度 (mm)
    max_depth_mm: 600        # 最大有效深度 (mm)
```

### 3. 运行采集脚本

```bash
# 激活 conda 环境
conda activate transfuser

# 使用 Orbbec 双目相机采集 ArUco 位姿
python scripts/collect_aruco_poses.py --camera orbbec_335lg --robot

# 不连接机械臂（仅测试相机）
python scripts/collect_aruco_poses.py --camera orbbec_335lg --no-robot

# 可选：禁用时序滤波
python scripts/collect_aruco_poses.py --camera orbbec_335lg --no-temporal-filter --no-robot
```

### 4. 操作键

| 键 | 功能 |
|----|------|
| `s` | 保存当前帧位姿和图片 |
| `c` | 清空所有已保存数据 |
| `r` | 重新连接机械臂 |
| `p` | 打印当前位姿（会显示 SVD/PNP_FALLBACK 方法） |
| `q`/`ESC` | 退出 |

### 5. 输出说明

位姿输出格式与单目模式完全兼容：

```
# aruco_pose_id0.txt
# X(mm), Y(mm), Z(mm), rx(deg), ry(deg), rz(deg)
12.34, -5.67, 289.01, 2.15, -1.33, 178.92
```

输出的 `method` 字段可以区分使用了哪种求解方式：
- `SVD`: 深度 SVD 刚体配准（正常路径）
- `PNP_FALLBACK(IPPE_SQ)`: 回退到 PnP（深度不可用时）

---

## 代码结构

### 新增文件

| 文件 | 说明 |
|------|------|
| `robovision/cameras/orbbec.py` | OrbbecCamera 实现（RGB + Depth 流） |
| `robovision/detection/depth_pose.py` | 深度位姿估计核心算法（SVD 配准） |

### 修改文件

| 文件 | 改动 |
|------|------|
| `robovision/cameras/__init__.py` | 注册 OrbbecCamera，build_camera() 支持 type=orbbec |
| `robovision/detection/aruco.py` | detect() 增加 depth_map 参数，有深度走 SVD 路径 |
| `config/cameras.yaml` | 新增 orbbec_335lg 配置 |
| `scripts/collect_aruco_poses.py` | 支持 read_rgbd() 自动传深度图 |

### 向后兼容

- 所有现有单目相机的使用方式完全不变
- `detect(frame)` 不传 depth_map 时走原有 PnP 路径
- `read_frame()` 在 OrbbecCamera 上也正常工作（只返回 RGB）

---

## 后续优化方向

1. **多点过约束 SVD**: 在 ArUco 码区域内采样更多深度点（16-25个），提高配准鲁棒性
2. **平面拟合辅助**: 对码区域做 RANSAC 平面拟合，获得更精确的法向量
3. **点云精配准 (ICP)**: 极近距离时（<0.1m），使用充电口本身的点云特征做 ICP 精对准
4. **深度时域滤波**: 对深度图本身做时域滤波，进一步降低单帧深度噪声
