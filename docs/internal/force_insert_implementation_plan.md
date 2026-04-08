# JAKA 力控充电枪插入 —— 完整实施路线

## 项目现状

充电枪自动插入需要从视觉预插入位出发，克服 ±3~5mm 的 XY 偏差和若干度的角度偏差，沿 Z 轴完成插入。当前状态：

- ✅ 已写好烟雾测试脚本 `scripts/force_insert_smoke.py`（5 步，Z+Rx/Ry 柔顺）
- ✅ 设计文档已有状态机定义（`docs/internal/force_control_test_plan.md`）和系统交接协议（`vision_force_charger_handoff.md`）
- ❌ 烟雾测试尚未在真机上跑过（tuple 字段顺序、坐标系方向均未验证）
- ❌ JAKARobot 类无任何力控 API 封装
- ❌ 无螺旋搜索、微振插入实现
- ❌ 无完成检测 / 失败回退逻辑

视觉精度约 ±3~5mm，充电口倒角约 ±1~3mm → **偏差可能超过倒角**，必须有 XY 搜索策略兜底。

## 实施路线总览（6 个 Phase）

```
Phase 1  烟雾测试 ──→  Phase 2  X/Y 柔顺 ──→  Phase 3  螺旋搜索 + 微振
   │                     │                        │
   │  验证 SDK 调用       │  验证全向柔顺           │  验证 servo_p 画圈 +
   │  字段顺序             │  手推 X/Y 能让          │  fz 骤降检测
   │  坐标系方向           │                        │
   ↓                     ↓                        ↓
Phase 4  封装 force_insert ──→  Phase 5  状态机集成 ──→  Phase 6  联调
   │                              │                        │
   │  进 JAKARobot 类              │  insert/hold/retract    │  视觉 → 预插入 →
   │  含完成检测 + 回退             │  Modbus 寄存器           │  力控 → 充电 → 拔出
   │                              │                        │
   ↓                              ↓                        ↓
   验证: 单独跑 force_insert      验证: 状态机流转           验证: 全流程
```

---

## Phase 1: 烟雾测试（当前阶段，已完成脚本编写）

**目标**：在真机上钉死所有基础未知项

**文件**：`scripts/force_insert_smoke.py`（已有 383 行，不需改动）

**操作**：把机器人搬到安全区域，连上 Jetson，运行脚本

| Step | 验证什么 | 成功标准 |
|---|---|---|
| 0 连接 | login/power_on/enable | 返回 0 |
| 1 传感器 | get_torque_sensor_data 格式 + 校零 | 校零后 6 路 ≈ 0 |
| 2 Z 方向 | Z+30mm 是充电枪插入方向 | Δz ≈ +30mm，肉眼方向对 |
| 3 参数配置 | **tuple 字段顺序**（set 后 get 比对） | axis=3 的 opt=1, ft_constant=10; axis=4/5 的 opt=1, damping=60 |
| 4 柔顺 | Z 方向让步 + Rx/Ry 让步 + X/Y/Rz 不让 | 手感测试通过 |

**柔顺策略（本轮）**：

| 轴 | opt | ft_constant | 行为 |
|---|---|---|---|
| X (1), Y (2) | 0 | — | 刚性（本轮先不开，变量隔离） |
| Z (3) | 1 | 10N | 主动压紧（≈1 公斤水果的推力） |
| Rx (4), Ry (5) | 1 | 0 | 任意外力矩都让步 → 自适应对正姿态 |
| Rz (6) | 0 | — | 刚性 → 防止充电枪被扭转损坏接口 |

**产出**：
- 确认的 tuple 字段顺序 → 后续所有代码的基础
- 确认的坐标系方向 → Z+ 就是插入方向
- 确认的 damping 合理范围 → 后续调参起点
- 完整的终端输出 → 分析确认

---

## Phase 2: 加 X/Y 平移柔顺

**前置**：Phase 1 跑通

**目标**：让全部 5 个柔顺轴（X/Y/Z/Rx/Ry）同时生效，验证「全向自适应对中」

**文件**：`scripts/force_insert_smoke.py` —— 只改配置区和 Step 3/4

**改动**：

```python
# 配置区新增
USE_XY_COMPLIANCE = True

# Step 3 配置循环：X/Y 从 opt=0 改为 opt=1, ft_constant=0
elif axis in (1, 2) and USE_XY_COMPLIANCE:
    cfg = (axis, 1, DAMPING, 0.0, 0.0, 0.0)  # 自适应对中
```

`ft_constant=0` 的含义：「我希望这个轴上的力是 0」→ 任何外力都被阻抗环看作「超过目标」→ 机械臂主动让步 → 充电枪被端口边沿引导着平移对中。

**验证**：
- 开柔顺后横推 X/Y → 应该能推动了
- 同时保持 Z 恒力 + Rx/Ry 自适应 + Rz 刚性
- 多人配合：一人推、一人看终端 F/T 读数

**产出**：全向柔顺可用，为 Phase 3 打基础

---

## Phase 3: 螺旋搜索 + 微振插入

**前置**：Phase 2 跑通

**目标**：验证 servo_p + 力控联动，实现搜索和微振两种插入辅助策略

**文件**：`scripts/force_insert_smoke.py` —— 新增 Step 5（螺旋搜索）和 Step 6（微振插入）

### 螺旋搜索（Step 5）

**原理**：XY 偏差超出倒角范围时，充电枪顶在端口表面进不去。通过在 XY 平面画由小到大的螺旋线，让枪头在接触面上「滑动搜索」，一旦滑到充电口位置 → Z 方向阻力突然消失（fz 骤降）→ 掉进去了。

```
俯视图（枪头在充电口表面画螺旋）：

    ┌─ 充电口 ─┐
    │          │
    │   ╭──╮   │
    │  ╱ ╭─╮  │
    │ │ ╱ ╭╮│  │    螺旋从中心向外展开
    │ │ │ ●││  │    ● = 起点（视觉给的位置）
    │ │ ╲ ╰╯│  │    每圈半径增大 0.5mm
    │  ╲ ╰─╯  │    最大半径 5mm
    │   ╰──╯   │    搜索时间 ≈ 20秒
    └──────────┘
```

使用 servo_p（8ms 周期伺服模式）实现：

```python
# 伪代码
robot.servo_speed_foresight(15, 0.03)  # 滤波参数（节卡 PDF 推荐值）
robot.servo_move_enable(1)
time.sleep(0.1)
robot.set_ft_ctrl_mode(1)

t = 0
r_max = 5.0       # 最大搜索半径 5mm（覆盖 ±5mm 偏差）
omega = 2*pi/2.0   # 2 秒一圈
dr_per_rev = 0.5   # 每圈半径增大 0.5mm → 约 10 圈搜到 5mm
dt = 0.008         # 8ms 伺服周期

while t < timeout:
    r = min(r_max, dr_per_rev * omega * t / (2*pi))
    dx = r * cos(omega * t) * dt * omega  # 增量位移
    dy = r * sin(omega * t) * dt * omega
    robot.servo_p([dx, dy, 0, 0, 0, 0], INCR)

    # 检测：fz 骤降 → 找到入口
    fz = get_force_z()
    if fz < FORCE_DROP_THRESHOLD:
        print("入口找到！")
        break

    time.sleep(dt)
    t += dt

robot.set_ft_ctrl_mode(0)
robot.servo_move_enable(0)
```

**力信号判据**：

```
fz 时间序列（螺旋搜索过程中）：

   10N ──────────────╲
                      ╲ ← 枪头滑进充电口！fz 骤降
                       ──────── ~2N

   同时 z 位置突然跳变 +3mm 以上 → 双重确认
```

**关键验证点**：
- servo_p 在 Python 里的调用方式和周期要求（8ms 能不能从 Python 端满足？）
- INCR 模式的增量传参格式（`[dx, dy, dz, drx, dry, drz]` 还是绝对位姿？）
- servo_speed_foresight 的正确参数
- 力传感器读数在 servo 模式下是否实时更新

**关键风险**：Python 的 `time.sleep(0.008)` 精度不够（实际可能 10~15ms），可能导致轨迹抖动。缓解方案：
- 用 `servo_speed_foresight` 加大滤波窗口来容错
- 或用线程做高精度定时器
- 终极退路：用 `linear_move` 非阻塞 + 柔顺画粗粒度螺旋（牺牲平滑度但可用）

### 微振插入（Step 6）

**原理**：动摩擦 < 静摩擦。枪头压在口沿上不动时是静摩擦，推不进去。一旦加上高频微振，变成动摩擦，阻力骤降，加上恒力下压就「蹭」进去了。

```python
# 伪代码：Z 方向恒力推进 + XY 高频微振
vibration_amp = 0.3   # mm，振幅（肉眼几乎看不出）
vibration_freq = 10   # Hz
dz_per_step = 0.02    # mm/step，缓慢推进

while z_current < z_target:
    dx = vibration_amp * sin(2*pi*vibration_freq*t)
    dy = vibration_amp * cos(2*pi*vibration_freq*t)
    robot.servo_p([dx, dy, dz_per_step, 0, 0, 0], INCR)

    fz = get_force_z()
    if fz > FORCE_STALL_THRESHOLD:
        print("碰底/卡住")
        break

    time.sleep(0.008)
```

**验证**：
- 微振动作在肉眼下可见（枪头在轻微抖动）
- Z 方向确实在缓慢前进
- 碰底检测有效（fz 突然升高）

**产出**：
- 确认 servo_p + 力控联动可用
- 确认的 servo_p 参数格式和周期要求
- 螺旋搜索和微振各自的调参起点

---

## Phase 4: 封装 force_insert 进 JAKARobot 类

**前置**：Phase 3 的 servo_p + 力控联动验证通过

**目标**：把验证好的参数和逻辑封装为可复用的方法

**文件**：`robovision/robot/jaka.py`

### 新增方法

```python
class JAKARobot(RobotBase):
    # ... 现有方法 ...

    # ── 力控基础 ──
    def setup_force_control(self, target_force_z, damping, rot_damping,
                            soft_limit_f, soft_limit_t):
        """配置全向柔顺参数 + 软限位 + 校零。"""

    def enable_compliance(self):
        """开启柔顺模式 (set_ft_ctrl_mode(1))。"""

    def disable_compliance(self):
        """关闭柔顺模式 (set_ft_ctrl_mode(0))。"""

    def get_force_torque(self):
        """读取 6 路力/力矩，返回 (fx, fy, fz, tx, ty, tz)。"""

    # ── 插入动作 ──
    def force_insert(self, depth_mm, target_force_n=10, speed_mmps=5,
                     search_radius_mm=5, vibration_amp_mm=0.3,
                     timeout_s=30):
        """
        力控插入完整流程：
        1. 配置柔顺 + 校零
        2. Z 直推尝试（如果偏差在倒角内，直接进去）
        3. 直推失败 → 螺旋搜索（Z 恒力 + XY 画螺旋）
        4. 找到入口 → 微振辅助推进
        5. 完成检测（Z 到位 or 碰底）
        返回 (success: bool, actual_depth_mm: float, final_force: tuple)
        """

    def force_retract(self, depth_mm, speed_mmps=10):
        """力控拔出：Z- 直线回退，到预插入位后关柔顺。"""

    def force_hold(self, timeout_s=600):
        """
        保持模式：维持柔顺，补偿车体晃动。
        阻塞直到超时或外部调用 release_hold()。
        """
```

### force_insert 内部流程

```
force_insert(depth=100mm, search_radius=5mm)
    │
    ├─ setup_force_control(...)
    ├─ zero_end_sensor()
    ├─ enable_compliance()
    │
    ├─ Phase A: 直推尝试 ───────────────────────────────┐
    │   linear_move Z+depth, 非阻塞                      │
    │   监控: fz 稳定 + z 持续推进 → 直接进去了            │
    │         fz > 阈值 + z 不动   → 直推失败, 进 Phase B │
    │         超时 15s             → 进 Phase B           │
    │                                                    │
    ├─ Phase B: 螺旋搜索 ───────────────────────────────┐│
    │   motion_abort() 停掉直推                          ││
    │   servo_move_enable(1) + servo_p 画螺旋             ││
    │   监控: fz 骤降(< 3N) + z 突然前移 → 找到入口        ││
    │         搜完 r_max 圈仍没找到  → 返回失败             ││
    │                                                    ││
    ├─ Phase C: 微振推进 ───────────────────────────────┐││
    │   servo_p: Z 缓推 + XY 微振                        │││
    │   监控: z 到达 depth      → 返回成功                 │││
    │         fz > 碰底阈值      → 返回成功(碰底)          │││
    │         超时               → 返回失败                │││
    │                                                    │││
    ├─ 收尾: disable_compliance + servo_move_enable(0)   │││
    └─ 返回 (success, actual_depth, final_force)         │││
```

### 完成检测逻辑（Phase A/B/C 共用）

| 信号 | 判定 | 说明 |
|---|---|---|
| z_actual ≥ depth - 2mm | **成功到底** | 正常完成 |
| fz > 碰底阈值 且 z 不再前移 2 秒 | **碰底停住** | 充电口物理深度比命令浅，属于正常 |
| fz 骤降 (>5N → <2N) + z 跳变 >3mm | **找到入口** | 从螺旋搜索切换到微振推进 |
| t > timeout | **超时失败** | 上报给状态机，由上层决定重试 |

### 参数来源

所有数值来自 Phase 1-3 烟雾测试验证后的实际值。如果烟雾测试发现需要调整（比如 damping 太大/太小、servo_p 周期不稳定），在这一步一并修正。

---

## Phase 5: 状态机集成

**前置**：Phase 4 的 force_insert / force_retract / force_hold 单独测试通过

**目标**：实现 `docs/internal/force_control_test_plan.md` 里定义的 4 状态机，通过 Modbus 寄存器与 Master (Jetson) 通信

**文件**：新建 `scripts/force_control_node.py`（独立进程，或集成进现有 master）

### Modbus 寄存器（已在设计文档定义）

| 地址 | 方向 | 含义 |
|---|---|---|
| 2002 | Master→Force | 0=idle, 1=insert, 2=hold, 3=retract |
| 2003 | Force→Master | 0=inserting, 1=insert_ok, 2=insert_fail, 3=retracting, 4=retract_ok, 5=retract_fail, 6=holding, 7=hold_error, 8=idle |

### 状态流转伪代码

```python
while True:
    cmd = read_modbus(2002)

    if cmd == 1:  # INSERT
        write_modbus(2003, 0)  # inserting
        ok, depth, force = robot.force_insert(depth_mm=100, ...)
        write_modbus(2003, 1 if ok else 2)

    elif cmd == 2:  # HOLD
        write_modbus(2003, 6)  # holding
        robot.force_hold(timeout_s=600)
        # 异常时 write_modbus(2003, 7)

    elif cmd == 3:  # RETRACT
        write_modbus(2003, 3)  # retracting
        ok = robot.force_retract(depth_mm=100, ...)
        write_modbus(2003, 4 if ok else 5)

    else:  # IDLE
        write_modbus(2003, 8)

    time.sleep(0.05)
```

### 已有可复用的代码

- Modbus 驱动：`robovision/robot/modbus.py` + `third_party/robot_driver/`
- JAKA 机器人封装：`robovision/robot/jaka.py`

---

## Phase 6: 全流程联调

**前置**：Phase 5 状态机可独立运行

**目标**：视觉 → 预插入 → 力控插入 → 充电保持 → 拔出，完整跑通

### 联调流程

```
1. Master 发 vision_cmd=1 → 视觉对准充电口（ArUco 检测）→ 返回 aligned
2. Master 发 force_cmd=1  → 力控插入 → 返回 insert_ok/fail
   ├─ 如果 fail → Master 发 force_cmd=3 拔出 → 重新 vision_cmd=1
   └─ 最多重试 3 次
3. Master 发 charger_cmd=1 → 充电桩送电
4. Master 发 force_cmd=2  → 保持模式（补偿车体晃动）
5. 充电完成 → Master 发 force_cmd=3 → 拔出
6. Master 发 charger_cmd=0 → 充电桩断电
```

### 验证清单

- [ ] 视觉 ±3mm 偏差下，螺旋搜索能在 <5 秒内找到入口
- [ ] 微振辅助下插入到底，fz 稳定在 10~15N
- [ ] hold 模式下人为推动车体 ±5mm，充电枪跟随不脱落
- [ ] 拔出顺畅，无卡住
- [ ] 全流程 3 次连续成功

---

## 每个 Phase 的文件改动清单

| Phase | 改动文件 | 说明 |
|---|---|---|
| 1 | 无（跑已有脚本） | 真机验证 |
| 2 | `scripts/force_insert_smoke.py` | 加 USE_XY_COMPLIANCE |
| 3 | `scripts/force_insert_smoke.py` | 加 Step 5 螺旋 + Step 6 微振 |
| 4 | `robovision/robot/jaka.py` | 新增 force_insert / force_retract / force_hold 方法 |
| 5 | 新建 `scripts/force_control_node.py` | 状态机 + Modbus 寄存器交互 |
| 6 | 可能微调各模块参数 | 联调 |

---

## 依赖关系 & 风险

| 风险 | 影响 Phase | 缓解方案 |
|---|---|---|
| Python 端 servo_p 8ms 周期不稳定 | 3, 4 | 用 servo_speed_foresight 加大滤波窗口；或改 C++ 做底层周期控制，Python 只管高层决策 |
| jkrc tuple 字段顺序与猜测不一致 | 1 → 全部 | Phase 1 Step 3 专门 set+get 探明，一次性解决 |
| 充电口倒角太小，螺旋搜索 fz 骤降不明显 | 3, 4 | 同时看 Z 位移跳变作为辅助判据；降低搜索速度提高灵敏度 |
| 力传感器噪声大，阈值难设 | 3, 4 | Phase 1 Step 1 先采集静态噪声基线；用滑动均值滤波 |
| hold 模式下长时间柔顺导致位姿累积漂移 | 5, 6 | 每 N 秒读一次位姿，偏移过大则上报异常 |

---

## 软限位参数参考

| 场景 | ft_constant (目标力) | soft_limit (报警阈值) | 关系 |
|---|---|---|---|
| 充电枪插入 | 10~15N | 30N | soft_limit ≈ 2× ft_constant |
| 表面打磨 | 20N | 40~50N | 同上 |
| 装配卡扣 | 30N | 60N | 同上 |

10N ≈ 1 公斤水果放手上的重力。soft_limit 30N ≈ 3 瓶矿泉水。对充电口塑料件来说是安全的。
