# V4.3 视觉↔力控切换问题分析与修复思路

**日期**: 2026-06-15
**分支**: `codex/fix-crp-v43-motion`
**相关脚本**: `scripts/oneshot_move_jaka_insert_v4.3.py`
**结论一句话**: 力控团队反馈的「位置引导中断 / 指令轴越界 / 没有预热」**合理且有代码依据**；根因在视觉与力控**共享同一套 CRP 底层会话**的程序切换边界，修复思路可直接沿用到 V4.3 展示方案。

---

## 1. 背景：为什么会冲突

`scripts/oneshot_move_jaka_insert_v4.3.py` 与量产 ROS 集成**共用同一套底层**（`third_party/force_control_crp` + `third_party/crp_robot_sdk`），因此 ROS 集成里暴露的切换问题，V4.3 一样存在。

CRP 控制器**同一时刻只跑一个引导程序**，而视觉和力控走的是**两个不同的引导程序**：

| 路径 | 使用的引导程序 | 触发位置 |
|---|---|---|
| 视觉运动（move_l / 关节运动） | **`guidanceInst.pro`**（指令引导） | `third_party/force_control_crp/shared_crp_robot.py:73` |
| 力控插枪（ChargeIn） | **`guidancePos.pro`**（位置引导 / 10ms 实时位姿流） | `third_party/force_control_crp/src/it_robotposTEST8.cpp:2247` |

每一次「视觉 → 力控 → 视觉」切换，底层都在 `stopProgram` → 切 Manual/Playing → `startProgram` 之间**换引导程序**（`it_robotposTEST8.cpp:2224-2247`）。换程序与实时流启动这两个边界，就是三个告警的来源。

---

## 2. 三个现象的根因

这三个现象（**没有预热 / 指令轴越界 / 位置引导中断**）本质是**同一条因果链**上的不同表现。

### 2.1 指令轴越界（关节运动路径）— 已修复

**根因**：旧 `inverse_kinematics`（逆解）实现存在两个致命点：

```python
# 修复前（已废弃）
cfg = [0, 0, 0, 0]                                   # 固定构型解析逆解
joints = self.bridge_robot.model.pos2joint(target)
except Exception:
    return initial_joints or [0.0] * 6              # 失败回退到全 0 关节！
```

1. **失败回退 `[0.0]*6`**：逆解一旦异常，把 6 个关节全部指令到 0°，机器人从当前姿态猛冲向零位 → 单周期关节增量/行程远超限位 → 控制器报**指令轴越界**。
2. **固定 `cfg=[0,0,0,0]` 解析逆解**：同一目标位姿有多组解（肘上/肘下等），固定构型可能解到与当前姿态不同的分支 → 关节跳变、轨迹不连续 → 越界。
3. 隐藏因素：D-H 参数 `d_list[3]` 存在偏差（`-160.949` → `-165.124`，约 4mm），运动学模型偏移会让逆解关节角整体偏差、贴近限位时越界。

**修复（提交 `4bcda94`）**：改为**带种子的数值逆解（DLS 阻尼最小二乘）**，从 `initial_joints`（当前关节角）出发迭代，保证解落在与当前姿态同一分支 → 连续、不翻肘、不越界；并补充**默认种子回退 + 关节读取重试**，避免读不到当前关节时种子为空。同步修正 D-H `d_list`。

- 代码位置：`shared_crp_robot.py:271`（`inverse_kinematics`）、`:102`（`get_joint_pose` 重试）。
- 现状：**盖帽/关节运动路径已修，保留即可。**

### 2.2 没有预热 / 位置引导中断（力控启动）— 未修

**根因**：力控插枪走 `guidancePos.pro` 的 **10ms 实时位姿流（CSP 模式）**——启动后立即进入核心下发循环，每 10ms 从缓冲区读一个目标位姿下发（`it_robotposTEST8.cpp:2285-2340`）。

问题在于：**进入实时流之前，没有先用「当前实际位姿」灌注/保持若干周期**（指令=实际、零增量），让控制器的伺服轨迹发生器以连续状态初始化。

- 没预热 → 第一帧目标就与实际位姿有落差 → 第一个 10ms 周期是一个跳变 → 控制器判**单周期指令越界（指令轴越界）**或直接判**位置引导中断**。
- 该循环对断流敏感（`:2324` 注释「未读取到新位姿，使用上一帧数据，避免断流」），视觉↔力控切换瞬间的喂帧间隙也会触发中断。

**一句话**：没预热 = 实时位置流启动时没先用当前位姿做「保持/灌注」，第一帧就跳变 → 同时引发指令轴越界 + 位置引导中断。

### 2.3 位置引导中断（切回视觉）— 未修

**根因**：视觉侧切回来的握手判断不完整。

```python
# shared_crp_robot.py:70  _ensure_instruction_program
status = self.bridge_robot.get_program_status()
if status == ProgramStatus.Stop:    start_program("guidanceInst.pro")
elif status == ProgramStatus.Pause: resume_program("guidanceInst.pro")
# Running 分支：什么都不做  ← 问题在这（只看状态、不看是哪个程序）
while not motion.is_ready(MotionType.Instruction): ...
```

它**只判程序状态、不校验是哪个程序**。如果力控异常退出、把 `guidancePos.pro` 留在 `Running`，视觉这边一看「Running，没事」，直接往下发指令运动——等于把**指令运动发进了位置引导的上下文** → 位置引导中断。

对比：项目里更健壮的**带程序名校验**握手已存在于 `robovision/robot/crp.py::_ensure_instruction_program_ready`（`:291-294`，Running 时必须确认程序名等于 `guidanceInst.pro` 才放行），但 V4.3 实际使用的 `shared_crp_robot.py` 适配器**未移植**这套逻辑。

---

## 3. 修复方案

| 现象 | 根因 | 现状 | 修复 |
|---|---|---|---|
| 指令轴越界（关节路径） | 逆解回退全 0 + 固定构型 + D-H 偏差 | 已修（`4bcda94` seeded IK） | 保留 |
| 没有预热 / 位置引导中断 | CSP 流启动无当前位姿灌注；切换无静止过渡 | 未修 | Fix C |
| 位置引导中断（切回视觉） | 握手不校验程序名 | 未修 | Fix A / Fix B |

### Fix A — 视觉侧带程序名校验的握手（最高优先，纯 Python）

`shared_crp_robot.py::_ensure_instruction_program`：Running 时增加 `getProgramPath`/程序名判断；若当前程序 ≠ `guidanceInst.pro`，执行 `stopProgram` → **等机器人真正静止**（`is_moving()==False`）→ `startProgram("guidanceInst.pro")` → 等 `motion.is_ready(Instruction)`。直接对齐 `robovision/robot/crp.py:276-304`。

### Fix B — 模式切换四步闭环 + 退出兜底

- 任何模式切换统一「**停 → 等静止 → 起新程序 → 等就绪**」再发首条指令，视觉/力控两侧对称。
- 力控入口前确保视觉指令运动已完结（`4bcda94` 的 `_wait_for_motion_complete` 已帮一半）。
- `controller.py::_call`（`:81`）增加异常/失败兜底：力控中途失败时确保把控制器恢复回 `guidanceInst.pro`，不要把 `guidancePos.pro` 留在 Running。

### Fix C — 位置引导预热段（native 侧，需重编）

`it_robotposTEST8.cpp` 在 `startProgram("guidancePos.pro")` 进核心循环前，增加**预热/保持段**：用 `pose_read_thread` 读到的当前实际位姿作为目标，零增量持续喂若干个 10ms 周期，待轨迹发生器稳定后再切到真实插枪目标流。需重编 `libforcecontrol_crp.so`（`make -C third_party/force_control_crp`）。

---

## 4. 诚实的边界（需力控团队确认）

- **Fix A / Fix B** 有明确代码依据，可直接落地。
- **Fix C（预热）** 是从 10ms CSP 循环结构**推断**的——逻辑自洽，但「位置引导中断」的确切告警语义在**控制器固件侧**，代码里看不到。
- **请力控团队提供**：该次报警的**控制器报警码** + 位置引导启动后**起始几帧的指令位姿 vs 实际位姿日志**，用于比对验证。并确认 ROS 侧是否已用「启动位置引导先保持当前位姿 N 帧」解决——若是，Fix C 即为同一思路移植到 V4.3。

---

## 5. 验证计划

1. **静态**：Fix A 后扩展 `tests/test_shared_crp_robot.py`，覆盖「当前程序为 guidancePos.pro 且 Running → 自动 stop 并切回 guidanceInst.pro」。
2. **真机**：低速跑「视觉 → 力控插枪 → 拔枪 → 视觉」完整往返多次，确认不再报位置引导中断 / 指令轴越界；力控中途强制失败后，下一次视觉运动仍能正常起 `guidanceInst.pro`。
3. **日志比对**：抓控制器日志，比对位置引导启动起始帧的指令/实际位姿落差，验证 Fix C 预热生效。
4. 关闭 `third_party/force_control_crp/README.md:237` 标注的「控制器当前程序状态与 guidanceInst.pro / guidancePos.pro 现场一致性」待办。
