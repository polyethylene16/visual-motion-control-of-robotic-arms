# Force Control 4.3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `scripts/oneshot_move_jaka_insert_v4.3.py` and a reusable `third_party/force_control_crp` module that preserves `e/d/s` behavior while eliminating duplicate robot connect/power/disconnect logic.

**Architecture:** Copy the legacy force-control native sources into a dedicated third-party module, refactor the native entrypoints so robot lifecycle is externally owned, wrap the new shared library in Python, and switch only the new `v4.3` script to use that wrapper. `v4.2` and `scripts/bin` remain unchanged.

**Tech Stack:** Python, ctypes, C/C++, CRP SDK, existing `crobotsdk` / `CRobot` integration, Makefile or equivalent native build script.

---

### Task 1: Scaffold the new third-party module

**Files:**
- Create: `third_party/force_control_crp/README.md`
- Create: `third_party/force_control_crp/__init__.py`
- Create: `third_party/force_control_crp/controller.py`
- Create: `third_party/force_control_crp/Makefile`
- Create: `third_party/force_control_crp/src/`

- [ ] **Step 1: Create the package skeleton**

Use `apply_patch` to add the package files and placeholders.

- [ ] **Step 2: Document copied-source provenance**

In `README.md`, record that sources are derived from `scripts/bin/it_robotposTEST8.cpp`, `ForceControl.c`, `IdentifyCommon.c`, and `OnLineFit.c`, and that the legacy originals remain untouched.

- [ ] **Step 3: Add a minimal Python package entrypoint**

Expose the new controller from `__init__.py`.

- [ ] **Step 4: Add a build script**

Create a `Makefile` with explicit source list, include paths, output `.so` path, and a `clean` target.

- [ ] **Step 5: Commit**

```bash
git add third_party/force_control_crp docs/superpowers/specs/2026-05-22-force-control-4-3-design.md docs/superpowers/plans/2026-05-22-force-control-4-3.md
git commit -m "docs: add force control 4.3 design and module scaffold"
```

### Task 2: Copy legacy native sources into the new module

**Files:**
- Create: `third_party/force_control_crp/src/it_robotposTEST8.cpp`
- Create: `third_party/force_control_crp/src/ForceControl.c`
- Create: `third_party/force_control_crp/src/ForceControl.h`
- Create: `third_party/force_control_crp/src/IdentifyCommon.c`
- Create: `third_party/force_control_crp/src/IdentifyCommon.h`
- Create: `third_party/force_control_crp/src/OnLineFit.c`
- Create: `third_party/force_control_crp/src/OnLineFit.h`
- Optional create/copy: helper headers or binaries the native code requires

- [ ] **Step 1: Copy the source files without editing behavior yet**

Use shell copy commands so the new module starts from the exact legacy implementation.

- [ ] **Step 2: Run a diff against originals**

Run:

```bash
diff -u scripts/bin/it_robotposTEST8.cpp third_party/force_control_crp/src/it_robotposTEST8.cpp
```

Expected: no differences immediately after copy.

- [ ] **Step 3: Commit**

```bash
git add third_party/force_control_crp/src
git commit -m "refactor: copy legacy force control sources into third_party"
```

### Task 3: Refactor native robot lifecycle ownership

**Files:**
- Modify: `third_party/force_control_crp/src/it_robotposTEST8.cpp`
- Modify: `third_party/force_control_crp/README.md`

- [ ] **Step 1: Identify every native lifecycle call**

Locate and mark all uses of:
- `connect`
- `disconnect`
- `servoPowerOn`
- `servoPowerOff`
- hard-coded IP / NIC configuration

- [ ] **Step 2: Introduce explicit module init state**

Add native init/cleanup helpers that prepare force-control runtime state without opening or closing the robot session.

- [ ] **Step 3: Remove duplicate lifecycle calls from public entrypoints**

Refactor `PowerOn_PPmode`, `Forcecontrol_ChargeIn`, `ForceControl_Poseadjust`, and `Forcecontrol_ChargeOut` so they operate on externally owned services and no longer call connect/power/disconnect themselves.

- [ ] **Step 4: Parameterize hardware config**

Replace hard-coded controller IP and NIC with configurable values passed in from the wrapper.

- [ ] **Step 5: Preserve state handoff from prepare to charge-in**

Verify globals or module state initialized in the old `PowerOn_PPmode` still exist where `ChargeIn` expects them.

- [ ] **Step 6: Re-scan the native file**

Run:

```bash
rg -n "connect\\(|disconnect\\(|servoPowerOn|servoPowerOff|192\\.168\\.|eth[0-9]" third_party/force_control_crp/src/it_robotposTEST8.cpp
```

Expected: no lifecycle calls remain in public force-control entrypoints; only documented bridge/setup references remain if truly required.

- [ ] **Step 7: Commit**

```bash
git add third_party/force_control_crp/src/it_robotposTEST8.cpp third_party/force_control_crp/README.md
git commit -m "refactor: externalize robot lifecycle from force control"
```

### Task 4: Add Python wrapper for the new native library

**Files:**
- Modify: `third_party/force_control_crp/controller.py`
- Modify: `third_party/force_control_crp/__init__.py`

- [ ] **Step 1: Write the failing import smoke test**

Create a test file if a suitable location exists, for example:

```python
from third_party.force_control_crp import ForceControlController

def test_force_control_module_imports():
    assert ForceControlController is not None
```

- [ ] **Step 2: Run the smoke test and confirm failure if wrapper is incomplete**

Run:

```bash
pytest tests/test_force_control_crp.py -v
```

- [ ] **Step 3: Implement the wrapper**

The wrapper must:
- load the new `.so`
- bind required exported functions
- accept caller-owned robot/config context
- expose legacy-style methods for `e/d/s`

- [ ] **Step 4: Add guardrails**

Raise clear errors when the controller is used without required session/config setup.

- [ ] **Step 5: Re-run the smoke test**

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add third_party/force_control_crp/__init__.py third_party/force_control_crp/controller.py tests/test_force_control_crp.py
git commit -m "feat: add python wrapper for third-party force control"
```

### Task 5: Create `scripts/oneshot_move_jaka_insert_v4.3.py`

**Files:**
- Create: `scripts/oneshot_move_jaka_insert_v4.3.py`

- [ ] **Step 1: Copy `v4.2` to `v4.3`**

Start from an exact copy so non-force behavior remains unchanged.

- [ ] **Step 2: Replace only the force-control import path**

Switch from `scripts/bin/robot_forcecontrolV3.py` to the new third-party wrapper.

- [ ] **Step 3: Inject shared robot ownership**

Pass the already connected robot/session/config into the new controller initialization path.

- [ ] **Step 4: Keep key behavior identical**

Verify the key handlers still dispatch:
- `e` -> prepare + charge-in
- `d` -> pose-adjust
- `s` -> charge-out

- [ ] **Step 5: Re-scan the new script**

Run:

```bash
rg -n "robot_forcecontrolV3|librobotcontrol\\.so|scripts/bin" scripts/oneshot_move_jaka_insert_v4.3.py
```

Expected: no dependency on legacy `scripts/bin` force-control loader remains.

- [ ] **Step 6: Commit**

```bash
git add scripts/oneshot_move_jaka_insert_v4.3.py
git commit -m "feat: add oneshot_move_jaka_insert_v4.3"
```

### Task 6: Build and verify the new native library

**Files:**
- Modify as needed: `third_party/force_control_crp/Makefile`
- Build output: `third_party/force_control_crp/libforcecontrol_crp.so` or equivalent

- [ ] **Step 1: Build the native library**

Run:

```bash
make -C third_party/force_control_crp
```

Expected: build succeeds and outputs the new `.so`.

- [ ] **Step 2: Inspect exports**

Run:

```bash
nm -D --defined-only third_party/force_control_crp/libforcecontrol_crp.so | rg "PowerOn_PPmode|Forcecontrol_ChargeIn|ForceControl_Poseadjust|Forcecontrol_ChargeOut|GetForcecontrolState"
```

Expected: required symbols are present.

- [ ] **Step 3: Check native library dependencies**

Run:

```bash
ldd third_party/force_control_crp/libforcecontrol_crp.so
```

Expected: all dependencies resolve.

- [ ] **Step 4: Commit**

```bash
git add third_party/force_control_crp/Makefile third_party/force_control_crp/libforcecontrol_crp.so
git commit -m "build: add third-party force control shared library"
```

### Task 7: Verification and regression scan

**Files:**
- Verify: `scripts/oneshot_move_jaka_insert_v4.3.py`
- Verify: `third_party/force_control_crp/*`

- [ ] **Step 1: Run targeted import verification**

Run:

```bash
python - <<'PY'
from third_party.force_control_crp import ForceControlController
print("import-ok", ForceControlController.__name__)
PY
```

Expected: prints `import-ok`.

- [ ] **Step 2: Confirm no duplicate lifecycle calls remain in new module**

Run:

```bash
rg -n "servoPowerOn|servoPowerOff|disconnect\\(|connect\\(" third_party/force_control_crp
```

Expected: no caller-hidden lifecycle management remains in public force-control paths.

- [ ] **Step 3: Compare key behavior wiring between `v4.2` and `v4.3`**

Run:

```bash
rg -n "elif key == ord\\('(e|d|s)'\\)|run_power_on_ppmode|run_forcecontrol_charge_in|run_forcecontrol_pose_adjust|run_forcecontrol_charge_out" scripts/oneshot_move_jaka_insert_v4.2.py scripts/oneshot_move_jaka_insert_v4.3.py
```

Expected: the same operator flow exists in both files.

- [ ] **Step 4: Record unresolved runtime dependencies**

If hardware-only verification cannot run in this environment, document:
- sensor binary path assumptions
- controller/network assumptions
- any required manual on-robot validation

- [ ] **Step 5: Final commit**

```bash
git add docs third_party/force_control_crp scripts/oneshot_move_jaka_insert_v4.3.py tests/test_force_control_crp.py
git commit -m "feat: integrate shared-session force control for v4.3"
```
