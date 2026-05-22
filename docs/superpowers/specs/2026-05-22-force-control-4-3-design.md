# Force Control 4.3 Design

**Date:** 2026-05-22

## Goal

Create `scripts/oneshot_move_jaka_insert_v4.3.py` without modifying `scripts/oneshot_move_jaka_insert_v4.2.py` or anything under `scripts/bin/`. The new script must keep the user-visible `e/d/s` key behavior identical to `v4.2`, while moving the force-control implementation into a reusable `third_party` module and eliminating duplicate robot connection / servo power management.

## Current State

`v4.2` loads `scripts/bin/robot_forcecontrolV3.py`, which loads `scripts/bin/librobotcontrol.so`.

That `.so` is built from `scripts/bin/it_robotposTEST8.cpp` plus helper C files. The current force-control code is not a pure algorithm library. It:

- Initializes CRP SDK services internally
- Connects to the robot internally
- Calls `clearError()` and `servoPowerOn()` internally
- Calls `servoPowerOff()` and `disconnect()` internally on cleanup
- Uses hard-coded controller IP and NIC names
- Depends on process-global CRP service pointers

At the same time, `v4.2` already owns a robot session through `CoverActionFlow -> CRobot`. This means the normal motion path and the force-control path each manage their own CRP session and servo lifecycle. That is the root cause of repeated connect/power/disconnect behavior.

## Constraints

- Do not modify `scripts/oneshot_move_jaka_insert_v4.2.py`
- Do not modify any existing file under `scripts/bin/`
- Preserve `e/d/s` user-facing behavior in `v4.3`
- Keep the new module reusable from other scripts later
- Avoid reverting or depending on unrelated local workspace changes

## Desired End State

Add a new module under `third_party/force_control_crp/` that:

- Contains a maintained copy of the force-control sources
- Builds a new shared library independent of `scripts/bin/librobotcontrol.so`
- Exposes Python bindings for force-control operations
- Reuses a robot session created by the caller instead of opening its own
- Does not power on/off or disconnect the robot behind the caller's back

Add `scripts/oneshot_move_jaka_insert_v4.3.py` as a copy-forward of `v4.2` that switches force-control imports to the new module and otherwise preserves operator workflow.

## Architecture

### 1. New third-party package

Create `third_party/force_control_crp/` with these responsibilities:

- `src/`: copied and adapted C/C++ sources from `scripts/bin/`
- `include/`: local headers if needed
- `lib/`: built shared library output if the project already stores binaries in-tree
- `python/` or package files: thin `ctypes` wrapper and high-level controller class
- `Makefile` or build script: reproducible local build
- `README.md`: integration notes and behavior differences from legacy `scripts/bin`

### 2. Shared robot ownership

The main design change is ownership of CRP session state.

`v4.3` remains the only place that creates and owns the robot connection through the existing Python-side flow. The force-control module must accept one of these patterns:

- A Python-level robot object / adapter with the operations it needs
- A lower-level CRP service handle created by a new bridge layer

The recommended implementation is an adapter layer on the Python side plus explicit entrypoints in the new native library for "attach to already initialized CRP services". This keeps the robot lifecycle single-owned by `v4.3`.

### 3. Compatibility surface

The Python controller exposed by the new module should keep the current call shape:

- `load()`
- `run_power_on_ppmode()`
- `run_forcecontrol_charge_in()`
- `run_forcecontrol_pose_adjust()`
- `run_forcecontrol_charge_out()`
- `get_forcecontrol_state()`

In `v4.3`, `e/d/s` should still map to:

- `e`: power-on / prepare force-control context, then charge-in
- `d`: pose adjust
- `s`: charge-out

The meaning of `run_power_on_ppmode()` changes internally. In the new module it must become a safe "prepare / validate shared session / initialize runtime state" step, not a second robot connect/power-on sequence.

## Native Refactor Strategy

The source copy in `third_party/force_control_crp/` should be refactored with minimal algorithm disturbance:

1. Keep the force-control math, motion generation, state variables, and force-sensor handling logic.
2. Remove direct robot lifecycle control from force-control entrypoints:
   - remove internal `connect()`
   - remove internal `servoPowerOn()`
   - remove internal `servoPowerOff()`
   - remove internal `disconnect()`
3. Replace hard-coded controller IP / NIC values with parameters.
4. Replace process-global one-shot initialization assumptions with explicit init / cleanup APIs for the module instance.
5. Preserve state continuity required by `PowerOn_PPmode -> ChargeIn`.

## Python Integration Strategy

`scripts/oneshot_move_jaka_insert_v4.3.py` should be derived from `v4.2` with only these intentional differences:

- import the new `third_party.force_control_crp` controller instead of `scripts/bin/robot_forcecontrolV3.py`
- instantiate the new controller with config and the already connected robot session
- keep all existing key mappings and non-force-control behavior unchanged

The new Python wrapper should encapsulate native setup details and present the same style of API as the legacy `RobotController`.

## Testing Strategy

### Static verification

- Confirm the new native library exports the expected functions
- Confirm Python can import the new module without touching `scripts/bin`
- Confirm `v4.3` references only the new force-control module

### Behavioral verification

- Dry-load the controller in Python and verify symbols bind
- Verify `e/d/s` key mapping in `v4.3` still dispatches the expected methods
- Verify no native code path in the new module calls robot connect/disconnect or servo on/off directly

### Runtime risk checks

- Verify `PowerOn_PPmode` no longer tears down caller-owned robot state
- Verify force-sensor helper binary / assets resolve from the new module location
- Verify legacy hard-coded `eth1/eth2` behavior is replaced by explicit config

## Risks

### 1. Hidden coupling inside copied C/C++ code

`ChargeIn`, `PoseAdjust`, and `ChargeOut` rely on globals seeded by `PowerOn_PPmode`. The refactor must preserve that state graph.

### 2. CRP service access boundary

The existing Python `CRobot` wrapper may not expose raw native handles needed by the copied C++ code. If so, the module will need a small native/Python bridge update instead of using the wrapper directly.

### 3. Force sensor execution path

The code shells out to `simple_test` with a relative path. Moving the module to `third_party` may break this unless the path is made explicit and configurable.

### 4. Build reproducibility

The legacy `.so` was likely built manually. The new module needs a checked-in build path or future maintenance will regress.

## Non-Goals

- Rewriting force-control behavior in pure Python
- Changing operator hotkeys or workflow
- Cleaning unrelated `scripts/bin` historical files
- Migrating `v4.2` in place

## Decision

Proceed with a copy-and-refactor into `third_party/force_control_crp/`, keep `v4.2` untouched, add `v4.3`, and make the new force-control module share the robot session owned by the caller.
