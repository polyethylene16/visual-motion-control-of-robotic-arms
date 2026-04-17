import os
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import yaml

from scripts import oneshot_move_jaka_insert_auto as script


class OneShotMoveJakaInsertAutoConfigTest(unittest.TestCase):
    def test_default_auto_config_uses_current_v3_key_6_and_7_return_joints(self):
        cfg = script.load_auto_flow_config(
            "config/auto_charge.yaml", fallback_take_retract_mm=300.0)

        self.assertEqual(
            [6.938, -67.507, 83.516, 140.491, 86.041, -90.24],
            cfg.return_pre_joint,
        )
        self.assertEqual(
            [6.364, -77.978, 58.77, 126.224, 86.605, -90.345],
            cfg.return_final_joint,
        )

    def test_default_auto_config_uses_current_v3_insert_distances(self):
        cfg = script.load_auto_flow_config(
            "config/auto_charge.yaml", fallback_take_retract_mm=300.0)

        self.assertEqual(95.0, cfg.charge_insert_mm)
        self.assertEqual(353.0, cfg.gun_pickup_insert_mm)
        self.assertEqual(353.0, cfg.gun_pickup_retract_mm)

    def test_parse_args_defaults_match_current_v3_insert_distances(self):
        args = script.parse_args([])

        self.assertEqual(9.5, args.insert_cm_insert)
        self.assertEqual(35.2, args.insert_cm_take)
        self.assertEqual(0.0, args.force_insert_active_wait_s)
        self.assertEqual(2.0, args.force_insert_wait_s)
        self.assertEqual(2.0, args.force_retract_wait_s)
        self.assertEqual(1.0, args.return_joint_safety_wait_s)

    def test_parse_args_accepts_auto_flow_options(self):
        args = script.parse_args([
            "--auto",
            "--auto-config",
            "config/auto_charge.yaml",
            "--align-success-mm",
            "0.8",
            "--align-min-attempts",
            "4",
            "--align-max-attempts",
            "4",
            "--align-settle-s",
            "0.4",
            "--align-stable-samples",
            "5",
            "--align-stable-spread-mm",
            "0.5",
            "--force-insert-wait-s",
            "5.5",
            "--force-insert-done-timeout-s",
            "21",
            "--force-retract-wait-s",
            "7.5",
            "--force-retract-done-timeout-s",
            "20",
            "--manual-step",
            "--step-key",
            "m",
            "--no-robot",
        ])

        self.assertTrue(args.auto)
        self.assertEqual("config/auto_charge.yaml", args.auto_config)
        self.assertEqual(0.8, args.align_success_mm)
        self.assertEqual(4, args.align_min_attempts)
        self.assertEqual(4, args.align_max_attempts)
        self.assertEqual(0.4, args.align_settle_s)
        self.assertEqual(5, args.align_stable_samples)
        self.assertEqual(0.5, args.align_stable_spread_mm)
        self.assertEqual(5.5, args.force_insert_wait_s)
        self.assertEqual(21.0, args.force_insert_done_timeout_s)
        self.assertEqual(7.5, args.force_retract_wait_s)
        self.assertEqual(20.0, args.force_retract_done_timeout_s)
        self.assertTrue(args.manual_step)
        self.assertEqual("m", args.step_key)

    def test_preview_is_enabled_by_default_and_can_be_disabled(self):
        self.assertTrue(script.parse_args([]).show)
        self.assertFalse(script.parse_args(["--no-show"]).show)

    def test_align_defaults_require_four_attempts_and_allow_six_total(self):
        args = script.parse_args([])

        self.assertEqual(4, args.align_min_attempts)
        self.assertEqual(6, args.align_max_attempts)
        self.assertEqual(1.0, args.align_success_mm)

    def test_alignment_success_waits_until_min_attempt_even_if_already_within_1mm(self):
        self.assertFalse(script.should_finish_alignment(3, 0.5, success_mm=1.0, min_attempts=4))
        self.assertTrue(script.should_finish_alignment(4, 0.5, success_mm=1.0, min_attempts=4))
        self.assertFalse(script.should_finish_alignment(4, 1.2, success_mm=1.0, min_attempts=4))

    def test_step_key_sets_manual_step_event(self):
        event = threading.Event()

        self.assertFalse(script.handle_step_key("x", event, "g"))
        self.assertFalse(event.is_set())
        self.assertTrue(script.handle_step_key("g", event, "g"))
        self.assertTrue(event.is_set())

    def test_wait_manual_step_consumes_existing_step_event(self):
        abort_event = threading.Event()
        step_event = threading.Event()
        step_event.set()

        self.assertTrue(script.wait_manual_step(
            step_event,
            abort_event,
            "断开磁吸",
            step_key="g",
            sleep_fn=lambda _seconds: None,
        ))
        self.assertFalse(step_event.is_set())

    def test_run_stage_waits_for_manual_step_before_action(self):
        abort_event = threading.Event()
        step_event = threading.Event()
        step_event.set()
        calls = []
        state = {}
        lock = threading.Lock()

        self.assertTrue(script.run_auto_stage(
            1,
            14,
            "测试阶段",
            lambda: calls.append("action") or True,
            abort_event,
            state,
            lock,
            manual_step=True,
            step_event=step_event,
            step_key="g",
            sleep_fn=lambda _seconds: None,
        ))

        self.assertEqual(["action"], calls)
        self.assertFalse(step_event.is_set())
        self.assertEqual("DONE", state["status"])

    def test_preview_frame_draws_marker_overlay(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        detections = {
            2: {
                "filtered_corners": np.array(
                    [[10, 10], [40, 10], [40, 40], [10, 40]], dtype=float),
            },
        }
        stage_state = {
            "status": "START",
            "index": 7,
            "total": 14,
            "name": "插枪视觉对准",
            "alignment": {
                "marker_type": "插枪",
                "aruco_norm": 0.8,
                "aruco_rot": 1.2,
                "aruco_xyz": np.array([0.1, -0.2, 0.3]),
            },
        }

        vis = script.make_preview_frame(frame, detections, stage_state, 2, 0)

        self.assertGreaterEqual(vis.shape[1], 960)
        self.assertGreaterEqual(vis.shape[0], 720)
        self.assertGreater(int(vis.sum()), 0)

    def test_preview_text_uses_ascii_labels_to_avoid_opencv_garbled_chinese(self):
        text = script.preview_stage_name("关闭磁吸并归枪退出(保持按1距离)")

        self.assertTrue(text.isascii())
        self.assertEqual("Release magnet and return retract", text)

    def test_pick_stable_alignment_context_uses_middle_error_when_spread_is_small(self):
        contexts = [
            {"aruco_norm": 1.4, "target_pose": [1]},
            {"aruco_norm": 1.1, "target_pose": [2]},
            {"aruco_norm": 1.3, "target_pose": [3]},
        ]

        chosen, spread = script.pick_stable_alignment_context(
            contexts, max_spread_mm=0.5)

        self.assertEqual([3], chosen["target_pose"])
        self.assertAlmostEqual(0.3, spread)

    def test_pick_stable_alignment_context_rejects_large_error_spread(self):
        contexts = [
            {"aruco_norm": 1.0, "target_pose": [1]},
            {"aruco_norm": 2.1, "target_pose": [2]},
            {"aruco_norm": 1.2, "target_pose": [3]},
        ]

        chosen, spread = script.pick_stable_alignment_context(
            contexts, max_spread_mm=0.5)

        self.assertIsNone(chosen)
        self.assertAlmostEqual(1.1, spread)

    def test_load_auto_flow_config_reads_pose_files_and_preserves_key_1_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            coarse_path = os.path.join(tmp, "stereo_pose.txt")
            gun_pre_path = os.path.join(tmp, "gun_pre_pose.txt")
            with open(coarse_path, "w", encoding="utf-8") as f:
                f.write("1,2,3,4,5,6\n")
            with open(gun_pre_path, "w", encoding="utf-8") as f:
                f.write("7,8,9,10,11,12\n")

            cfg_path = os.path.join(tmp, "auto_charge.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    {
                        "positions": {"gun_pre": gun_pre_path},
                        "stereo_camera": {"file_path": coarse_path},
                        "distances": {
                            "gun_pickup_insert_mm": 351.0,
                            "gun_pickup_retract_mm": 351.0,
                            "charge_insert_mm": 100.0,
                        },
                        "motion": {"move_timeout_s": 12.0},
                        "return_gun": {
                            "pre_joint": [1, 2, 3, 4, 5, 6],
                            "final_joint": [6, 5, 4, 3, 2, 1],
                        },
                    },
                    f,
                )

            cfg = script.load_auto_flow_config(cfg_path, fallback_take_retract_mm=222.0)

        self.assertEqual([7, 8, 9, 10, 11, 12], cfg.gun_pickup_pose)
        self.assertEqual([1, 2, 3, 4, 5, 6], cfg.stereo_coarse_pose)
        self.assertEqual(351.0, cfg.gun_pickup_insert_mm)
        self.assertEqual(351.0, cfg.gun_pickup_retract_mm)
        self.assertEqual(100.0, cfg.charge_insert_mm)
        self.assertEqual(12.0, cfg.move_timeout_s)
        self.assertEqual([1, 2, 3, 4, 5, 6], cfg.return_pre_joint)
        self.assertEqual([6, 5, 4, 3, 2, 1], cfg.return_final_joint)

    def test_load_auto_flow_config_falls_back_to_existing_key_1_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            coarse_path = os.path.join(tmp, "stereo_pose.txt")
            gun_pre_path = os.path.join(tmp, "gun_pre_pose.txt")
            with open(coarse_path, "w", encoding="utf-8") as f:
                f.write("1,2,3,4,5,6\n")
            with open(gun_pre_path, "w", encoding="utf-8") as f:
                f.write("7,8,9,10,11,12\n")

            cfg_path = os.path.join(tmp, "auto_charge.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    {
                        "positions": {"gun_pre": gun_pre_path},
                        "stereo_camera": {"file_path": coarse_path},
                        "distances": {"charge_insert_mm": 100.0},
                        "return_gun": {
                            "pre_joint": [1, 2, 3, 4, 5, 6],
                            "final_joint": [6, 5, 4, 3, 2, 1],
                        },
                    },
                    f,
                )

            cfg = script.load_auto_flow_config(cfg_path, fallback_take_retract_mm=351.0)

        self.assertEqual(351.0, cfg.gun_pickup_retract_mm)

    def test_load_auto_flow_config_requires_stereo_pose_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            gun_pre_path = os.path.join(tmp, "gun_pre_pose.txt")
            with open(gun_pre_path, "w", encoding="utf-8") as f:
                f.write("7,8,9,10,11,12\n")

            cfg_path = os.path.join(tmp, "auto_charge.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    {
                        "positions": {"gun_pre": gun_pre_path},
                        "stereo_camera": {"file_path": os.path.join(tmp, "missing.txt")},
                        "return_gun": {
                            "pre_joint": [1, 2, 3, 4, 5, 6],
                            "final_joint": [6, 5, 4, 3, 2, 1],
                        },
                    },
                    f,
                )

            with self.assertRaises(FileNotFoundError):
                script.load_auto_flow_config(cfg_path, fallback_take_retract_mm=351.0)

    def test_stage_log_formats_terminal_progress(self):
        self.assertEqual(
            "[AUTO][03/14] START 开启磁吸",
            script.format_stage_log(3, 14, "开启磁吸", "START"),
        )
        self.assertEqual(
            "[AUTO][03/14] DONE 开启磁吸",
            script.format_stage_log(3, 14, "开启磁吸", "DONE"),
        )

    def test_abort_checker_raises_when_abort_event_is_set(self):
        abort_event = threading.Event()
        abort_event.set()

        with self.assertRaises(script.AutoAbortError):
            script.check_abort(abort_event, "测试阶段")

    def test_sleep_with_abort_stops_before_full_duration(self):
        abort_event = threading.Event()
        calls = []

        def fake_sleep(_seconds):
            calls.append(_seconds)
            abort_event.set()

        with self.assertRaises(script.AutoAbortError):
            script.sleep_with_abort(5.0, abort_event, interval_s=0.1, sleep_fn=fake_sleep)

        self.assertEqual([0.1], calls)

    def test_wait_keba_motion_done_waits_until_motion_cycle_returns_to_idle(self):
        abort_event = threading.Event()

        class _Robot:
            def __init__(self):
                self.statuses = [0, 1, 1, 0]
                self.calls = 0

            def get_status(self):
                self.calls += 1
                return self.statuses.pop(0)

        sleeps = []
        robot = _Robot()

        self.assertTrue(script.wait_keba_motion_done(
            robot,
            abort_event,
            timeout_s=1.0,
            poll_interval_s=0.1,
            sleep_fn=sleeps.append,
        ))
        self.assertEqual(4, robot.calls)
        self.assertEqual([0.1, 0.1, 0.1], sleeps)

    def test_wait_keba_motion_done_uses_raw_keba_done_flag_when_needed(self):
        abort_event = threading.Event()

        class _Robot:
            def __init__(self):
                self.flags = [1, 0, 1]

            def get_keba_motion_done(self):
                return self.flags.pop(0)

        sleeps = []

        self.assertTrue(script.wait_keba_motion_done(
            _Robot(),
            abort_event,
            timeout_s=1.0,
            poll_interval_s=0.1,
            sleep_fn=sleeps.append,
        ))
        self.assertEqual([0.1, 0.1], sleeps)

    def test_wait_keba_motion_done_times_out_without_observing_busy_state(self):
        abort_event = threading.Event()

        class _Robot:
            def get_keba_motion_done(self):
                return 1

        with self.assertRaises(RuntimeError):
            script.wait_keba_motion_done(
                _Robot(),
                abort_event,
                timeout_s=0.0,
                poll_interval_s=0.1,
                sleep_fn=lambda _seconds: None,
            )

    def test_execute_joint_move_uses_driver_blocking_joint_move(self):
        abort_event = threading.Event()
        calls = []

        class _Robot:
            def arm_move_joint(self, joints, **kwargs):
                calls.append(("move", list(joints), kwargs))
                return True

        self.assertTrue(script.execute_joint_move_and_wait(
            _Robot(),
            [1, 2, 3, 4, 5, 6],
            "归枪预备关节点",
            abort_event,
            timeout_s=2.0,
            poll_interval_s=0.2,
            tolerance_deg=0.05,
            safety_wait_s=0.0,
            sleep_fn=lambda seconds: calls.append(("sleep", seconds)),
        ))

        self.assertEqual("move", calls[0][0])
        self.assertEqual([1, 2, 3, 4, 5, 6], calls[0][1])
        self.assertEqual(
            {
                "wait": True,
                "timeout_s": 2.0,
                "tolerance_deg": 0.05,
                "poll_interval_s": 0.2,
            },
            calls[0][2],
        )
        self.assertEqual(1, len(calls))

    def test_execute_joint_move_sleeps_before_and_after_blocking_driver_move(self):
        abort_event = threading.Event()
        calls = []

        class _Robot:
            def arm_move_joint(self, joints, **kwargs):
                calls.append(("move", list(joints)))
                return True

        def fake_safety_wait(duration, _abort_event, interval_s=0.1, sleep_fn=None):
            calls.append(("wait", duration, interval_s))

        with mock.patch.object(script, "sleep_with_abort", side_effect=fake_safety_wait):
            self.assertTrue(script.execute_joint_move_and_wait(
                _Robot(),
                [1, 2, 3, 4, 5, 6],
                "归枪预备关节点",
                abort_event,
                timeout_s=1.0,
                poll_interval_s=0.1,
                tolerance_deg=0.05,
                safety_wait_s=0.2,
                sleep_fn=lambda seconds: calls.append(("sleep", seconds)),
            ))

        self.assertEqual(
            [
                ("wait", 0.2, 0.1),
                ("move", [1, 2, 3, 4, 5, 6]),
                ("wait", 0.2, 0.1),
            ],
            calls,
        )

    def test_return_release_and_retract_disconnects_magnet_before_z_retract(self):
        calls = []

        def set_magnet(enabled):
            calls.append(("magnet", enabled))
            return True

        def retract():
            calls.append(("retract",))
            return True

        self.assertTrue(script.run_return_release_and_retract(set_magnet, retract))
        self.assertEqual([("magnet", False), ("retract",)], calls)

    def test_execute_move_and_wait_motion_done_uses_move_and_wait(self):
        abort_event = threading.Event()
        calls = []

        class _Robot:
            def move_linear(self, cart):
                calls.append(("move_linear", cart.x, cart.y, cart.z))
                return 0

            def move_and_wait(self, _cart, timeout=30.0):
                calls.append(("move_and_wait", timeout))
                return True

            def get_status(self):
                calls.append(("status",))
                return 0

        self.assertTrue(script.execute_move_and_wait_motion_done(
            _Robot(),
            [1, 2, 3, 4, 5, 6],
            abort_event,
            initial_wait_s=8.0,
            done_timeout_s=1.0,
            sleep_fn=lambda seconds: calls.append(("sleep", seconds)),
        ))

        self.assertEqual([("move_and_wait", 1.0)], calls)
        self.assertNotIn(("move_linear", 1, 2, 3), calls)

    def test_wait_force_safety_delay_waits_after_force_completion(self):
        abort_event = threading.Event()
        calls = []

        def fake_sleep_with_abort(duration, passed_abort_event, interval_s=0.1, sleep_fn=None):
            calls.append((duration, passed_abort_event, interval_s))

        with mock.patch.object(script, "sleep_with_abort", side_effect=fake_sleep_with_abort):
            self.assertTrue(script.wait_force_safety_delay(
                abort_event,
                wait_s=6.0,
                label="力控插入",
                poll_interval_s=0.2,
            ))
        self.assertEqual([(6.0, abort_event, 0.2)], calls)

    def test_execute_keba_force_mode_waits_for_force_motion_done(self):
        calls = []

        class _Robot:
            def move_force(self, mode, **kwargs):
                calls.append((mode, kwargs))
                return True

        self.assertTrue(script.execute_keba_force_mode(
            _Robot(),
            3,
            displace_target=70,
            timeout_s=2.0,
            poll_interval_s=0.2,
        ))
        self.assertEqual([
            (
                3,
                {
                    "displace_target": 70,
                    "wait": True,
                    "timeout_s": 2.0,
                    "poll_interval_s": 0.2,
                },
            )
        ], calls)

    def test_abort_key_handler_sets_event_for_q_and_escape(self):
        abort_event = threading.Event()

        self.assertTrue(script.handle_abort_key("q", abort_event))
        self.assertTrue(abort_event.is_set())

        abort_event.clear()
        self.assertTrue(script.handle_abort_key("\x1b", abort_event))
        self.assertTrue(abort_event.is_set())

        abort_event.clear()
        self.assertFalse(script.handle_abort_key("x", abort_event))
        self.assertFalse(abort_event.is_set())


if __name__ == "__main__":
    unittest.main()
