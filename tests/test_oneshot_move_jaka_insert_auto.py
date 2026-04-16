import os
import tempfile
import threading
import unittest

import yaml

from scripts import oneshot_move_jaka_insert_auto as script


class OneShotMoveJakaInsertAutoConfigTest(unittest.TestCase):
    def test_parse_args_accepts_auto_flow_options(self):
        args = script.parse_args([
            "--auto",
            "--auto-config",
            "config/auto_charge.yaml",
            "--align-success-mm",
            "0.8",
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
            "--no-robot",
        ])

        self.assertTrue(args.auto)
        self.assertEqual("config/auto_charge.yaml", args.auto_config)
        self.assertEqual(0.8, args.align_success_mm)
        self.assertEqual(4, args.align_max_attempts)
        self.assertEqual(0.4, args.align_settle_s)
        self.assertEqual(5, args.align_stable_samples)
        self.assertEqual(0.5, args.align_stable_spread_mm)
        self.assertEqual(5.5, args.force_insert_wait_s)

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
