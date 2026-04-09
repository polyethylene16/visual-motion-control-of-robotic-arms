import csv
import os
import tempfile
import unittest

from scripts import force_insert_step


class _FakeRobot:
    def __init__(self, forces):
        self.pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self._forces = list(forces)
        self.linear_move_calls = []

    def get_tcp_position(self):
        return (0, list(self.pose))

    def linear_move(self, end_pos, move_mode, is_block, speed):
        self.linear_move_calls.append((list(end_pos), move_mode, is_block, speed))
        self.pose = list(end_pos)
        return (0,)

    def get_torque_sensor_data(self):
        if self._forces:
            fz = self._forces.pop(0)
        else:
            fz = 0.0
        return (0, [0.0, 0.0, fz, 0.0, 0.0, 0.0])


class ForceInsertThresholdTest(unittest.TestCase):
    def test_move_until_force_threshold_stops_when_fz_exceeds_threshold(self):
        robot = _FakeRobot([1.0, 4.0, 12.0])

        result = force_insert_step.move_until_force_threshold(
            robot,
            total_distance_mm=1.0,
            step_mm=0.2,
            speed_mmps=2.0,
            force_threshold_n=10.0,
        )

        self.assertTrue(result["stopped_on_force"])
        self.assertAlmostEqual(0.6, result["moved_mm"])
        self.assertAlmostEqual(12.0, result["last_fz_n"])
        self.assertEqual(3, len(robot.linear_move_calls))

    def test_move_until_force_threshold_stops_at_max_travel(self):
        robot = _FakeRobot([0.0, 0.0, 0.0])

        result = force_insert_step.move_until_force_threshold(
            robot,
            total_distance_mm=0.5,
            step_mm=0.2,
            speed_mmps=2.0,
            force_threshold_n=10.0,
        )

        self.assertFalse(result["stopped_on_force"])
        self.assertAlmostEqual(0.5, result["moved_mm"])
        self.assertEqual(3, len(robot.linear_move_calls))

    def test_append_log_row_creates_csv_with_expected_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "telemetry.csv")
            force_insert_step.append_log_row(
                path,
                {
                    "step_index": 1,
                    "moved_mm": 0.2,
                    "current_step_mm": 0.2,
                    "fx_n": 1.0,
                    "fy_n": 2.0,
                    "fz_n": 3.0,
                    "tx_nm": 4.0,
                    "ty_nm": 5.0,
                    "tz_nm": 6.0,
                    "tcp_x_mm": 10.0,
                    "tcp_y_mm": 20.0,
                    "tcp_z_mm": 30.0,
                    "tcp_rx_rad": 0.1,
                    "tcp_ry_rad": 0.2,
                    "tcp_rz_rad": 0.3,
                    "threshold_hit": False,
                },
            )

            with open(path, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))

        self.assertEqual(1, len(rows))
        self.assertEqual("1", rows[0]["step_index"])
        self.assertEqual("3.0", rows[0]["fz_n"])
        self.assertEqual("30.0", rows[0]["tcp_z_mm"])


if __name__ == "__main__":
    unittest.main()
