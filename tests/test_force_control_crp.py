from pathlib import Path
import importlib.util
import unittest


_ROOT = Path(__file__).resolve().parents[1]
_NATIVE_SRC = _ROOT / "third_party" / "force_control_crp" / "src" / "it_robotposTEST8.cpp"
_CONTROLLER_SRC = _ROOT / "third_party" / "force_control_crp" / "controller.py"

_controller_spec = importlib.util.spec_from_file_location("force_control_crp_controller", _CONTROLLER_SRC)
_controller_module = importlib.util.module_from_spec(_controller_spec)
assert _controller_spec.loader is not None
_controller_spec.loader.exec_module(_controller_module)
RobotController = _controller_module.RobotController


class ForceControlCrpTests(unittest.TestCase):
    def test_force_control_module_imports(self):
        self.assertIsNotNone(RobotController)

    def test_force_control_controller_exposes_attach_api(self):
        ctrl = RobotController()
        self.assertTrue(hasattr(ctrl, "attach_crp_robot"))

    def test_force_control_controller_exposes_required_methods(self):
        ctrl = RobotController()
        for method_name in (
            "run_power_on_ppmode",
            "run_forcecontrol_charge_in",
            "run_ForceControl_OpenCover",
            "run_ForceControl_CloseCover",
            "run_forcecontrol_charge_out",
            "run_ForceControl_return_the_gun",
            "run_ForceControl_get_the_gun",
        ):
            self.assertTrue(hasattr(ctrl, method_name), method_name)

    def test_native_source_uses_synced_dh_parameters(self):
        source = _NATIVE_SRC.read_text(encoding="utf-8")
        self.assertIn(
            "const double a_list[] = {0, 621.620, 559.133, 0, 0, 0};",
            source,
        )
        self.assertIn(
            "const double d_list[] = {0, 0, 0, -164.261, 119.327, 115.0};",
            source,
        )

    def test_open_cover_uses_shared_session_endpoint(self):
        source = _NATIVE_SRC.read_text(encoding="utf-8")
        open_cover_block = source.rsplit("int ForceControl_OpenCover()", 1)[1]
        for next_func in (
            "int ForceControl_CloseCover()",
            "int return_the_gun()",
            "int get_the_gun()",
            "#ifdef __cplusplus",
        ):
            if next_func in open_cover_block:
                open_cover_block = open_cover_block.split(next_func, 1)[0]
                break
        self.assertIn('const char *ip ="192.168.1.12";', open_cover_block)
        self.assertIn('const char *eth = "eth2";', open_cover_block)
        self.assertIn("ensure_robot_session(ip, true)", open_cover_block)
        self.assertIn("g_robot->stopProgram();", open_cover_block)
        self.assertIn("g_robot->setWorkMode(Crp::RM_Manual);", open_cover_block)
        self.assertIn("g_robot->setWorkMode(Crp::RM_Playing);", open_cover_block)
        self.assertIn("ForceControlFunZYX2(Forcesensor_input, pose_input, g_CFuncflagtest)", open_cover_block)
        self.assertIn('upload("data/guidanceInst.pro", "guidanceInst.pro")', open_cover_block)
        self.assertIn('ensure_servo_ready_for_program_start("ForceControl_OpenCover->guidanceInst")', open_cover_block)

    def test_native_source_includes_new_test8_force_control_functions(self):
        source = _NATIVE_SRC.read_text(encoding="utf-8")
        for function_name in (
            "ForceControl_CloseCover",
            "return_the_gun",
            "get_the_gun",
        ):
            self.assertIn(f"int {function_name}();", source)
            self.assertIn(f"int {function_name}()", source)

    def test_new_test8_functions_keep_shared_session_contract(self):
        source = _NATIVE_SRC.read_text(encoding="utf-8")
        for function_name in (
            "Forcecontrol_ChargeIn",
            "Forcecontrol_ChargeOut",
            "ForceControl_OpenCover",
            "ForceControl_CloseCover",
            "return_the_gun",
            "get_the_gun",
        ):
            block = source.rsplit(f"int {function_name}()", 1)[1]
            next_index = len(block)
            for marker in (
                "\nint Forcecontrol_",
                "\nint ForceControl_",
                "\nint return_the_gun()",
                "\nint get_the_gun()",
                "\n#ifdef __cplusplus",
            ):
                idx = block.find(marker)
                if idx > 0:
                    next_index = min(next_index, idx)
            block = block[:next_index]
            self.assertIn("ensure_robot_session(ip, true)", block, function_name)
            self.assertNotIn("g_robot->servoPowerOff();", block, function_name)
            self.assertNotIn("g_robot->disconnect();", block, function_name)


if __name__ == "__main__":
    unittest.main()
