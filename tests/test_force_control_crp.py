from third_party.force_control_crp import RobotController


def test_force_control_module_imports():
    assert RobotController is not None


def test_force_control_controller_exposes_attach_api():
    ctrl = RobotController()
    assert hasattr(ctrl, "attach_crp_robot")
