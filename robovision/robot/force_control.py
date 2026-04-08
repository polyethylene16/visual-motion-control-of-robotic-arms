"""
Helpers for JAKA force-control SDK calls.
"""

AXIS_FX = 0
AXIS_FY = 1
AXIS_FZ = 2
AXIS_MX = 3
AXIS_MY = 4
AXIS_MZ = 5


def ft_ctrl_config_args(axis, opt, damping, rebound, target_force, normal_track):
    """Build the integer-only positional args expected by jkrc.set_ft_ctrl_config."""
    return (
        int(axis),
        int(opt),
        int(round(damping)),
        int(round(rebound)),
        int(round(target_force)),
        int(round(normal_track)),
    )


def apply_ft_ctrl_config(robot, axis, opt, damping, rebound, target_force, normal_track):
    """Call set_ft_ctrl_config with the JAKA Python binding's 6 positional integer args."""
    return robot.set_ft_ctrl_config(
        *ft_ctrl_config_args(axis, opt, damping, rebound, target_force, normal_track)
    )


def prepare_force_control(robot, frame=1):
    """Reset FT mode/alarm state before zeroing and enabling force control."""
    robot.set_ft_ctrl_mode(0)
    robot.clear_error()
    robot.set_torque_sensor_mode(1)
    robot.set_ft_ctrl_frame(int(frame))
    return robot.zero_end_sensor()
