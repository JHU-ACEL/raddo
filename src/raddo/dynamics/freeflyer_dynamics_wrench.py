"""Freeflyer dynamics on a granite air-bearing table, body wrench as controls.

Controls are u = [F_x, F_y, F_z, tau_x, tau_y, tau_z] in body FRD [N, Nm], matching PX4's
VehicleThrustSetpoint (xyz) and VehicleTorqueSetpoint (xyz) once normalized by the actuator limits.
With dynamics_params["planar"] = True only F_x, F_y and tau_z act on the vehicle.

Frames (match PX4): world NED (z down into the table), body FRD. q rotates body -> world.
With dynamics_params["planar"] = False the model is a full 6-DOF rigid body. Gravity is cancelled
by the air bearings.

Mass and inertia are the JHU ACEL freeflyer's.
"""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import jax.numpy as jnp

from .base_dynamics import Dynamics
from .quaternion_functions import S, QuatMRP, get_rotation, q_left

if TYPE_CHECKING:
    from typing import Any

    import jax
    from jax.typing import ArrayLike


freeflyer_wrench_parameters: dict[str, Any] = {
    "num_states": 13,
    "num_controls": 6,
    "names_states": [
        "x", "y", "z",        # position, NED [m]
        "v_x", "v_y", "v_z",  # velocity, NED [m/s]
        "q_0", "q_1", "q_2", "q_3",  # quaternion (scalar first), body FRD -> world NED
        "w_x", "w_y", "w_z",  # angular velocity, body FRD [rad/s]
    ],
    "names_controls": ["F_x", "F_y", "F_z", "tau_x", "tau_y", "tau_z"], # body FRD [N, Nm]
    "quat_start": 6,
    "num_disturbances": 6, # disturbance force [N] (world NED), then torque [Nm] (body FRD)
}
freeflyer_wrench_dynamics_parameters: dict[str, Any] = {
    "planar": True,
    "mass": 2.21, # [kg]
    "inertia": jnp.array([[0.018, 0.0001, 0.0001],
                          [0.0001, 0.018, 0.0001],
                          [0.0001, 0.0001, 0.0037]]), # [kg m^2], body FRD
}


class FreeflyerWrenchDynamics(QuatMRP, Dynamics):
    """
    Freeflyer with a body-frame wrench [F; tau] as controls.

    Planar motion is enforced with P_lin (keeps world x, y) and an inertia inverse restricted to body z
    (the constraint torques of the air bearing absorb the x, y components).
    """

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        dynamics_params: dict[str, Any] | None = None,
    ) -> None:
        if parameters is None:
            parameters = deepcopy(freeflyer_wrench_parameters)
        dynamics_params = dict(freeflyer_wrench_dynamics_parameters if dynamics_params is None else dynamics_params)
        if dynamics_params["planar"]:
            P_ang = jnp.diag(jnp.array([0.0, 0.0, 1.0]))
            dynamics_params["P_lin"] = jnp.diag(jnp.array([1.0, 1.0, 0.0]))
            dynamics_params["inertia_inv"] = jnp.linalg.pinv(P_ang @ dynamics_params["inertia"] @ P_ang)
        else:
            dynamics_params["P_lin"] = jnp.eye(3)
            dynamics_params["inertia_inv"] = jnp.linalg.inv(dynamics_params["inertia"])
        super().__init__(parameters, dynamics_params)

    def state_dot(
        self,
        state: jax.Array,
        control: jax.Array,
        t: ArrayLike,
        external_param: jax.Array | None,
        disturbance_force: jax.Array,
    ) -> jax.Array:
        """
        Computes the time derivative of the state of the system.

        Args:
            state: (13,) see names_states
            control: (6,) body FRD wrench [F_x, F_y, F_z, tau_x, tau_y, tau_z] [N, Nm]
            t: unused
            external_param: unused
            disturbance_force: (6,) force [N] (world NED), then torque [Nm] (body FRD)

        Returns:
            state_dot: (13,) time derivative of the state
        """
        m = self.dynamics_params["mass"]
        inertia = self.dynamics_params["inertia"]
        inertia_inv = self.dynamics_params["inertia_inv"]
        P_lin = self.dynamics_params["P_lin"]

        v = state[3:6]
        q = state[6:10]
        w = state[10:13]
        f_world = get_rotation(q) @ control[0:3] + disturbance_force[0:3]
        tau = control[3:6] + disturbance_force[3:6]

        p_dot = P_lin @ v
        v_dot = P_lin @ f_world / m
        q_dot = 0.5 * q_left(q) @ jnp.concatenate((jnp.array([0.0]), w))
        w_dot = inertia_inv @ (tau - S(w) @ inertia @ w) # cross product a x b = a_skew_symmetric @ b
        return jnp.concatenate((p_dot, v_dot, q_dot, w_dot))

    def quaternion_projection(self, state: jax.Array) -> jax.Array:
      quat_start = self.params["quat_start"]
      q = state[quat_start:quat_start+4]
      return state.at[quat_start:quat_start+4].set(q / jnp.linalg.norm(q))
