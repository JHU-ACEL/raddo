"""Freeflyer dynamics on a granite air-bearing table (ATMOS-style 8-thruster layout), thrusters as controls.

Frames (match PX4): world NED (z down into the table), body FRD. q rotates body -> world.
With dynamics_params["planar"] = True the motion is restricted to the table (x, y, yaw);
with False the model is a full 6-DOF rigid body. Gravity is cancelled by the air bearings.

Thruster geometry from the DISCOWER PX4 fork (airframe 70000_spacecraft_2d); thruster i is
ActuatorMotors.control[i]. Mass, inertia, thruster positions and thrust are the JHU ACEL freeflyer's.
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


freeflyer_thrust_parameters: dict[str, Any] = {
    "num_states": 13,
    "num_controls": 8,
    "names_states": [
        "x", "y", "z",        # position, NED [m]
        "v_x", "v_y", "v_z",  # velocity, NED [m/s]
        "q_0", "q_1", "q_2", "q_3",  # quaternion (scalar first), body FRD -> world NED
        "w_x", "w_y", "w_z",  # angular velocity, body FRD [rad/s]
    ],
    "names_controls": [f"u_{i}" for i in range(8)], # normalized thruster commands (0..1), index == ActuatorMotors.control[i]
    "quat_start": 6,
    "num_disturbances": 6, # disturbance force [N] (world NED), then torque [Nm] (body FRD)
}
freeflyer_thrust_dynamics_parameters: dict[str, Any] = {
    "planar": True,
    "mass": 2.21, # [kg]
    "inertia": jnp.array([[0.018, 0.0001, 0.0001],
                          [0.0001, 0.018, 0.0001],
                          [0.0001, 0.0001, 0.0037]]), # [kg m^2], body FRD
    "thrust_max": 7e-2, # [N] per thruster at command 1.0
    # thruster positions [m] and unit force directions, body FRD (arm length 0.029 m)
    "thrust_positions": 0.029 * jnp.array([
        [-1.0, -1.0, 0.0],  # 0: rear-left,   +x, +tau_z
        [ 1.0, -1.0, 0.0],  # 1: front-left,  -x, -tau_z
        [-1.0,  1.0, 0.0],  # 2: rear-right,  +x, -tau_z
        [ 1.0,  1.0, 0.0],  # 3: front-right, -x, +tau_z
        [ 1.0, -1.0, 0.0],  # 4: front-left,  +y, +tau_z
        [ 1.0,  1.0, 0.0],  # 5: front-right, -y, -tau_z
        [-1.0, -1.0, 0.0],  # 6: rear-left,   +y, -tau_z
        [-1.0,  1.0, 0.0],  # 7: rear-right,  -y, +tau_z
    ]),
    "thrust_directions": jnp.array([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
    ]),
}


class FreeflyerThrustDynamics(QuatMRP, Dynamics):
    """
    Freeflyer with the 8 normalized thruster commands (0..1) as controls.

    Planar motion is enforced with P_lin (keeps world x, y) and an inertia inverse restricted to body z
    (the constraint torques of the air bearing absorb the x, y components).
    """

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        dynamics_params: dict[str, Any] | None = None,
    ) -> None:
        if parameters is None:
            parameters = deepcopy(freeflyer_thrust_parameters)
        dynamics_params = dict(freeflyer_thrust_dynamics_parameters if dynamics_params is None else dynamics_params)
        # body wrench per newton of thrust: f_body = B_force @ thrust, tau_body = B_tau @ thrust (tau = r x f)
        dynamics_params["B_force"] = dynamics_params["thrust_directions"].T
        dynamics_params["B_tau"] = jnp.cross(dynamics_params["thrust_positions"], dynamics_params["thrust_directions"]).T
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
            control: (8,) normalized thruster commands in [0, 1]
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
        thrust = self.dynamics_params["thrust_max"] * control # [N]
        f_world = get_rotation(q) @ (self.dynamics_params["B_force"] @ thrust) + disturbance_force[0:3]
        tau = self.dynamics_params["B_tau"] @ thrust + disturbance_force[3:6]

        p_dot = P_lin @ v
        v_dot = P_lin @ f_world / m
        q_dot = 0.5 * q_left(q) @ jnp.concatenate((jnp.array([0.0]), w))
        w_dot = inertia_inv @ (tau - S(w) @ inertia @ w) # cross product a x b = a_skew_symmetric @ b
        return jnp.concatenate((p_dot, v_dot, q_dot, w_dot))

    def quaternion_projection(self, state: jax.Array) -> jax.Array:
      quat_start = self.params["quat_start"]
      q = state[quat_start:quat_start+4]
      return state.at[quat_start:quat_start+4].set(q / jnp.linalg.norm(q))
