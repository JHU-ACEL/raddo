"""Spacecraft dynamics class. With rotation defined using a right-handed quaternion (not JPL convention)

Setup from "Differentiable Model Predictive Control on the GPU" by Emre Adabag, Marcus Greiff, John Subosits, and Thomas Lew
https://github.com/ToyotaResearchInstitute/diffmpc
"""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from .base_dynamics import Dynamics
from .quaternion_functions import S, get_rotation, q_conj, q_left, QuatMRP #,mrp_to_q, q_to_mrp

if TYPE_CHECKING:
    from typing import Any
    from jax.typing import ArrayLike


spacecraft_parameters: dict[str, Any] = {
    "num_states": 7,
    "num_controls": 3,
    "names_states": [
        "q_0", # scalar part
        "q_1",
        "q_2",
        "q_3",
        "omega_x",
        "omega_y",
        "omega_z",
    ],
    "names_controls": ["dipole_x", "dipole_y", "dipole_z"], # [A m^2]
    "quat_start": 0,
    "num_disturbances": 3, # disturbance torque [Nm] (body frame)
}

# 1U properties
spacecraft_dynamics_parameters = {
    "mass": 0.75,
    "inertia": jnp.array([0.00125, 0.0001, 0.0001, 0.0001, 0.00125, 0.0001, 0.0001, 0.0001, 0.00125]).reshape((3, 3)),
}
spacecraft_dynamics_parameters["inertia_inv"] = jnp.linalg.inv(spacecraft_dynamics_parameters["inertia"]) 

class MagnetorquerDynamics(QuatMRP, Dynamics):
    """Magnetorquer control spacecraft dynamics class."""
    def __init__(
        self,
        parameters: dict[str, Any] | None=None,
        dynamics_params: dict[str, Any] | None=None,
    ) -> None:
      """
      Initializes the class.
      Args:
          parameters:  parameters of the class.
              (str, Any) dictionary
          dynamics_parameters:  parameters for the dynamics of the class.
              (str, Any) dictionary
      """

      if parameters is None:
          parameters = deepcopy(spacecraft_parameters)
      if dynamics_params is None:
          dynamics_params = deepcopy(spacecraft_dynamics_parameters)
    
      super().__init__(parameters, dynamics_params)
      
    def state_dot(
        self,
        state: jax.Array,
        control: jax.Array,
        t: ArrayLike,
        external_param: jax.Array | None,
        disturbance_force: jax.Array) -> jax.Array:
        """
        Computes the time derivative of the state of the system.

        Returns x_dot = f(x, u) where f describes the dynamics of the system.

        Args:
            state: state of the system (see names_states)
                (_num_states, ) array
            control: control input applied to the system (see names_controls)
                (_num_controls, ) array
            params: parameters of the state_dot function of the dynamics.
                (str, Any) dictionary

        Returns:
            state_dot: time derivative of the state
                (_num_states, ) array
        """
        inertia = self.dynamics_params["inertia"]
        inertia_inverse = self.dynamics_params["inertia_inv"]

        # Get b-field (planet-centered inertial coordinate frame)
        # Learned model is applied in LearningApplicator, this makes it so these dynamics
        # with and without learning (for true dynamics propagation)
        b_pci = external_param 
      
        # Extract states
        q = jnp.array(state[0:4]) 
        w = jnp.array(state[4:7]) # [rad/s]
        dipole = control[0:3] # [A m^2] magnetic dipoles are in body frame
      
        # Magnetorquer torque
        b_body = get_rotation(q_conj(q)) @ b_pci # using q_conj goes from pci to body
        tau = jnp.cross(dipole, b_body)*1e-9 + disturbance_force # convert nT to T, A*m^2 * T results in Nm

        # Calculate angular velocities and accelerations
        # Conventions/formulation from "Planning with Attitude" - Jackson et. al.
        q_dot = 0.5 * q_left(q) @ jnp.concatenate((jnp.array([0.0]), w))
        w_dot = inertia_inverse @ (tau - S(w)@ inertia@w) # cross product a x b = a_skew_symmetric @ b
      
        state_dot = jnp.concatenate((q_dot, w_dot))
        return state_dot

    def torque_to_dipole(self, state: jax.Array, external_param: jax.Array, tau: jax.Array) -> jax.Array:
      """
      Dipole [A m^2] whose torque m x b equals the part of tau [Nm] perpendicular to the magnetic field
      (the most a magnetorquer can produce). external_param is the field in PCI coordinates [nT].
      """
      q = state[0:4]
      b_body = get_rotation(q_conj(q)) @ external_param # using q_conj goes from pci to body
      return 1e9 * jnp.cross(b_body, tau) / (b_body @ b_body + 1e-12) # 1e9 converts nT to T

    def quaternion_projection(self, state: jax.Array) -> jax.Array:
      quat_start = self.params["quat_start"]
      q = state[quat_start:quat_start+4]
      return state.at[quat_start:quat_start+4].set(q / jnp.linalg.norm(q))