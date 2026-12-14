from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp

from .base_controller import Controller

if TYPE_CHECKING:
    from raddo.dynamics.base_dynamics import Dynamics
    from raddo.utils.propagate import TrajectoryGenerator


class TVLQRController(Controller):
  """
  Time-varying LQR for tracking a nominal plan.

  update_param computes the gain sequence along a plan (called once per plan); __call__ applies the gain
  for the current step and returns the sequence advanced by one step, so cntrl_param[0] always matches
  nominal_traj[0].
  """
  propagator: TrajectoryGenerator
  dynamics: Dynamics
  cntrl_param_init: jax.Array   # placeholder; the gains are built by update_param

  # Parameters
  Q: jax.Array
  Qf: jax.Array
  R: jax.Array
  control_limits: jax.Array

  nx: int = eqx.field(static=True)
  nu: int = eqx.field(static=True)

  def __init__(
      self,
      propagator: TrajectoryGenerator,
      Q: jax.Array,
      Qf: jax.Array,
      R: jax.Array,
      control_limits: jax.Array,
  ) -> None:
    self.propagator = propagator
    self.dynamics = self.propagator.dynamics
    self.Q = Q
    self.Qf = Qf
    self.R = R
    self.control_limits = control_limits

    nx = self.dynamics.num_states
    nu = self.dynamics.num_controls

    # Check if attitude Jacobian is square (whether using mrp's or not)
    if not self.dynamics.E(jnp.ones(nx)).shape[0] == self.dynamics.E(jnp.ones(nx)).shape[1]:
      nx = self.dynamics.num_states - 1

    object.__setattr__(self, "nx", nx)
    object.__setattr__(self, "nu", nu)
    self.cntrl_param_init = jnp.zeros((1, nu, nx))

  @eqx.filter_jit
  def update_param(
      self,
      nominal_traj: jax.Array,
      nominal_cntrl: jax.Array,
      external_dynamics_params: jax.Array,
      cntrl_param: jax.Array,
  ) -> jax.Array:
    """
    Gains along the nominal plan from the backward Riccati recursion.

    Returns:
        K: (H, nu, nx), K[k] is the gain for step k of the plan
    """
    dt = self.propagator.dt
    A, B = self.dynamics.linearize_and_discretize(nominal_traj, nominal_cntrl, external_dynamics_params, dt)
    R = self.R + 1e-8 * jnp.eye(self.nu) # to avoid singular matrix

    def backward_pass(
        S_next: jax.Array,
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
      A_k, B_k = inputs
      K_k = jnp.linalg.solve(R + B_k.T @ S_next @ B_k, B_k.T @ S_next @ A_k)
      S_k = self.Q + A_k.T @ S_next @ A_k - A_k.T @ S_next @ B_k @ K_k
      return S_k, K_k

    # Run from the end of the plan backwards, then flip so K[0] is the first step
    _, K_backwards = jax.lax.scan(backward_pass, init=self.Qf, xs=(A[::-1], B[::-1]))
    return K_backwards[::-1]

  @eqx.filter_jit
  def __call__(
      self,
      x0: jax.Array,
      x_goal: jax.Array,
      key: jax.Array,
      external_dynamics_params: jax.Array,
      nominal_traj: jax.Array,
      nominal_cntrl: jax.Array,
      cntrl_param: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    """
    Tracks the nominal plan with the precomputed gain for the current step.

    Returns:
        u: control for the current step (nu,)
        K: gain sequence advanced one step (H, nu, nx)
    """
    K = cntrl_param
    dx = self.dynamics.get_error_coords(x0, nominal_traj[0])
    u = nominal_cntrl[0] - K[0] @ dx
    u = jnp.clip(u, self.control_limits[:, 0], self.control_limits[:, 1])

    K_next = jnp.concatenate([K[1:], K[-1:]], axis=0)
    return u, K_next
