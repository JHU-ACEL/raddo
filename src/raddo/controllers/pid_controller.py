from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp

from .base_controller import Controller

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax
    from jax.typing import ArrayLike

    from raddo.dynamics.base_dynamics import Dynamics
    from raddo.utils.propagate import TrajectoryGenerator


class PIDController(Controller):
  """
  PID tracking controller in error coordinates.

      e = get_error_coords(x, nominal_traj[0])                   (n_err,)
      v = -(Kp e + Ki integral(e) + Kd de/dt)                    (n_v,)
      u = clip(nominal_cntrl[0] + allocation(x, ext_param, v))   (nu,)

  Gains are (n_v, n_err) matrices. allocation maps the PID output to a control correction
  (default: identity, so n_v = nu), e.g. MagnetorquerDynamics.torque_to_dipole for a desired torque.
  For states that include rates (e.g. velocity), rate feedback is a Kp entry on those states; Kd uses a
  finite difference of the error.

  cntrl_param = (integral of e, previous e, whether previous e is valid).
  """
  dynamics: Dynamics
  cntrl_param_init: tuple[jax.Array, jax.Array, jax.Array]
  dt: float

  # Parameters
  Kp: jax.Array
  Ki: jax.Array
  Kd: jax.Array
  integral_limit: jax.Array
  control_limits: jax.Array
  allocation: Callable[[jax.Array, jax.Array, jax.Array], jax.Array] | None

  def __init__(
      self,
      propagator: TrajectoryGenerator,
      Kp: ArrayLike,
      Ki: ArrayLike,
      Kd: ArrayLike,
      control_limits: jax.Array,
      integral_limit: ArrayLike = jnp.inf,
      allocation: Callable[[jax.Array, jax.Array, jax.Array], jax.Array] | None = None,
  ) -> None:
    self.dynamics = propagator.dynamics
    self.dt = propagator.dt
    self.Kp = jnp.asarray(Kp, dtype=float)
    self.Ki = jnp.asarray(Ki, dtype=float)
    self.Kd = jnp.asarray(Kd, dtype=float)
    self.integral_limit = jnp.asarray(integral_limit, dtype=float)
    self.control_limits = control_limits
    self.allocation = allocation

    n_err = self.Kp.shape[1]
    self.cntrl_param_init = (jnp.zeros(n_err), jnp.zeros(n_err), jnp.array(False))

  def update_param(
      self,
      nominal_traj: jax.Array,
      nominal_cntrl: jax.Array,
      external_dynamics_params: jax.Array,
      cntrl_param: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """New plan: keep the integral, drop the previous error so the change of reference isn't differentiated."""
    integral, prev_error, _ = cntrl_param
    return integral, prev_error, jnp.array(False)

  @eqx.filter_jit
  def __call__(
      self,
      x0: jax.Array,
      x_goal: jax.Array,
      key: jax.Array,
      external_dynamics_params: jax.Array,
      nominal_traj: jax.Array,
      nominal_cntrl: jax.Array,
      cntrl_param: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """
    Returns:
        u: control (nu,)
        cntrl_param: updated (integral of error, error, valid flag)
    """
    integral, prev_error, has_prev = cntrl_param
    e = self.dynamics.get_error_coords(x0, nominal_traj[0])

    de = jnp.where(has_prev, (e - prev_error) / self.dt, 0.0)
    v = -(self.Kp @ e + self.Ki @ integral + self.Kd @ de)

    du = v if self.allocation is None else self.allocation(x0, external_dynamics_params[0], v)
    u = jnp.clip(nominal_cntrl[0] + du, self.control_limits[:, 0], self.control_limits[:, 1])

    # Integral with clamping (anti-windup)
    integral = jnp.clip(integral + e * self.dt, -self.integral_limit, self.integral_limit)
    return u, (integral, e, jnp.array(True))
