from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx

if TYPE_CHECKING:
    import jax


class Controller(eqx.Module):
  def __call__(
      self,
      state: jax.Array,
      target: jax.Array,
      key: jax.Array,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    raise NotImplementedError("Must define a controller if no control sequence is given")

  def update_param(
      self,
      nominal_traj: jax.Array,
      nominal_cntrl: jax.Array,
      external_dynamics_params: jax.Array,
      cntrl_param: jax.Array,
  ) -> jax.Array:
    """
    Called whenever the nominal plan changes (initial plan and each high-level replan).
    Returns the controller parameter to use along the new plan. Default: unchanged.
    """
    return cntrl_param