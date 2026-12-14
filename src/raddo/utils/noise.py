from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jax.typing import ArrayLike


class NoiseModel(eqx.Module):
    """
    Noise sources used when propagating trajectories. Every standard deviation is a scalar or a
    vector of the indicated size, and 0 turns that source off.

    Attributes:
        control_std: (nu,) actuator noise, the plant receives u + w_u
        disturbance_std: (num_disturbances,) disturbance passed to Dynamics.state_dot as disturbance_force
            (its meaning is defined by each dynamics class, e.g. torque [Nm] for spacecraft)
        process_std: (n_err,) state noise intensity per sqrt(second), added after each step in error
            coordinates (Dynamics.get_true_coords) so quaternions stay on the unit sphere
        measurement_std: (n_err,) noise on the state passed to controllers, in error coordinates;
            the plant always propagates the true state

    Control and disturbance noise are sampled once per time step and held constant over the step.
    n_err is the size of Dynamics.get_error_coords (num_states - 1 for states with a quaternion).
    """
    control_std: jax.Array
    disturbance_std: jax.Array
    process_std: jax.Array
    measurement_std: jax.Array

    def __init__(
        self,
        control_std: ArrayLike = 0.0,
        disturbance_std: ArrayLike = 0.0,
        process_std: ArrayLike = 0.0,
        measurement_std: ArrayLike = 0.0,
    ) -> None:
        # Stored as arrays so that changing values does not trigger recompilation (and vmap/grad work over them)
        self.control_std = jnp.asarray(control_std, dtype=float)
        self.disturbance_std = jnp.asarray(disturbance_std, dtype=float)
        self.process_std = jnp.asarray(process_std, dtype=float)
        self.measurement_std = jnp.asarray(measurement_std, dtype=float)
