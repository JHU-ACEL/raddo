"""Obstacles for the sampling-based controllers (CEM, MPPI).

Every obstacle set returns g(state, t) with one entry per obstacle: g <= 0 is safe and g > 0 is the
penetration depth. Subclass Obstacle to define your own shapes.
"""
from __future__ import annotations

import abc
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jax.typing import ArrayLike


class Obstacle(eqx.Module):
    """
    Base class for obstacles. Subclasses implement g.

    Contract for g(state, t):
      - state: (num_states,) state of the system, t: time along the prediction horizon [s]
      - returns a 1-D array (M,) with one value per obstacle (a scalar is treated as M = 1);
        g <= 0 is safe, g > 0 is penetration depth
      - pure JAX: no Python control flow on array values, fixed output shape

    Put anything that changes at runtime (positions, sizes) in array fields so it can be updated with
    eqx.tree_at without recompiling; mark configuration (indices, counts) with eqx.field(static=True).
    """

    @abc.abstractmethod
    def g(self, state: jax.Array, t: jax.Array) -> jax.Array:
        ...


class SphereObstacles(Obstacle):
    """
    M spheres around world-frame centers. With 2 position indices they are circles in that plane
    (infinite cylinders in 3D).

    Attributes:
        centers: (M, d) obstacle centers
        radii: (M,) obstacle radii
        margin: scalar or (M,) added to the radii (vehicle radius + safety buffer)
        pos_idx: the d state indices holding the position, e.g. (0, 1) for x, y
    """
    centers: jax.Array
    radii: jax.Array
    margin: jax.Array
    pos_idx: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, centers: ArrayLike, radii: ArrayLike, margin: ArrayLike = 0.0, pos_idx: Sequence[int] = (0, 1, 2)) -> None:
        self.centers = jnp.atleast_2d(jnp.asarray(centers, dtype=float))
        self.radii = jnp.atleast_1d(jnp.asarray(radii, dtype=float))
        self.margin = jnp.asarray(margin, dtype=float)
        self.pos_idx = tuple(pos_idx)

    def g(self, state: jax.Array, t: jax.Array) -> jax.Array:
        p = state[jnp.array(self.pos_idx)]
        return self.radii + self.margin - jnp.linalg.norm(p - self.centers, axis=1)


class BoxObstacles(Obstacle):
    """
    M axis-aligned (world-frame) boxes, using the signed distance to each box.

    Attributes:
        centers: (M, d) box centers
        half_sizes: (M, d) half of the box side lengths
        margin: scalar or (M,) inflation of every box (vehicle radius + safety buffer)
        pos_idx: the d state indices holding the position, e.g. (0, 1) for x, y
    """
    centers: jax.Array
    half_sizes: jax.Array
    margin: jax.Array
    pos_idx: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, centers: ArrayLike, half_sizes: ArrayLike, margin: ArrayLike = 0.0, pos_idx: Sequence[int] = (0, 1, 2)) -> None:
        self.centers = jnp.atleast_2d(jnp.asarray(centers, dtype=float))
        self.half_sizes = jnp.atleast_2d(jnp.asarray(half_sizes, dtype=float))
        self.margin = jnp.asarray(margin, dtype=float)
        self.pos_idx = tuple(pos_idx)

    def g(self, state: jax.Array, t: jax.Array) -> jax.Array:
        p = state[jnp.array(self.pos_idx)]
        q = jnp.abs(p - self.centers) - self.half_sizes # (M, d), > 0 outside along that axis
        signed_dist = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=1) + jnp.minimum(jnp.max(q, axis=1), 0.0)
        return self.margin - signed_dist


def check_obstacles(obstacles: Obstacle | Sequence[Obstacle] | None) -> tuple[Obstacle, ...] | None:
    """Validates the obstacles argument of a controller and returns it as a tuple (or None)."""
    if obstacles is None:
        return None
    if isinstance(obstacles, Obstacle):
        obstacles = (obstacles,)
    obstacles = tuple(obstacles)
    if not all(isinstance(o, Obstacle) for o in obstacles):
        raise TypeError("obstacles must be instances of raddo.controllers.Obstacle subclasses")
    return obstacles


def obstacle_violation(obstacles: Sequence[Obstacle], state: jax.Array, t: ArrayLike) -> jax.Array:
    """g of every obstacle at one state, concatenated: (M_total,), g <= 0 is safe."""
    return jnp.concatenate([jnp.ravel(o.g(state, t)) for o in obstacles])


def trajectory_violation(obstacles: Sequence[Obstacle], states: jax.Array, dt: float) -> jax.Array:
    """g along a trajectory (T+1, num_states) with states[k] at time k*dt: (T+1, M_total)."""
    t = jnp.arange(states.shape[0]) * dt
    return jax.vmap(lambda x, tk: obstacle_violation(obstacles, x, tk))(states, t)
