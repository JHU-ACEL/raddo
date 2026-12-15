from __future__ import annotations

from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom

from raddo.utils.noise import NoiseModel

from .base_controller import Controller
from .obstacles import Obstacle, check_obstacles, trajectory_violation

if TYPE_CHECKING:
    from raddo.dynamics.base_dynamics import Dynamics
    from raddo.utils.propagate import TrajectoryGenerator


class MPPIController(Controller):
  propagator: TrajectoryGenerator
  dynamics: Dynamics
  
  # Parameters
  Q: jax.Array
  Qf: jax.Array
  R: jax.Array
  control_limits: jax.Array
  
  # Hyperparameters (Static) (ints and floats default to static)
  num_samples: int
  num_iter: int
  horizon: int
  kappa: float
  rollout_noise: NoiseModel
  sample_std: jax.Array
  warm_start: bool
  obstacles: tuple[Obstacle, ...] | None
  obstacle_weight: float

  # Useful for working with dynamics
  quat_start: int
  nx: int
  nu: int

  def __init__(
      self,
      propagator: TrajectoryGenerator,
      Q: jax.Array,
      Qf: jax.Array,
      R: jax.Array,
      control_limits: jax.Array,
      num_samples: int,
      num_iter: int,
      horizon: int,
      kappa: float,
      rollout_noise: NoiseModel | None = None,
      sample_std: jax.Array = None, # defaults to being scaled my control limits
      warm_start: bool = True,
      obstacles: Obstacle | tuple[Obstacle, ...] | None = None,
      obstacle_weight: float = 1e3,
  ) -> None:
    object.__setattr__(self, "propagator", propagator)
    object.__setattr__(self, "dynamics", self.propagator.dynamics)
    object.__setattr__(self, "Q", (Q + Q.T)/2) # ensure symmetric
    object.__setattr__(self, "Qf", (Qf + Qf.T)/2)
    object.__setattr__(self, "R", (R+R.T)/2)
    object.__setattr__(self, "num_samples", num_samples)
    object.__setattr__(self, "num_iter", num_iter)
    object.__setattr__(self, "horizon", horizon)
    object.__setattr__(self, "kappa", kappa)
    object.__setattr__(self, "nu", self.dynamics.num_controls)
    object.__setattr__(self, "warm_start", warm_start)
    object.__setattr__(self, "control_limits", control_limits)
    object.__setattr__(self, "obstacles", check_obstacles(obstacles))
    object.__setattr__(self, "obstacle_weight", obstacle_weight)

    object.__setattr__(self, "rollout_noise", rollout_noise if rollout_noise is not None else NoiseModel())
    if sample_std is None:   # default to 10% of the control range
      sample_std = jnp.abs(control_limits[:, 1] - control_limits[:, 0]) / 10.0
    object.__setattr__(self, "sample_std", jnp.asarray(sample_std))

    nx = self.dynamics.num_states
    quat_start = self.dynamics.params.get("quat_start")

    # Check if attitude Jacobian is square (whether using mrp's or not)
    if not self.dynamics.E(jnp.ones(nx)).shape[0] == self.dynamics.E(jnp.ones(nx)).shape[1]:
      nx = self.dynamics.num_states - 1

    object.__setattr__(self, "nx", nx)

    object.__setattr__(self, "quat_start", quat_start)
    
  def compute_cost(
      self,
      states: jax.Array,
      controls: jax.Array,
      target_state: jax.Array,
  ) -> jax.Array:
    """Computes the total quadratic cost for a trajectory and control sequence, including terminal cost,
        plus obstacle_weight * (sum of obstacle penetration depths) * dt if obstacles are given.
        Inputs:
        states: Sequence of states, shape (T+1, nx)
        controls: Sequence of controls, shape (T, nu)
        Outputs:
        cost: Scalar total cost (float)
    """
    # Terminal cost
    final_error = self.dynamics.get_error_coords(states[-1,:], target_state)
    J_terminal = 0.5 * final_error.T @ self.Qf @ final_error

    # Stage cost
    def stage_step_cost(x_k: jax.Array, u_k: jax.Array) -> jax.Array:
      error = self.dynamics.get_error_coords(x_k, target_state) 
      return (0.5 * error.T @ self.Q @ error + 0.5 * u_k.T @ self.R @ u_k)*self.propagator.dt
        
    J_stage = jax.vmap(stage_step_cost)(states[:-1], controls)
    J = J_terminal + jnp.sum(J_stage)

    if self.obstacles is not None:
      g = trajectory_violation(self.obstacles, states, self.propagator.dt)
      J = J + self.obstacle_weight * jnp.sum(jnp.maximum(g, 0.0)) * self.propagator.dt

    return J
    
  @eqx.filter_jit
  def __call__(
      self,
      x0: jax.Array,
      x_goal: jax.Array,
      key: jax.Array,
      external_dynamics_params: jax.Array,
      nominal_traj: jax.Array | None=None,
      nominal_cntrl: jax.Array | None=None,
  ) -> tuple[jax.Array, jax.Array]:
    """
    MPPI algorithm.
    Returns:
        nominal state trajectory: (T+1, nx)
        nominal control trajectory: (T, nu)
    """
    # Initialize nominal control sequence
    if self.warm_start and nominal_cntrl is not None:
      u_nominal = jnp.clip(nominal_cntrl, self.control_limits[:,0], self.control_limits[:, 1])
    else:
      u_nominal = jnp.zeros((self.horizon, self.nu))
    
    # Optimization Loop
    def scan_step(
        carry: tuple[jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        u_nom, key = carry
        
        # Split key for noise generation
        key, noise_key, traj_key = jrandom.split(key, 3)
        
        # Generate noise: (num_samples, T, nu)
        perturbations = jrandom.normal(noise_key, shape=(self.num_samples, self.horizon, self.nu)) * self.sample_std
        
        # Create perturbed control sequences
        u_candidates = u_nom + perturbations # u_nom broadcasted across num_samples dimension
        
        # Clip controls
        u_candidates = jnp.clip(u_candidates, self.control_limits[:, 0], self.control_limits[:, 1])

        # Rollout batch of trajectories from different u_candidates
        states_batch, _ = self.propagator._generate_trajectory_batch_seq(
                                initial_states = x0,
                                target_states = x_goal,
                                key = traj_key,
                                batch_size = self.num_samples,
                                noise = self.rollout_noise,
                                num_steps = self.horizon,
                                external_dynamics_params = external_dynamics_params,
                                control_sequence = u_candidates)
        
        # Compute costs (vmap over the batch dimension)
        costs = jax.vmap(self.compute_cost, in_axes=(0, 0, None))(
            states_batch, u_candidates, x_goal)

        # Compute weights
        min_cost = jnp.min(costs)
        exp_costs = jnp.exp(-1.0 / self.kappa * (costs - min_cost))
        denom = jnp.sum(exp_costs) + 1e-10 
        weights = exp_costs / denom
        
        # Update nominal control: weighted sum of candidates
        # weights: (K,), u_candidates: (K, T, nu) -> sum over K -> (T, nu)
        u_update = jnp.sum(weights[:, None, None] * u_candidates, axis=0)
        
        u_new = jnp.clip(u_update, self.control_limits[:, 0], self.control_limits[:, 1])

        return (u_new, key), None

    # Run optimization
    init_carry = (u_nominal, key)
    (final_u_nominal, final_key), _ = jax.lax.scan(scan_step, init_carry, length=self.num_iter)

    best_states, best_controls = self.propagator._generate_trajectory_seq(
                                initial_state = x0,
                                target_state = x_goal,
                                key = final_key,
                                noise = NoiseModel(),
                                num_steps = self.horizon,
                                external_dynamics_params = external_dynamics_params,
                                control_sequence = final_u_nominal)

    return best_states, best_controls
