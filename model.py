"""
Optimal Control from Scratch: From Value Iteration to LQR on an Inverted Pendulum

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - pendulum_step
import numpy as np

def pendulum_step(state, u):
    """Perform one Euler integration step of the inverted pendulum.

    Args:
        state: Array-like pendulum state (theta, omega), with shape (2,)
               or a batch of states with shape (N, 2).
        u: Scalar torque or an array of torques with shape (N,)
           when processing a batch.

    Returns:
        A new float NumPy array containing the next state(s),
        with the same shape as the input state.
    """

    # Convert the input state into a floating-point NumPy array.
    state = np.asarray(state, dtype=float)

    # Extract the current angle and angular velocity.
    theta = state[..., 0]
    omega = state[..., 1]

    # Calculate angular acceleration using the given dynamics.
    alpha = (
        (GRAVITY / LENGTH) * np.sin(theta)
        + (np.asarray(u, dtype=float) - FRICTION * omega)
        / (MASS * LENGTH**2)
    )

    # Perform Euler integration using the old state values.
    theta_next = theta + DT * omega
    omega_next = omega + DT * alpha

    # Combine the updated state variables into a new array.
    next_state = np.stack((theta_next, omega_next), axis=-1)

    return next_state

# Step 2 - discretize
def discretize(states, n_theta, n_omega, omega_max):
    """Convert continuous pendulum states into discrete grid-cell indices.

    The angle is divided into n_theta equal bins over
    [-THETA_FAIL, THETA_FAIL], and the angular velocity is divided
    into n_omega equal bins over [-omega_max, omega_max].

    States outside the angle range are assigned to a single
    additional fallen-state index.

    Args:
        states: Array-like of shape (2,) for a single state or
                (N, 2) for a batch of states. Each row contains
                (theta, omega).
        n_theta: Number of angle bins.
        n_omega: Number of angular velocity bins.
        omega_max: Maximum absolute angular velocity.

    Returns:
        Python int for a single state, or an integer NumPy array
        of shape (N,) for a batch of states.
    """

    # Convert the input into a floating-point NumPy array.
    states = np.asarray(states, dtype=float)

    # Identify whether the input represents a single state or a batch.
    single_state = states.ndim == 1

    # Convert a single state into a one-row batch for consistent processing.
    if single_state:
        if states.shape != (2,):
            raise ValueError("A single state must have shape (2,).")
        states = states[np.newaxis, :]

    elif states.ndim != 2 or states.shape[1] != 2:
        raise ValueError("States must have shape (2,) or (N, 2).")

    # Validate the grid configuration.
    if n_theta <= 0 or n_omega <= 0:
        raise ValueError("The number of bins must be positive.")

    if omega_max <= 0:
        raise ValueError("omega_max must be positive.")

    # Extract the angle and angular velocity.
    theta = states[:, 0]
    omega = states[:, 1]

    # Identify states that have fallen beyond the angle threshold.
    fallen = np.abs(theta) > THETA_FAIL

    # Generate equally spaced boundaries for the angle and velocity bins.
    theta_edges = np.linspace(-THETA_FAIL, THETA_FAIL, n_theta + 1)
    omega_edges = np.linspace(-omega_max, omega_max, n_omega + 1)

    # Assign each angle to its corresponding bin.
    # side="right" ensures that an exact boundary belongs to the upper bin.
    i_theta = np.searchsorted(theta_edges, theta, side="right") - 1

    # Assign each angular velocity to its corresponding bin.
    i_omega = np.searchsorted(omega_edges, omega, side="right") - 1

    # Clip indices to the valid range.
    # This also handles theta = THETA_FAIL and velocities outside
    # the specified velocity range.
    i_theta = np.clip(i_theta, 0, n_theta - 1)
    i_omega = np.clip(i_omega, 0, n_omega - 1)

    # Combine the two-dimensional grid coordinates into one index.
    cell_indices = i_theta * n_omega + i_omega

    # Assign the additional index to every fallen state.
    fallen_index = n_theta * n_omega
    cell_indices[fallen] = fallen_index

    # Return a Python integer for a single state.
    if single_state:
        return int(cell_indices[0])

    # Return an integer NumPy array for a batch of states.
    return cell_indices.astype(int)

