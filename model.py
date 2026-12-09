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

