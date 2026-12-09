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

# Step 3 - collect_transitions
def collect_transitions(n_episodes, max_steps, rng):
    """Collect transitions using random-torque pendulum simulations.

    Each episode starts from a randomly sampled angle and angular
    velocity. At every step, a random torque is selected and applied.

    An episode terminates when the pendulum falls or reaches max_steps.

    Args:
        n_episodes: Number of simulation episodes.
        max_steps: Maximum number of steps per episode.
        rng: NumPy random Generator used for reproducible sampling.

    Returns:
        A tuple (S, A, R, S2), containing:

            S:  Float array of shape (N, 2), states before each step.
            A:  Integer array of shape (N,), action indices.
            R:  Float array of shape (N,), rewards.
            S2: Float array of shape (N, 2), states after each step.
    """

    # Store the collected transition data.
    states = []
    actions = []
    rewards = []
    next_states = []

    # Run the requested number of episodes.
    for _ in range(n_episodes):

        # Sample the initial angle and angular velocity.
        # Keep the random draws in the specified order.
        state = np.array([
            rng.uniform(-THETA_FAIL, THETA_FAIL),
            rng.uniform(-2.0, 2.0)
        ], dtype=float)

        # Collect transitions for the current episode.
        for _ in range(max_steps):

            # Randomly select an action index.
            action_index = int(rng.integers(len(TORQUES)))

            # Retrieve the corresponding torque.
            torque = TORQUES[action_index]

            # Simulate one pendulum step.
            next_state = pendulum_step(state, torque)

            # Calculate the negative stage cost using the current state.
            reward = -stage_cost(state, torque)

            # Check whether the pendulum has fallen after this transition.
            fallen = abs(next_state[0]) > THETA_FAIL

            # Apply the additional penalty if the pendulum has fallen.
            if fallen:
                reward -= FALL_COST

            # Record the current state, action, reward and next state.
            states.append(state.copy())
            actions.append(action_index)
            rewards.append(reward)
            next_states.append(next_state.copy())

            # End the episode after recording the falling transition.
            if fallen:
                break

            # Continue the episode from the new state.
            state = next_state

    # Convert the collected data into NumPy arrays.
    # Reshape ensures that empty datasets also have the correct dimensions.
    S = np.asarray(states, dtype=float).reshape(-1, 2)
    A = np.asarray(actions, dtype=int)
    R = np.asarray(rewards, dtype=float)
    S2 = np.asarray(next_states, dtype=float).reshape(-1, 2)

    return S, A, R, S2

# Step 4 - estimate_model
def estimate_model(s_idx, a_idx, rewards, s2_idx, n_states, n_actions):
    """Estimate a finite Markov Decision Process from recorded transitions.

    Transition probabilities are estimated by counting observed
    transitions, and rewards are estimated by averaging the recorded
    rewards for each state-action pair.

    Unvisited state-action pairs are assumed to transition to the
    fallen state with probability 1 and receive a reward of -FALL_COST.

    The fallen state is absorbing and terminal, meaning every action
    from that state leads back to itself with zero reward.

    Args:
        s_idx: Integer array of shape (N,) containing current state indices.
        a_idx: Integer array of shape (N,) containing action indices.
        rewards: Float array of shape (N,) containing observed rewards.
        s2_idx: Integer array of shape (N,) containing next-state indices.
        n_states: Total number of states, including the fallen state.
        n_actions: Number of available actions.

    Returns:
        P: Transition probability array of shape
           (n_states, n_actions, n_states).

        R: Average reward array of shape
           (n_states, n_actions).
    """

    # Convert inputs into NumPy arrays with appropriate data types.
    s_idx = np.asarray(s_idx, dtype=int)
    a_idx = np.asarray(a_idx, dtype=int)
    rewards = np.asarray(rewards, dtype=float)
    s2_idx = np.asarray(s2_idx, dtype=int)

    # Identify the last state as the fallen (terminal) state.
    fallen_state = n_states - 1

    # Initialize transition probabilities.
    # Every state-action pair initially leads to the fallen state.
    P = np.zeros((n_states, n_actions, n_states), dtype=float)
    P[:, :, fallen_state] = 1.0

    # Initialize rewards.
    # Unvisited state-action pairs receive the falling penalty.
    R = np.full((n_states, n_actions), -FALL_COST, dtype=float)

    # Initialize visit counts, accumulated rewards, and transition counts.
    visit_counts = np.zeros((n_states, n_actions), dtype=int)

    reward_sums = np.zeros((n_states, n_actions), dtype=float)

    transition_counts = np.zeros(
        (n_states, n_actions, n_states),
        dtype=float
    )

    # Ignore all recorded transitions originating from the fallen state.
    # The fallen state must remain terminal regardless of the observed data.
    valid = s_idx != fallen_state

    s_valid = s_idx[valid]
    a_valid = a_idx[valid]
    r_valid = rewards[valid]
    s2_valid = s2_idx[valid]

    # Count visits to each state-action pair.
    np.add.at(
        visit_counts,
        (s_valid, a_valid),
        1
    )

    # Accumulate rewards for each state-action pair.
    np.add.at(
        reward_sums,
        (s_valid, a_valid),
        r_valid
    )

    # Count transitions from each current state-action pair
    # to the corresponding next state.
    np.add.at(
        transition_counts,
        (s_valid, a_valid, s2_valid),
        1
    )

    # Identify state-action pairs that have been visited.
    visited = visit_counts > 0

    # Estimate transition probabilities from observed frequencies.
    # Replace the default falling transition for visited pairs.
    P[visited] = (
        transition_counts[visited]
        / visit_counts[visited][:, np.newaxis]
    )

    # Calculate average rewards for visited state-action pairs.
    R[visited] = (
        reward_sums[visited]
        / visit_counts[visited]
    )

    # Enforce the absorbing terminal-state condition.
    # Every action from the fallen state returns to the fallen state.
    P[fallen_state, :, :] = 0.0
    P[fallen_state, :, fallen_state] = 1.0

    # The fallen state always has zero reward.
    R[fallen_state, :] = 0.0

    return P, R

# Step 5 - value_iteration
def value_iteration(P, R, gamma, tol=1e-6):
    """Solve a finite MDP using synchronous value iteration.

    Starting with V = 0, repeatedly apply the Bellman optimality
    update until the largest absolute change in a sweep is below tol.

    All states are updated using the values from the previous sweep.

    Args:
        P: Transition probability array of shape
           (n_states, n_actions, n_states).
        R: Expected reward array of shape (n_states, n_actions).
        gamma: Discount factor satisfying 0 <= gamma < 1.
        tol: Convergence tolerance for the maximum absolute
             change in state values.

    Returns:
        V: Optimal value array of shape (n_states,).
        policy: Integer array of shape (n_states,), containing the
                greedy action for each state. Ties are resolved
                by selecting the lowest action index.
    """

    # Convert inputs into floating-point NumPy arrays.
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)

    # Determine the number of states.
    n_states = R.shape[0]

    # Initialize the value function to zero for every state.
    V = np.zeros(n_states, dtype=float)

    # Perform synchronous value iteration.
    while True:

        # Calculate action values using the previous value function.
        # Q[s, a] = R[s, a] + gamma * sum(P[s, a, s2] * V[s2])
        Q = R + gamma * np.sum(
            P * V[np.newaxis, np.newaxis, :],
            axis=2
        )

        # Update every state using the maximum action value.
        V_new = np.max(Q, axis=1)

        # Measure the largest absolute change during this sweep.
        delta = np.max(np.abs(V_new - V))

        # Replace the old value function with the new one.
        V = V_new

        # Stop when the convergence tolerance is satisfied.
        if delta < tol:
            break

    # Recalculate action values using the final converged values.
    Q = R + gamma * np.sum(
        P * V[np.newaxis, np.newaxis, :],
        axis=2
    )

    # Extract the greedy policy.
    # np.argmax selects the lowest action index when values are tied.
    policy = np.argmax(Q, axis=1).astype(int)

    return V, policy

# Step 6 - run_policy
def run_policy(policy, s0, max_steps):
    """Evaluate a controller by running it in the pendulum simulator.

    The controller receives the current state and time step and
    returns the torque to apply.

    The simulation terminates when the pendulum falls or when
    max_steps torque applications have been completed.

    Args:
        policy: Callable policy(state, t) returning a scalar torque.
        s0: Initial pendulum state, an array-like object of shape (2,).
        max_steps: Maximum number of simulation steps.

    Returns:
        steps: Python integer representing the number of torques applied.
        cost: Python float representing the accumulated stage cost.
    """

    # Create a floating-point copy of the initial state.
    # This ensures that the original s0 is never modified.
    state = np.array(s0, dtype=float, copy=True)

    # Initialize the total accumulated cost and step counter.
    total_cost = 0.0
    steps = 0

    # Run the controller for at most max_steps iterations.
    for t in range(max_steps):

        # Stop if the pendulum has already fallen.
        if abs(state[0]) > THETA_FAIL:
            break

        # Obtain the torque from the controller.
        # Pass a copy to prevent accidental modification of the state.
        u = float(policy(state.copy(), t))

        # Accumulate the stage cost using the state before the step.
        total_cost += stage_cost(state, u)

        # Advance the pendulum by one simulation step.
        state = pendulum_step(state, u)

        # Count the torque application, including the step that
        # causes the pendulum to fall.
        steps += 1

    # Return the number of applied torques and the total cost.
    return int(steps), float(total_cost)

# Step 7 - value_features
def value_features(states):
    """Generate feature vectors for the fitted value function.

    Each pendulum state (theta, omega) is represented by four features:
        (1, theta^2, theta * omega, omega^2).

    Args:
        states: Array-like of shape (N, 2), containing
                (theta, omega) for each state.
                A single state can also be provided with shape (2,).

    Returns:
        Float NumPy array of shape (N, 4), containing one
        feature vector per state.

        A single input state returns an array of shape (1, 4).
    """

    # Convert the input into a floating-point NumPy array.
    states = np.asarray(states, dtype=float)

    # Handle a single state by converting it into a batch of one.
    if states.ndim == 1:
        if states.shape != (2,):
            raise ValueError("A single state must have shape (2,).")

        states = states[np.newaxis, :]

    # Validate the shape of the batch.
    elif states.ndim != 2 or states.shape[1] != 2:
        raise ValueError("States must have shape (2,) or (N, 2).")

    # Extract the angle and angular velocity.
    theta = states[:, 0]
    omega = states[:, 1]

    # Construct the four features in the required order.
    features = np.column_stack((
        np.ones(len(states)),
        theta ** 2,
        theta * omega,
        omega ** 2
    ))

    return features

# Step 8 - lookahead_q
def lookahead_q(states, w, gamma):
    """Calculate one-step Bellman action values for continuous pendulum states.

    For each state and available torque, calculate the negative stage
    cost plus either the discounted value of the next state or the
    falling penalty if the next state has fallen.

    Args:
        states: Array-like of shape (N, 2), containing pendulum states
                (theta, omega). A single state of shape (2,) is also
                accepted and treated as a batch of one.
        w: Weight vector of shape (4,) for the linear value function.
        gamma: Discount factor applied to the estimated next-state value.

    Returns:
        Q: Float NumPy array of shape (N, len(TORQUES)), containing
           the action value for every state and available torque.
    """

    # Convert the inputs into floating-point NumPy arrays.
    states = np.asarray(states, dtype=float)
    w = np.asarray(w, dtype=float)

    # Treat a single state as a batch containing one state.
    if states.ndim == 1:
        if states.shape != (2,):
            raise ValueError("A single state must have shape (2,).")

        states = states[np.newaxis, :]

    elif states.ndim != 2 or states.shape[1] != 2:
        raise ValueError("States must have shape (N, 2).")

    # Initialize the action-value matrix.
    n_samples = states.shape[0]
    n_actions = len(TORQUES)

    Q = np.zeros((n_samples, n_actions), dtype=float)

    # Evaluate every state under every available torque.
    for i, state in enumerate(states):

        for a, torque in enumerate(TORQUES):

            # Simulate one step using the selected torque.
            next_state = pendulum_step(state, torque)

            # Calculate the negative stage cost using the current state.
            immediate_reward = -stage_cost(state, torque)

            # Check whether the resulting next state has fallen.
            fallen = abs(next_state[0]) > THETA_FAIL

            if fallen:
                # A fallen next state receives the falling penalty
                # and contributes no future value.
                continuation_value = -FALL_COST

            else:
                # Estimate the next-state value using the feature representation.
                next_features = value_features(next_state)

                # Calculate the discounted continuation value.
                continuation_value = gamma * float(next_features[0] @ w)

            # Combine the immediate reward and continuation value.
            Q[i, a] = immediate_reward + continuation_value

    return Q

# Step 9 - fitted_value_iteration
def fitted_value_iteration(states, gamma, n_iters):
    """Learn value-function weights using fitted value iteration.

    The continuous-state value function is approximated as:

        V(s) = value_features(s) @ w

    Each iteration performs a Bellman backup to generate target
    values, followed by least-squares regression to update the
    weight vector.

    Args:
        states: Float array of shape (N, 2), containing sampled
                pendulum states. None of the states has fallen.
        gamma: Discount factor.
        n_iters: Number of fitted value iteration iterations.

    Returns:
        w: Float NumPy array of shape (4,), containing the
           learned value-function weights.
    """

    # Convert the sampled states into a floating-point NumPy array.
    states = np.asarray(states, dtype=float)

    # Calculate the feature matrix once.
    # Each row represents the features of one sampled state.
    Phi = value_features(states)

    # Initialize the value-function weights to zero.
    w = np.zeros(4, dtype=float)

    # Repeat Bellman backup and least-squares fitting.
    for _ in range(n_iters):

        # Calculate action values for all sampled states
        # using the current value-function weights.
        Q = lookahead_q(states, w, gamma)

        # Create Bellman targets by selecting the best action
        # value for each sampled state.
        y = np.max(Q, axis=1)

        # Update the weights using least-squares regression.
        # This minimizes ||Phi @ w - y||^2.
        w = np.linalg.lstsq(Phi, y, rcond=None)[0]

    return w

# Step 10 - linearize
def linearize(f, s0, u0, eps=1e-5):
    """Calculate the Jacobian matrices of a dynamics function using
    central finite differences.

    The dynamics function is approximated around the operating point
    (s0, u0) as a linear system:

        s_next ≈ f(s0, u0) + A (s - s0) + B (u - u0)

    Args:
        f: Dynamics function f(state, u) returning the next state.
        s0: Operating-point state, an array-like object of shape (n,).
        u0: Operating-point control input, a scalar.
        eps: Small perturbation used for central finite differences.

    Returns:
        A: State Jacobian of shape (n, n).
        B: Control-input Jacobian of shape (n, 1).
    """

    # Convert the operating-point state into a floating-point array.
    # Copy it to ensure that the original input is never modified.
    s0 = np.array(s0, dtype=float, copy=True)

    # Convert the operating-point control input into a scalar.
    u0 = float(u0)

    # Determine the state dimension.
    n = s0.size

    # Initialize the Jacobian matrices.
    A = np.zeros((n, n), dtype=float)
    B = np.zeros((n, 1), dtype=float)

    # Calculate the Jacobian with respect to the state.
    # Perturb each state component independently.
    for j in range(n):

        # Create positively and negatively perturbed states.
        s_plus = s0.copy()
        s_minus = s0.copy()

        s_plus[j] += eps
        s_minus[j] -= eps

        # Evaluate the dynamics at both perturbed states.
        f_plus = np.asarray(f(s_plus, u0), dtype=float)
        f_minus = np.asarray(f(s_minus, u0), dtype=float)

        # Calculate the central finite difference for column j.
        A[:, j] = (f_plus - f_minus) / (2.0 * eps)

    # Calculate the Jacobian with respect to the control input.
    # Evaluate the dynamics at positively and negatively perturbed inputs.
    f_u_plus = np.asarray(f(s0.copy(), u0 + eps), dtype=float)
    f_u_minus = np.asarray(f(s0.copy(), u0 - eps), dtype=float)

    # Calculate the control-input derivative.
    B[:, 0] = (f_u_plus - f_u_minus) / (2.0 * eps)

    return A, B

# Step 11 - lqr_gains
def lqr_gains(A, B, Q, R, Q_final, horizon):
    """Calculate finite-horizon LQR feedback gains using the
    backward Riccati recursion.

    The linear system is described by:

        x[t+1] = A @ x[t] + B @ u[t]

    The objective is to minimize the quadratic cost:

        sum(x[t].T @ Q @ x[t] + u[t].T @ R @ u[t])
        + x[T].T @ Q_final @ x[T]

    The optimal control law is:

        u[t] = -K[t] @ x[t]

    Args:
        A: State transition matrix of shape (n, n).
        B: Control input matrix of shape (n, m).
        Q: State cost matrix of shape (n, n).
        R: Control cost matrix of shape (m, m).
        Q_final: Terminal cost matrix of shape (n, n).
        horizon: Number of control steps.

    Returns:
        K: Feedback gain array of shape (horizon, m, n).
        P: Cost-to-go array of shape (horizon + 1, n, n).
    """

    # Convert all input matrices into floating-point NumPy arrays.
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    Q_final = np.asarray(Q_final, dtype=float)

    # Determine the dimensions of the state and control spaces.
    n = A.shape[0]
    m = B.shape[1]

    # Initialize the feedback gain matrices.
    K = np.zeros((horizon, m, n), dtype=float)

    # Initialize the cost-to-go matrices.
    P = np.zeros((horizon + 1, n, n), dtype=float)

    # Set the terminal cost matrix.
    P[horizon] = Q_final

    # Perform the backward Riccati recursion.
    for t in range(horizon - 1, -1, -1):

        # Retrieve the cost-to-go matrix from the next time step.
        P_next = P[t + 1]

        # Calculate the control Hessian:
        # H = R + B.T @ P_next @ B
        H = R + B.T @ P_next @ B

        # Calculate the right-hand side for the optimal feedback gain.
        # G = B.T @ P_next @ A
        G = B.T @ P_next @ A

        # Solve the linear system to obtain the feedback gain.
        # This is numerically preferable to explicitly computing H inverse.
        K[t] = np.linalg.solve(H, G)

        # Update the cost-to-go matrix using the Riccati recursion.
        P[t] = Q + A.T @ P_next @ (A - B @ K[t])

    return K, P

# Step 12 - lqr_controller
def lqr_controller(gains, u_max=None):
    """Create a time-varying LQR feedback controller.

    The controller calculates the torque using:

        u = -gains[t] @ state

    If u_max is specified, the torque is clipped to the range
    [-u_max, u_max].

    Args:
        gains: Float array of shape (T, 1, n), containing one
               feedback gain matrix per time step.
        u_max: Optional maximum absolute torque. If None, the
               control input is not limited.

    Returns:
        policy: A function policy(state, t) that returns the
                control torque as a Python float.
    """

    # Convert the feedback gains into a floating-point NumPy array.
    gains = np.asarray(gains, dtype=float)

    # Validate the gain matrix dimensions.
    if gains.ndim != 3 or gains.shape[1] != 1:
        raise ValueError("gains must have shape (T, 1, n).")

    # Validate the optional torque limit.
    if u_max is not None and u_max < 0:
        raise ValueError("u_max must be non-negative.")

    def policy(state, t):
        """Calculate the LQR control torque at time step t.

        Args:
            state: Current pendulum state as a one-dimensional array.
            t: Current time step.

        Returns:
            Control torque as a Python float.
        """

        # Convert the current state into a floating-point array.
        state = np.asarray(state, dtype=float)

        # Calculate the control input using negative state feedback.
        u = float((-gains[t] @ state).item())

        # Apply the motor's torque limits when specified.
        if u_max is not None:
            u = float(np.clip(u, -u_max, u_max))

        return u

    return policy

# Step 13 - KalmanFilter
class KalmanFilter:
    """Gaussian belief (x, Sigma) for a linear dynamical system.

    The system is modeled as:

        x[t+1] = A @ x[t] + B @ u[t] + w[t]
        y[t]   = C @ x[t] + v[t]

    where:
        w[t] is process noise with covariance W.
        v[t] is measurement noise with covariance V.

    The filter maintains:
        x: Estimated state vector of shape (n,).
        Sigma: State covariance matrix of shape (n, n).
    """

    def __init__(self, A, B, C, W, V, x0, Sigma0):
        """Initialize the Kalman Filter.

        Args:
            A: State transition matrix of shape (n, n).
            B: Control input matrix of shape (n, m).
            C: Measurement matrix of shape (p, n).
            W: Process noise covariance matrix of shape (n, n).
            V: Measurement noise covariance matrix of shape (p, p).
            x0: Initial state estimate of shape (n,).
            Sigma0: Initial state covariance matrix of shape (n, n).
        """

        # Store independent floating-point copies of all input matrices.
        # This prevents modifications to the original input arrays.
        self.A = np.array(A, dtype=float, copy=True)
        self.B = np.array(B, dtype=float, copy=True)
        self.C = np.array(C, dtype=float, copy=True)
        self.W = np.array(W, dtype=float, copy=True)
        self.V = np.array(V, dtype=float, copy=True)

        # Initialize the state estimate and covariance.
        self.x = np.array(x0, dtype=float, copy=True)
        self.Sigma = np.array(Sigma0, dtype=float, copy=True)

    def predict(self, u):
        """Predict the next state and covariance using the applied input.

        State prediction:
            x <- A @ x + B @ u

        Covariance prediction:
            Sigma <- A @ Sigma @ A.T + W

        Args:
            u: Applied control input. A scalar for a single input
               or an array of shape (m,) for multiple inputs.

        Returns:
            Updated state estimate as a NumPy array of shape (n,).
        """

        # Convert the control input into a floating-point array.
        u = np.asarray(u, dtype=float)

        # Support scalar inputs when the system has one control input.
        if u.ndim == 0:
            u = u.reshape(1)

        # Predict the next state using the linear dynamics model.
        self.x = self.A @ self.x + self.B @ u

        # Predict the next-state covariance.
        self.Sigma = (
            self.A @ self.Sigma @ self.A.T
            + self.W
        )

        return self.x

    def update(self, y):
        """Correct the predicted state using a sensor measurement.

        Kalman gain:
            K = Sigma @ C.T @ inv(C @ Sigma @ C.T + V)

        State correction:
            x <- x + K @ (y - C @ x)

        Covariance correction:
            Sigma <- (I - K @ C) @ Sigma

        Args:
            y: Sensor measurement, a scalar for one measurement
               or an array of shape (p,) for multiple measurements.

        Returns:
            Updated state estimate as a NumPy array of shape (n,).
        """

        # Convert the measurement into a floating-point array.
        # A scalar measurement becomes a one-element vector.
        y = np.asarray(y, dtype=float).reshape(-1)

        # Calculate the measurement innovation covariance.
        S = (
            self.C @ self.Sigma @ self.C.T
            + self.V
        )

        # Calculate the Kalman gain using a linear solve instead
        # of explicitly computing the matrix inverse.
        K = np.linalg.solve(
            S.T,
            (self.Sigma @ self.C.T).T
        ).T

        # Calculate the measurement residual (innovation).
        innovation = y - self.C @ self.x

        # Correct the predicted state estimate.
        self.x = self.x + K @ innovation

        # Correct the covariance using the specified update equation.
        I = np.eye(self.A.shape[0])

        self.Sigma = (
            (I - K @ self.C) @ self.Sigma
        )

        return self.x

# Step 14 - run_lqg
def run_lqg(controller, kf, s0, n_steps, rng, use_filter=True):
    """Simulate an inverted pendulum with process and measurement noise.

    The controller acts either on the Kalman-filtered state estimate
    or directly on the noisy sensor measurements.

    The true pendulum state is affected by process noise, while the
    sensor measurements are affected by measurement noise.

    Args:
        controller: Callable controller(estimate, t) that returns
                    a scalar torque.
        kf: Initialized KalmanFilter instance containing the system
            matrices and noise covariance matrices.
        s0: True initial pendulum state, an array-like object of shape (2,).
        n_steps: Maximum number of simulation steps.
        rng: NumPy random Generator used for reproducible noise sampling.
        use_filter: If True, use the Kalman-filtered state estimate.
                    If False, use the raw sensor measurement.

    Returns:
        steps: Python integer representing the number of torques applied.
        cost: Python float representing the total accumulated stage cost.
        est_error: Python float representing the mean squared state
                   estimation error over all applied steps. Returns
                   0.0 if no steps are performed.
    """

    # Initialize the true pendulum state without modifying s0.
    state = np.array(s0, dtype=float, copy=True)

    # Initialize the accumulated cost and estimation error.
    total_cost = 0.0
    total_est_error = 0.0
    steps = 0

    # Determine the state and measurement dimensions.
    n = state.size
    p = kf.C.shape[0]

    # Calculate the standard deviations from the diagonal
    # noise covariance matrices.
    measurement_std = np.sqrt(np.diag(kf.V))
    process_std = np.sqrt(np.diag(kf.W))

    # Run the noisy pendulum simulation.
    for t in range(n_steps):

        # Stop if the true pendulum state has already fallen.
        if abs(state[0]) > THETA_FAIL:
            break

        # --------------------------------------------------
        # 1. Generate a noisy sensor measurement.
        # --------------------------------------------------

        # Measurement noise is sampled first, as required
        # for reproducible random-number generation.
        measurement_noise = (
            measurement_std * rng.standard_normal(p)
        )

        # Generate the sensor reading.
        y = kf.C @ state + measurement_noise

        # --------------------------------------------------
        # 2. Estimate the current state.
        # --------------------------------------------------

        if use_filter:
            # Correct the Kalman Filter using the measurement.
            estimate = kf.update(y)
        else:
            # Use the raw sensor measurement without filtering.
            estimate = y

        # --------------------------------------------------
        # 3. Calculate the squared estimation error.
        # --------------------------------------------------

        estimation_error = np.sum((estimate - state) ** 2)

        total_est_error += estimation_error

        # --------------------------------------------------
        # 4. Obtain the control torque.
        # --------------------------------------------------

        # The controller acts on the estimated state,
        # never directly on the true state.
        u = float(controller(estimate, t))

        # Accumulate the stage cost using the true state.
        total_cost += stage_cost(state, u)

        # --------------------------------------------------
        # 5. Advance the true pendulum with process noise.
        # --------------------------------------------------

        # Sample process noise after measurement noise.
        process_noise = (
            process_std * rng.standard_normal(n)
        )

        # Apply the torque and add the process disturbance.
        state = pendulum_step(state, u) + process_noise

        # Count the applied control action, including
        # the action that may cause the pendulum to fall.
        steps += 1

        # --------------------------------------------------
        # 6. Predict the next state using the Kalman Filter.
        # --------------------------------------------------

        if use_filter:
            # Predict using the same control input applied
            # to the true pendulum.
            kf.predict(u)

    # Calculate the mean squared estimation error.
    if steps > 0:
        est_error = total_est_error / steps
    else:
        est_error = 0.0

    return int(steps), float(total_cost), float(est_error)

