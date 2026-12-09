# Optimal Control from Scratch: From Value Iteration to LQR on an Inverted Pendulum

Balance an inverted pendulum four ways, in NumPy, and measure which way does it best. You write a small simulator (angle, angular velocity, a torque, Euler integration), then treat it as a black box and learn a model of it from data: cut the continuous state into a grid of cells, collect transitions from seeded rollouts, and estimate transition probabilities and rewards by counting. Value iteration on that learned model gives a first controller. Fitted value iteration replaces the grid with a value function that is linear in a few features of the continuous state. Then you linearize the dynamics around upright with finite differences and solve the finite-horizon linear quadratic regulator (LQR) by the backward Riccati recursion, which gives one feedback gain per time step. Last, the controller loses direct access to the state: a Kalman filter estimates it from noisy sensor readings and LQR acts on the estimate. The final script prints how many steps each controller keeps the pendulum up and what it costs (random torques, the grid policy, fitted value iteration, LQR), and the cost under noisy measurements with and without the Kalman filter.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** pendulum_step
- [x] **2.** discretize
- [x] **3.** collect_transitions
- [x] **4.** estimate_model
- [x] **5.** value_iteration
- [x] **6.** run_policy
- [x] **7.** value_features
- [x] **8.** lookahead_q
- [x] **9.** fitted_value_iteration
- [x] **10.** linearize
- [x] **11.** lqr_gains
- [x] **12.** lqr_controller
- [x] **13.** KalmanFilter
- [x] **14.** run_lqg

## Results

```
[1] the pendulum: 20 starting states with |theta| <= 0.3 rad and |omega| <= 0.5 rad/s, 500 steps = 10 s
    no torque:       falls after   32.5 steps on average
    random torques:  falls after   33.5 steps on average

[2] model from data: 37712 transitions from 2000 random-torque episodes (1518 ended in a fall)
    grid      cells   untried (cell, torque) pairs   steps balanced     cost
     5 x 5       25            0                        500.0       17.101
     9 x 9       81           31                        500.0        6.213
    15 x 15     225          117                        500.0       11.559
    21 x 21     441          256                        500.0       11.726
    the same 15 x 15 grid with less data:
       371 transitions    498 untried pairs            45.0        8.321
      1818 transitions    269 untried pairs           268.0       21.933
      9076 transitions    144 untried pairs           500.0       17.410

[3] fitted value iteration: 500 sampled states, value = w . (1, theta^2, theta * omega, omega^2)
    weights after 300 iterations: [-1.65, -22.5, -8.74, -1.31]   largest change in iteration 301: 1.7e-08
    steps balanced 500.0   cost 3.160

[4] LQR: linearize around upright, backward Riccati recursion over 500 steps
    A = [[1.0, 0.02], [0.24525, 0.99688]]   B = [0.0, 0.0625]
    gain K[0] = [13.321, 3.994]   K[480] = [10.731, 3.721]   K[499] = [0.148, 0.6]
    steps balanced 500.0   cost 1.033   cost predicted by x0' P[0] x0 on the linear model: 0.989
    harder starts, at rest:      theta0 = 0.40         0.45         0.50
      grid 15 x 15               500 steps  15.2   500 steps  17.2   500 steps  21.5
      fitted value iteration     500 steps   7.1   500 steps   9.4   500 steps  14.0
      LQR                        500 steps   5.0   500 steps   7.4   500 steps  12.0

[5] disturbances on the pendulum and a noisy sensor (0.05 rad on the angle, 1.0 rad/s on the velocity), 20 runs
                                             steps balanced     cost    mean squared estimation error
    LQR on the exact state                      500.0      2.003    0.0000
    LQR on raw sensor readings                  414.7     31.409    0.9933
    LQR on the Kalman filter estimate           500.0      6.827    0.0284
    Kalman filter, angle sensor only            500.0      7.127    0.0302

summary (a cost marked * was cut short by falls)    steps balanced (of 500)     cost
  random torques                                         33.5             6.617 *
  value iteration on a 15 x 15 grid                     500.0            11.559
  fitted value iteration, 4 weights                     500.0             3.160
  LQR, torque limited to 2 N m                          500.0             1.033
  LQR on the exact state, with noise                    500.0             2.003
  LQR on raw sensor readings, with noise                414.7            31.409 *
  LQR on the Kalman filter estimate, with noise         500.0             6.827
  Kalman filter, angle sensor only, with noise          500.0             7.127
```
