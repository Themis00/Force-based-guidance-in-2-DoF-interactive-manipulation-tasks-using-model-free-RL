# Force-feedback robot motion planning with reinforcement learning

Code of the diploma thesis *"Robot Motion Planning with Force Feedback in Interactive Manipulation Tasks Using Reinforcement Learning"* (E. Papadimitriou, 2024).

A policy learns to twist and bend an object (a mechanical mushroom) while keeping the applied torques low. It is trained with episodic linear semi-gradient SARSA, using RBF features over continuous states (force magnitude and direction) and actions (motion direction), with count-based adaptive exploration and learning rate.

## Structure

```
simulation/          2D corridor simulation: a disc escapes a corridor using only the wall force
  simall2.py         training (and testing on the test corridors)
  sarsa.py           linear semi-gradient SARSA with RBF features, adaptive ε and α
  steps_reward.py    environment step and reward
  force_feedback.py  wall force on the disc (spring model, with sensor noise)
  Near_point.py      nearest point on a wall
  sim_file.py        corridor definition (drawn or loaded from env_*.npy)
  test_model*.py     test a trained model (plots / GIF)
  example_env        example corridor
  env_*.npy          training corridor (env_sin_2) and test corridors

robot/thesis_papad_efth/   ROS 1 package for the Franka Panda experiment
  scripts/sarsa.py         training node
  scripts/sarsa_test.py    testing node
  scripts/plot_averages.py plots of the saved training data
  launch/sarsa.launch

track_generation/    tool to draw the corridor (allowed twisting/bending combinations) for the robot
```

## Requirements

- Python 3, numpy, scipy, matplotlib, shapely
- Robot: ROS 1 (catkin) and the `mushroom_root_dynamics` package (message `mushroom_fb2`, mechanism nodes), which is not included

Paths in the scripts and the launch file are those of the original machines.

## Acknowledgements

The simulation environment and parts of the code structure are based on the work of [@TheofaniaK](https://github.com/TheofaniaK), available in [this repository](https://github.com/TheofaniaK/Cacla-Thesis). The implementation of the learning method (linear semi-gradient SARSA with RBF features), the adaptive exploration and learning rate, and the real-robot experiment are part of this thesis.
