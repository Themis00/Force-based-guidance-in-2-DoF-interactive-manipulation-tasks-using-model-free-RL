#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

rew_arr = np.load('/home/themis/catkin_ws/src/thesis_papad_efth/scripts/reward_arr.npy')
f_arr = np.load('/home/themis/catkin_ws/src/thesis_papad_efth/scripts/force_arr.npy')
td_err_arr = np.load('/home/themis/catkin_ws/src/thesis_papad_efth/scripts/td_error_arr.npy')

figrew = plt.figure()
plt.plot(rew_arr)
plt.ylabel("Average Reward")
plt.xlabel("Episode")
figrew.savefig("Average_reward")
plt.close(figrew)

figforce = plt.figure()
plt.plot(f_arr)
plt.ylabel("Average Force")
plt.xlabel("Episode")
figforce.savefig("Average_Force")
plt.close(figforce)

figtderr = plt.figure()
plt.plot(td_err_arr)
plt.ylabel("Average TD Error")
plt.xlabel("Episode")
figtderr.savefig("Average_TD_Err")
plt.close(figtderr)