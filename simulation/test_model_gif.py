import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')
import numpy as np
from force_feedback import force
"""tf.test.is_gpu_available()"""
from sim_file import simulation
from sarsa import sarsa
from matplotlib.animation import FuncAnimation, PillowWriter
from steps_reward import take_step_test


gamma = 0
model = sarsa(0.085, 0.9, gamma, 0.1, 0.9)
n = 5
model.weights = np.load('weights.npy')

success = 0
weights_original = model.weights.copy()
for i in range(n):
    force_test_list = []
    point_arr = []
    times = 0
    pt_x, pt_y, coor1, coor2, ra, offst = simulation()
    pt_x = pt_x[0]
    pt_y = pt_y[0]
    plt.pause(0.5)
    point_arr.append((pt_x,pt_y))
    fig6 = plt.figure()
    ax6 = fig6.add_subplot(1, 1, 1)
    ax6.axis('equal')
    ax6.plot(coor1[:, 0], coor1[:, 1])
    ax6.plot(coor2[:, 0], coor2[:, 1])
    ax6.plot(pt_x, pt_y, 'o', color='r')
    circle = [plt.Circle((pt_x, pt_y), float(ra), color='k', fill=False)]
    ax6.add_patch(circle[0])
    model.weights = weights_original.copy()
    ft = force(pt_x, pt_y, float(ra), coor1, coor2)
    force_prev = ft[0]
    force_test_list.append(force_prev)
    observation0 = [ft[0],np.arctan2(ft[2][1],ft[2][0])]
    action0 = model.choose_action(observation0,train_mode=False)
    print('I is:', i)
    # reset the environment.
    # if i != 0:
    #     ft = force(pt_x[0], pt_y[0], float(ra), coor1, coor2)
    #     penetration = ft[0]
    #     observation = ft[2]
    done = False
    # repeat until done (arm reaches the target / 100 steps).
    rew = []
    while not done:
        times += 1
        observation1, reward, done, pt_x, pt_y, force_new, distance = take_step_test(action0, pt_x, pt_y, float(ra), coor1, coor2, force_prev)
        rew.append(reward)
        force_test_list.append(force_new)
        force_prev = force_new
        print(pt_x)
        print(coor1[-1])
        point_arr.append((pt_x,pt_y))
        action1 = model.choose_action(observation1, train_mode=False)
        #if observation0 != 0 or reward >= 0:
        model.update(observation0,observation1,reward,action0,action1,alpha=0.085)
        
        observation0 = observation1
        action0 = action1
        
        if pt_x > coor1[-1, 0]:
            done = True
        else:
            done = False
        circle = [plt.Circle((pt_x, pt_y), float(ra), color='k', fill=False)]
        ax6.add_patch(circle[0])
        ax6.axis('equal')
        ax6.plot(pt_x, pt_y, 'o', color='b')
        plt.pause(0.1)
        print("iteration:", i, "reward:", reward, "distance:", distance, "done:", done)
        # if distance < 0.01:
        if done or times == 200:
            success += 1
            fig15 = plt.figure(figsize=(10, 4))
            fig15.suptitle(f"Reward for test {i+1}")
            plt.plot(rew, label='Reward')
            plt.legend()
            fig15.savefig(f"Reward_for_test_{i}")
            plt.close(fig15)
            
            fig17 = plt.figure(figsize=(10, 4))
            fig17.suptitle(f"Force for test {i+1}")
            plt.plot(force_test_list, label='Force')
            plt.legend()
            fig17.savefig(f"Force_for_test_{i}")
            plt.close(fig17)
            done = True
    fig6.suptitle(f"Trajectory for test {i+1}")
    plt.savefig(f"test_{i}")
            
        
    plt.savefig(f"test_{i}")
    
    fig,ax = plt.subplots()
    def animate(idx):
        ax.clear()
        ax.axis('equal')
        ax.plot(coor1[:, 0], coor1[:, 1])
        ax.plot(coor2[:, 0], coor2[:, 1])
        center = ax.plot(point_arr[idx][0], point_arr[idx][1], 'o', color='b')
        circle = [plt.Circle((point_arr[idx][0], point_arr[idx][1]), float(ra), color='k', fill=False)]
        ax.add_patch(circle[0])
        fig.suptitle(f"Trajectory for test {i+1}")
        return center
        
    ani = FuncAnimation(fig, animate, blit=True, repeat=True, frames = len(point_arr))    
    ani.save(f"test_{i}.gif", dpi=300, writer=PillowWriter(fps=10))
    # model.env.render()
    
    
model.weights = weights_original.copy()
print("success rate:", success / n)