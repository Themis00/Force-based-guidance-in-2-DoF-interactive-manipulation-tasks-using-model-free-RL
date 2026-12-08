import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')
import numpy as np
import sys
from force_feedback import force
from sim_file import simulation
from steps_reward import take_step, take_step_test, init
import time
import random
from sarsa import sarsa
from statistics import mean
np.set_printoptions(threshold=np.inf)

alpha_plot_list = []
avg_force_list = []
avg_reward_list = []
avg_td_error_list = []

iter_num_list = []

all_train_forces = []
all_train_rew = []
all_train_tderr = []

def window_limits(i):
    if i % 8 == 0:
        return [0,1.25,-1.3,1]
    elif i % 8 == 1:
        return [0,1.5,0.7,2.5]
    elif i % 8 == 2:
        return [1.5,2.5,0.5,2.5]
    elif i % 8 == 3:
        return [2.5,4,0.7,2.5]
    elif i % 8 == 4:
        return [2.5,4.2,-0.8,1]
    elif i % 8 == 5:
        return [2.8,4.5,-3,-0.8]
    elif i % 8 == 6:
        return [4.5,5.5,-3,-1]
    elif i % 8 == 7:
        return [5.5,6.5,-3,-0.8]

def run_episode(model, x, y, radi, episode):
    """
    The core of training.
    For each movement (until the variable done != True) calculates value function at time T0 and T1,
    based on explored action a0 ~ A0 + exploration.
    Fits critic and actor according to learning rule.
    Saves each step into variable trajectory, and at the end returns full list of steps.
    """
    
    #------------ For learning check ------------
    '''
    # Experiment boundaries
    upper_bound = 3.7
    down_bound = 0.8
    left_bound = 0.5
    right_bound = 3.3
    
    # Initialization boundaries
    upper_init = 3.2
    down_init = 2.0
    left_init = 1.3
    right_init = 2.2
    
    x = 1.2
    y = 1.3'''
    #--------------------------------------------
    f_list = []
    rew_list = []
    td_err_list = []
    print()
    print(90*'_')
    print("RUN EPISODE ", episode ,". X AND Y:", x, y, np.shape(x), np.shape(y))
    print(90*'_')
    
    # initialize variables and reset environment
    episode_reward = 0
    episode_force = 0
    episode_td_err = 0

    initial = np.array([x, y])
    f1 = force(x, y, float(radi), coord1, coord2)
    force_prev = f1[0]
    print('values of f are:', f1[0], f1[1], f1[2])
    observation0 = [f1[0],np.arctan2(f1[2][1],f1[2][0])]
    f_list.append(f1[0])
    episode_force += f1[0]
    action0 = model.choose_action(observation0)
    done = False
    i = 0
    #update_counter = 0
    pos_x = []
    pos_y = []
    init()
    
    while not done:
        i += 1
        
        if i == 200:
            
            iter_num_list.append(i)
            
            all_train_forces.extend(f_list)
            all_train_rew.extend(rew_list)
            all_train_tderr.extend(td_err_list)
            
            #print("EPISODE STATISTICS TEST: i=", i, ", tdi=", len(np.array(td_err_list)))
            
            if episode % 3 == 0:
                fig11 = plt.figure()
                ax11 = fig11.add_subplot(1, 1, 1)
                ax11.axis('equal')
                ax11.plot(coord1[:, 0], coord1[:, 1])
                ax11.plot(coord2[:, 0], coord2[:, 1])
                ax11.scatter(pos_x[0],pos_y[0], c='red')
                ax11.scatter(pos_x[1:], pos_y[1:], label='trajectory')
                #ax11.scatter(pos_x, pos_y, label='trajectory')
                plt.plot()
                plt.title(f"Trajectory of episode {episode+1}")
                fig11.savefig(f"trajectory_{episode}")
                plt.close(fig11)

                fig12 = plt.figure()
                ax12 = fig12.add_subplot(1, 1, 1)
                ax12.plot(f_list)
                ax12.set_ylim(top=0.5)
                plt.plot()
                plt.ylabel("Force")
                plt.xlabel("Iteration")
                plt.title(f"Forces in episode {episode+1}")
                fig12.savefig(f"force_{episode}")
                plt.close(fig12)
                
                fig13 = plt.figure()
                ax13 = fig13.add_subplot(1, 1, 1)
                ax13.plot(rew_list)
                plt.plot()
                plt.ylabel("Reward")
                plt.xlabel("Iteration")
                plt.title(f"Rewards in episode {episode+1}")
                fig13.savefig(f"reward_{episode}")
                plt.close(fig13)
            break
      
        print('%%%%%%%%%%%%%%%%%%%%%%%%%  I =', i, '  %%%%%%%%%%%%%%%%%%%%%%%%%')
        
        pos_x.append([x])
        pos_y.append([y])
        
        observation1, reward, done, x, y, force_new = take_step(action0, x, y, float(radi), force_prev, coord1, coord2)
        f_list.append(force_new)
        rew_list.append(reward)
        episode_force += force_new
        print("force prev:", force_prev, ", force new:", force_new)
        #print("Reward is:",reward)
        
        force_prev = force_new
        episode_reward += reward
        
        action1 = model.choose_action(observation1)
        
        #if observation0[0] != 0 or observation1[0] == 0:
            #update_counter += 1
        model.update_alpha(observation0)
        td_error = model.update(observation0,observation1,reward,action0,action1)
        td_err_list.append(td_error)
        episode_td_err += td_error
           
        observation0 = observation1
        action0 = action1
        
        alpha_plot_list.append(np.array([model.alpha[0],model.alpha[2],model.alpha[6],model.alpha[10],model.alpha[14],model.alpha[18],model.alpha[22],model.alpha[26],model.alpha[30]]))
        
        #--------- For learning check -----------------------------------------------------------------------------------------------
        '''done = False
        
        
        if i % 400 == 0:
            model.update_alpha()
            model.update_epsilon()
            
        if x+float(radi) < left_bound or x-float(radi) > right_bound or y+float(radi) < down_bound or y-float(radi) > upper_bound or len(pos_x) > 65:
            x = 1.2
            y = 1.3
            
            fig_new = plt.figure()
            ax_new = fig_new.add_subplot(1, 1, 1)
            ax_new.axis('equal')
            ax_new.plot(coord1[:, 0], coord1[:, 1])
            ax_new.plot(coord2[:, 0], coord2[:, 1])
            ax_new.scatter(pos_x[0],pos_y[0], c='red')
            ax_new.scatter(pos_x[1:], pos_y[1:], label='trajectory')
            plt.plot()
            fig_new.savefig(f"trajectory_{i}")
            plt.close(fig_new)
            
            pos_x = []
            pos_y = []
            
            force_prev = 0
            observation0 = [0,0]'''
        #----------------------------------------------------------------------------------------------------------------------------

        if done:
            x = np.array([initial[0]])
            y = np.array([initial[1]])
            f1 = force(x, y, float(radi), coord1, coord2)
            force_prev = f1[0]
            
            iter_num_list.append(i)
            
            all_train_forces.extend(f_list)
            all_train_rew.extend(rew_list)
            all_train_tderr.extend(td_err_list)
            
            #print("EPISODE STATISTICS TEST: i=", i, ", tdi=", len(np.array(td_err_list)))
            
            if episode % 3 == 0:
                fig10 = plt.figure()
                ax10 = fig10.add_subplot(1, 1, 1)
                ax10.axis('equal')
                ax10.plot(coord1[:, 0], coord1[:, 1])
                ax10.plot(coord2[:, 0], coord2[:, 1])
                ax10.scatter(pos_x[0],pos_y[0], c='red')
                ax10.scatter(pos_x[1:], pos_y[1:], label='trajectory')
                plt.plot()
                plt.title(f"Trajectory of episode {episode+1}")
                fig10.savefig(f"trajectory_{episode}")
                plt.close(fig10)
                
                fig12 = plt.figure()
                ax12 = fig12.add_subplot(1, 1, 1)
                ax12.set_ylim(top=0.5)
                ax12.plot(f_list)
                plt.plot()
                plt.ylabel("Force")
                plt.xlabel("Iteration")
                plt.title(f"Forces in episode {episode+1}")
                fig12.savefig(f"force_{episode}")
                plt.close(fig12)
                
                fig13 = plt.figure()
                ax13 = fig13.add_subplot(1, 1, 1)
                ax13.plot(rew_list)
                plt.plot()
                plt.ylabel("Reward")
                plt.xlabel("Iteration")
                plt.title(f"Rewards in episode {episode+1}")
                fig13.savefig(f"reward_{episode}")
                plt.close(fig13)
    
    return episode_reward/i, episode_force/(i+1), episode_td_err/i


def run_batch(model, pt_x, pt_y, ra, batch_sz, episode):
    """
    Accepts CACLA model and 'batch size'. Runs number of episodes equal to batch_size.
    Logs the rewards and at the end returns all traversed trajectories.
    """
    
    print()
    print()
    print(90*'=')
    print("NEW BATCH")
    print(90*'=')

    rewards = []
    
    # run n=batch_size episodes. save trajectories on the way.
    for i in range(batch_sz):
        time_rand = time.time()
        [x_l, x_u, y_l, y_u] = window_limits(episode+i)
        while True:
            rand_x = random.uniform(x_l+float(ra), x_u-float(ra))
            rand_y = random.uniform(y_l+float(ra), y_u-float(ra))
            pen_start,_,_ = force(rand_x, rand_y, float(ra), coord1, coord2)
            if pen_start < 0.3:
                break
        time_rand = time.time() - time_rand
        print("Time rand = ", time_rand)
        avg_rew, avg_force, avg_td_error = run_episode(model, rand_x, rand_y, float(ra), episode+i)
        avg_force_list.append(avg_force)
        avg_reward_list.append(avg_rew)
        avg_td_error_list.append(avg_td_error)
        
    return rewards


def train(model, x_dim, y_dim, ra, n_episod, batch_sz):
    """
    Accepts model (CACLA in our case), number of all episodes, batch size and optional argument to run GUI.
    Trains the actor and critic for number of episodes.
    """
    episode = 0
    
    while episode < n_episod:
     
        run_batch(model, x_dim, y_dim, float(ra), batch_sz, episode)
        #testing(model,3)
        
        episode += batch_sz
        

def testing(model, n):
    """
    tests the model.
    n is the number of locations to test.
    """
    success = 0
    weights_original = model.weights.copy()
    
    all_train_forces_test = []
    all_train_rew_test = []
    all_train_tderr_test = []
    
    for i in range(n):
        force_test_list = []
        tderr_test_list = []
        times = 0
        pt_x, pt_y, coor1, coor2, ra, offst = simulation()
        pt_x = pt_x[0]
        pt_y = pt_y[0]
        plt.pause(0.5)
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
            
            action1 = model.choose_action(observation1, train_mode=False)
            #if observation0 != 0 or reward >= 0:
            td_error = model.update(observation0,observation1,reward,action0,action1,alpha=0.085)
            tderr_test_list.append(td_error)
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
            if done:
                all_train_forces_test.extend(force_test_list)
                all_train_rew_test.extend(rew)
                all_train_tderr_test.extend(tderr_test_list)
                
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
            if times == 200:
                all_train_forces_test.extend(force_test_list)
                all_train_rew_test.extend(rew)
                all_train_tderr_test.extend(tderr_test_list)
                
                plt.close(fig6)
                fig16 = plt.figure(figsize=(10, 4))
                fig16.suptitle(f"Reward for test {i+1}")
                plt.plot(rew, label='Reward')
                plt.legend()
                fig16.savefig(f"Reward_for_test_{i}")
                plt.close(fig16)
                
                fig18 = plt.figure(figsize=(10, 4))
                fig18.suptitle(f"Force for test {i+1}")
                plt.plot(force_test_list, label='Force')
                plt.legend()
                fig18.savefig(f"Force_for_test_{i}")
                plt.close(fig18)
                done = True
        fig6.suptitle(f"Trajectory for test {i+1}")
        plt.savefig(f"test_{i}")
        print("######## TEST ITERATIONS:", times)
        # model.env.render()
    model.weights = weights_original.copy()
    
    print("len1",len(all_train_forces_test))
    print("len2",len(all_train_rew_test))
    print("len3",len(all_train_tderr_test))
    
    print("######## TEST FORCE MEAN:", mean(all_train_forces_test))
    print("######## TEST REWARD MEAN:", mean(all_train_rew_test))
    print("######## TEST TD ERROR MEAN:", mean(all_train_tderr_test))
    
    print("success rate:", success / n)


######################################################################################################################################################


if __name__ == "__main__":
    #point_x, point_y, coord1, coord2, radius, offset = simulation()
    
    #---------- Save environment --------------------------------------------
    '''point_x, point_y, coord1, coord2, radius, offset = simulation()
    np.save('environment2.npy', [coord1, coord2])'''
    #------------------------------------------------------------------------
    
    env1 = np.load('env_sin_2.npy')
    coord1 = env1[0]
    coord2 = env1[1]
    point_x = 0.5
    point_y = 0.5
    radius = 0.2

    f = force(point_x, point_y, float(radius), coord1, coord2)
    print('values of f are in first step:', f[0], np.shape(f[0]), f[1], np.shape(f[1]), f[2], np.shape(f[2]))

    # initialize parameters
    alpha = 0.85 
    alpha_dec = 0.75
    gamma = 0  # discount factor
    epsilon = 2*np.pi/3
    epsilon_decay = 0.75

    n_episodes = 12
    batch_size = 12
    
    alpha_plot_list.append([0.85 for i in range(9)])

    algorithm = sarsa(alpha, alpha_dec, gamma, epsilon, epsilon_decay)
    #traj = run_episode(algorithm, point_x, point_y, float(radius), coordinates1, coordinates2)
    train(algorithm, point_x, point_y, float(radius), n_episodes, batch_size)
    #input('Continue?')
    # algorithm.critic.save_weights('model.h5')
    # algorithm.actor.save_weights('model.h6')
    alpha_plot_arr = np.array(alpha_plot_list)
    alpha_plot_arr = alpha_plot_arr.transpose()
    alpha_plot_arr_labels = ['state 0','0 rad', '$\pi$/4 rad','$\pi$/2 rad','3$\pi$/4 rad','$\pi$ rad','-3$\pi$/4 rad','-$\pi$/2 rad','-$\pi$/4 rad']
    for i in [0,2,4,6]:
        figalpha = plt.figure()
        if i == 0:
            plt.plot(alpha_plot_arr[i],color = 'k',label = alpha_plot_arr_labels[i])
        plt.plot(alpha_plot_arr[i+1],color = 'c',label = alpha_plot_arr_labels[i+1])
        plt.plot(alpha_plot_arr[i+2],color = 'b',label = alpha_plot_arr_labels[i+2])
        plt.title("Alphas for r = 0.09")
        plt.ylabel("Alpha")
        plt.xlabel("Iteration")
        plt.legend()
        figalpha.savefig(f"alphas_{i}")
        plt.close(figalpha)
        
    print("len1",len(all_train_forces))
    print("len2",len(all_train_rew))
    print("len3",len(all_train_tderr))
    
    avg_window_force_list = []
    for i in range(len(all_train_forces)-350):
        avg_window_force_list.append(mean(all_train_forces[i:i+350].copy()))
        
    avg_window_rew_list = []
    avg_window_tderr_list = []
    for i in range(len(all_train_rew)-350):
        avg_window_rew_list.append(mean(all_train_rew[i:i+350].copy()))
        avg_window_tderr_list.append(mean(all_train_tderr[i:i+350].copy()))    
    
    #pnt_x, pnt_y, coords1, coords2, rad, offs = simulation()
    #test(algorithm, 20, pnt_x, pnt_y, coords1, coords2, rad)

    figrew = plt.figure()
    plt.plot(avg_reward_list)
    plt.ylabel("Average Reward")
    plt.xlabel("Episode")
    plt.title("Average Episode Reward")
    figrew.savefig("avg_rew")
    plt.close(figrew)

    figforce = plt.figure()
    plt.plot(avg_force_list)
    plt.ylabel("Average Force")
    plt.xlabel("Episode")
    plt.title("Average Episode Force")
    figforce.savefig("avg_force")
    plt.close(figforce)
    
    figtderr = plt.figure()
    plt.plot(avg_td_error_list)
    plt.ylabel("Average TD Error")
    plt.xlabel("Episode")
    plt.title("Average Episode TD Error")
    figtderr.savefig("avg_td_err")
    plt.close(figtderr)
    
    print("Iterations avg:", mean(iter_num_list))
    
    figrew = plt.figure()
    plt.plot(avg_window_rew_list)
    plt.ylabel("Average Reward")
    plt.xlabel("Window")
    plt.title("Average Reward of 350-Iteration Window")
    figrew.savefig("avg_rew_win")
    plt.close(figrew)
    np.save('avg_rew_win.npy', np.array(avg_window_rew_list))

    figforce = plt.figure()
    plt.plot(avg_window_force_list)
    plt.ylabel("Average Force")
    plt.xlabel("Window")
    plt.title("Average Force of 350-Iteration Window")
    figforce.savefig("avg_force_win")
    plt.close(figforce)
    np.save('avg_force_win.npy', np.array(avg_window_force_list))
    
    figtderr = plt.figure()
    plt.plot(avg_window_tderr_list)
    plt.ylabel("Average TD Error")
    plt.xlabel("Window")
    plt.title("Average TD Error of 350-Iteration Window")
    figtderr.savefig("avg_td_err_win")
    plt.close(figtderr)
    np.save('avg_td_err_win.npy', np.array(avg_window_tderr_list))

    np.save('weights.npy', algorithm.weights)
    testing(algorithm, 4)
    print('############  REACHED THE END  ############')

    sys.exit()