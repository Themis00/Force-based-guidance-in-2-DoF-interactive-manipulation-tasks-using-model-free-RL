#!/usr/bin/env python3

import rospy, roslib
from std_msgs.msg import Float32, Empty
from mushroom_root_dynamics.msg import mushroom_fb2
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint
import time


import signal
def handler(signum, frame):
    exit(1)

class sarsa_modules:
    
    def __init__(self, alpha, alpha_dec, gamma, epsilon, e_dec, sc_start_angle, sc_start_r, sc_final_r, s_axial_diff, s_radial_div, horizontal_angle_array, ac_start_angle, a_radial_div, a_norm, track_threshold, track_threshold_pos_ang, track_threshold_0, sigma_s_11, sigma_s_22, sigma_s0_11, sigma_s0_22, sigma_a_11, sigma_a_22, state_dist_threshold, diff_weight, diff_weight_mult, force_diff_thr, cos_ampl, cos_angle, theta_margin):
        
        self.state_centers = []
        self.state_centers.append([0,0])

        for i in range(s_radial_div):
            for j in range(int((sc_final_r - sc_start_r)/s_axial_diff) + 1):
                state_norm = sc_start_r + j*s_axial_diff
                state_angle = sc_start_angle + (i*2/s_radial_div)*np.pi
                if state_angle > np.pi + 0.01:
                    state_angle -= 2*np.pi
                self.state_centers.append([round(state_norm,3),state_angle])
        
        self.state_centers = np.array(self.state_centers)

        self.horizontal_angle_array = horizontal_angle_array

        self.action_centers = []

        for i in range(a_radial_div):
            action_angle = ac_start_angle + (i*2/a_radial_div)*np.pi
            if action_angle > np.pi + 0.01:
                action_angle -= 2*np.pi
            self.action_centers.append([a_norm,action_angle])

        self.action_centers = np.array(self.action_centers)
        self.a_norm = a_norm

        self.track_threshold = track_threshold
        self.track_threshold_pos_ang = track_threshold_pos_ang
        self.track_threshold_0 = track_threshold_0

        self.e_dec = e_dec
        self.alpha_dec = alpha_dec
        self.gamma = gamma
        self.weights = np.zeros(len(self.state_centers)*len(self.action_centers))
        self.epsilon = np.array([epsilon for i in range(len(self.state_centers))])
        self.alpha = np.array([alpha for i in range(len(self.state_centers))])
        self.alpha_track = np.zeros(len(self.state_centers))

        self.sigma_s_11 = sigma_s_11
        self.sigma_s_22 = sigma_s_22
        self.sigma_s0_11 = sigma_s0_11
        self.sigma_s0_22 = sigma_s0_22
        self.sigma_a_11 = sigma_a_11
        self.sigma_a_22 = sigma_a_22
        self.state_dist_threshold = state_dist_threshold

        self.diff_weight = diff_weight
        self.diff_weight_mult = diff_weight_mult
        self.force_diff_thr = force_diff_thr
        self.cos_ampl = cos_ampl
        self.cos_angle = cos_angle
        self.theta_margin = theta_margin
    
        
    def update_alpha(self, state):
        rbf = self.rbf_alpha(state)
        self.alpha_track += rbf
        for i in range(len(self.alpha_track)):
            if (self.alpha_track[i] > self.track_threshold and i != 0 and (not (i in self.horizontal_angle_array))) or (i != 0 and self.alpha_track[i] > self.track_threshold_pos_ang) or self.alpha_track[i] > self.track_threshold_0:
                self.alpha_track[i] = 0
                self.alpha[i] *= self.alpha_dec
                self.epsilon[i] *= self.e_dec
                if self.alpha[i] < 10**(-3):
                    self.alpha[i] = 0
                if self.epsilon[i] < 10**(-3):
                    self.epsilon[i] = 0

      
        
    def rbf_alpha(self,state):
        sigma = np.array([[self.sigma_s_11**2,0],[0,self.sigma_s_22**2]])
        sigma_c0 = np.array([[self.sigma_s0_11**2,0],[0,self.sigma_s0_22**2]])
        
        phi = []
        rs = state[0]

        if rs > self.state_dist_threshold:
            rs = self.state_dist_threshold

        thetas = state[1]

        for center in self.state_centers:
            rc = center[0]
            thetac = center[1]
            
            ax_diff = rc - rs

            if rc == 0 or rs == 0:
                rad_diff = 0
            else:
                rad_diff = np.abs(thetac - thetas)
                rad_diff = min(rad_diff, 2*np.pi-rad_diff)

            diff = np.array([[ax_diff] , [rad_diff]])

            if rc == 0:
                phi.append(np.exp(-0.5*np.matmul(np.matmul(np.transpose(diff),np.linalg.inv(sigma_c0)),diff))[0][0])
            else:    
                phi.append(np.exp(-0.5*np.matmul(np.matmul(np.transpose(diff),np.linalg.inv(sigma)),diff))[0][0])
        return np.array(phi)
        
        
    def rbf(self, state, action):

        sigma1 = np.array([[self.sigma_s_11**2,0],[0,self.sigma_s_22**2]])
        sigma1_c0 = np.array([[self.sigma_s0_11**2,0],[0,self.sigma_s0_22**2]])
        sigma2 = np.array([[self.sigma_a_11**2,0],[0,self.sigma_a_22**2]])
        
        phi1 = []
        phi2 = []
        
        rs = state[0]
        if rs > self.state_dist_threshold:
            rs = self.state_dist_threshold
        thetas = state[1]
        ra = np.sqrt(action[0]**2 + action[1]**2)
        thetaa = np.arctan2(action[1],action[0])
        
        for center in self.state_centers:
            rc = center[0]
            thetac = center[1]

            ax_diff = rc - rs

            if rs == 0 or rc == 0:
                rad_diff = 0
            else:
                rad_diff = np.abs(thetac - thetas)
                rad_diff = min(rad_diff, 2*np.pi-rad_diff)

            diff = np.array([[ax_diff] , [rad_diff]])

            if rc == 0:
                phi1.append(np.exp(-0.5*np.matmul(np.matmul(np.transpose(diff),np.linalg.inv(sigma1_c0)),diff))[0][0])
            else:    
                phi1.append(np.exp(-0.5*np.matmul(np.matmul(np.transpose(diff),np.linalg.inv(sigma1)),diff))[0][0])
        
        for center in self.action_centers:
            rc = center[0]
            thetac = center[1]
            
            ax_diff = rc - ra

            if ra == 0:
                rad_diff = 0
            else:
                rad_diff = np.abs(thetac - thetaa)
                rad_diff = min(rad_diff, 2*np.pi-rad_diff)

            diff = np.array([[ax_diff] , [rad_diff]])

            phi2.append(np.exp(-0.5*np.matmul(np.matmul(np.transpose(diff),np.linalg.inv(sigma2)),diff))[0][0])
        
        return np.outer(np.array(phi1),np.array(phi2)).flatten()
        
    
    def q_approx(self,obs,act):
        return np.matmul(self.rbf(obs,act),self.weights)
    
    
    def update(self,obs0,obs1,reward,act0,act1,alpha = None):
        if alpha == None:
            alpha = self.alpha[np.argmax(self.rbf_alpha(obs0))]
        td_error = reward + self.gamma * self.q_approx(obs1,act1) - self.q_approx(obs0,act0)
        self.weights += 0.2 * alpha * td_error * self.rbf(obs0,act0)
        return td_error
    
    
    def choose_action(self, state, train_mode = True):
        action = np.zeros(2)
        epsilon = self.epsilon[np.argmax(self.rbf_alpha(state))]
      
        initial_guess = np.array([0.0,0.0])
        constraint = NonlinearConstraint(lambda action: np.sqrt(action[0]**2 + action[1]**2) - self.a_norm, lb = 0.0, ub = 0.0)
        result = minimize(lambda action:-self.q_approx(state,action), initial_guess, constraints=constraint)
        action = result.x
        if train_mode:
            d_theta = np.random.normal(0, epsilon)
            theta_new = d_theta + np.arctan2(action[1],action[0])
            #---------------- Normalize --------------------
            sign = np.sign(theta_new)
            theta_new = sign * (abs(theta_new) % (2*np.pi))
            if theta_new > np.pi:
                theta_new -= 2*np.pi
            elif theta_new <= -np.pi:
                theta_new += 2*np.pi
            #-----------------------------------------------
            action[0] = self.a_norm*np.cos(theta_new)
            action[1] = self.a_norm*np.sin(theta_new)
        return action
    

    def get_reward(self, force_prev, force_new, action):
    
        reward = 0
        force_diff = force_new - force_prev
        
        # Weights
        pos_weight_1 = self.diff_weight
        pos_weight_2 = self.diff_weight_mult * pos_weight_1
        neg_weight_1 = -self.diff_weight
        neg_weight_2 = self.diff_weight_mult * neg_weight_1
            
        theta = np.arctan2(action[1],action[0])
        if theta > -np.pi/2 -self.theta_margin and theta < np.pi/2 + self.theta_margin:    
            reward += self.cos_ampl*np.cos(self.cos_angle*theta)
        
        if abs(force_diff) <= self.force_diff_thr:
            if force_diff < 0:
                reward += pos_weight_1*abs(force_diff)
            else:
                reward += neg_weight_1*force_diff
        else:
            if force_diff < 0:
                reward += pos_weight_1*self.force_diff_thr + pos_weight_2*(abs(force_diff) - self.force_diff_thr)
            else:
                reward += neg_weight_1*self.force_diff_thr + neg_weight_2*(force_diff-self.force_diff_thr)
            
        return reward
    
    def explore_angle(self, angle, epsilon):
        d_theta = np.random.normal(0, epsilon)
        theta_new = d_theta + angle
        #---------------- Normalize --------------------
        sign = np.sign(theta_new)
        theta_new = sign * (abs(theta_new) % (2*np.pi))
        if theta_new > np.pi:
            theta_new -= 2*np.pi
        elif theta_new <= -np.pi:
            theta_new += 2*np.pi
        #-----------------------------------------------
        return theta_new



class sarsa():

    def __init__(self,rate):
        self.rew_arr = np.array([])
        self.f_arr = np.array([])
        self.td_err_arr = np.array([])

        self.rew_episode_arr = []
        self.f_episode_arr = []
        self.td_err_episode_arr = []

        self.read_flag_1 = False
        self.read_flag_3 = False
        
        self.action_x = Float32()
        self.action_y = Float32()
        self.real_action_x = Float32()
        self.real_action_y = Float32()
        self.force_x = Float32()
        self.force_y = Float32()

        self.success_flag = False

        self.invalid_movement_x = False
        self.invalid_movement_y = False
        self.invalid_movement = False

        self.action_pub = rospy.Publisher('/rl_outrooting/rotation_angle/target', mushroom_fb2, queue_size=1)

        self.task_completed_pub = rospy.Publisher('/rl_outrooting/task_completed', Empty, queue_size=1)
        
        #---------------------- Graph Publishers -----------------------------------------------------
        self.force_val_pub = rospy.Publisher('/rl_outrooting/plots/force_val', Float32, queue_size=1)
        self.reward_pub = rospy.Publisher('/rl_outrooting/plots/reward', Float32, queue_size=1)
        self.td_err_pub = rospy.Publisher('/rl_outrooting/plots/td_err', Float32, queue_size=1)
        #---------------------------------------------------------------------------------------------

        self.force_sub = rospy.Subscriber('/rl_outrooting/torques', mushroom_fb2, self.force_callback, queue_size=1)

        self.real_action_sub = rospy.Subscriber('/rl_outrooting/rotation_angle/current', mushroom_fb2, self.real_action_callback, queue_size=1)
        
        self.success_sub = rospy.Subscriber('/mushroom/successful_outrooting', Empty, self.success_callback, queue_size=1)
        self.penetration_sub = rospy.Subscriber('/mushroom/penetration', mushroom_fb2, self.penetration_callback, queue_size=1)

        self.period = 1.0/rate
        self.pub_rate = rospy.Rate(rate)

        self.publish()
    
    def force_callback(self,msg):
        # self.force_x = msg.twisting
        # self.force_y = msg.bending
        # self.read_flag_1 = True
        # self.read_flag_2 = True
        pass

    def real_action_callback(self,msg):
        self.real_action_x = msg.twisting
        self.real_action_y = msg.bending
        self.read_flag_3 = True
    
    def success_callback(self,msg):
        self.success_flag = True

    def penetration_callback(self,msg):
        # self.pen_x = msg.twisting
        # self.pen_y = msg.bending
        self.force_x = msg.twisting
        self.force_y = msg.bending
        self.read_flag_1 = True

    
    def publish(self):

        ############## PARAMETERS #######################
        #################################################
        #----------- LEARNING PARAMETERS ----------------
        alpha = 0.85 
        alpha_dec = 0.75
        gamma = 0
        #------------------------------------------------
        #----------- EXPLORATION PARAMETERS -------------
        epsilon = 2*np.pi/3
        epsilon_decay = 0.75
        #----------- RBF STATE CENTERS ------------------
        sc_start_angle = 0
        sc_start_r = 0.0283 ########
        sc_final_r = 0.09622 ############
        s_axial_diff = 0.02264 ############
        s_radial_div = 8
        horizontal_angle_array = [1,2,3,4,5,6,7,8,29,30,31,32]
        #------------------------------------------------
        #----------- RBF ACTION CENTERS -----------------
        ac_start_angle = 0
        a_radial_div = 8
        a_norm = np.pi/36 # 5 degrees
        #------------------------------------------------
        #----------- FORCE LIMIT ------------------------
        force_limit = 2*np.pi/45 # 8 degrees
        #------------------------------------------------
        #----------- INVALID MOVEMENTS ------------------
        invalid_mov_expl_e = np.pi/6
        #------------------------------------------------
        #----------- TRACK THRESHOLDS -------------------
        track_threshold = 7 ##########
        track_threshold_pos_ang = 3 ##########
        track_threshold_0 = 17 ########
        #----------- RBFs -------------------------------
        sigma_s_11 = 0.015 ###########
        sigma_s_22 = 0.62
        sigma_s0_11 = 0.005 ##############
        sigma_s0_22 = 0.0005
        sigma_a_11 = 0.018 ###############
        sigma_a_22 = 0.66  
        state_dist_threshold = np.pi/30 ##########
        #------------------------------------------------
        #----------- REWARD FUNCTION --------------------
        diff_weight = 147 ########
        diff_weight_mult = 1.55 ##########
        force_diff_thr = 0.03665 ###########
        cos_ampl = 7 ##########
        cos_angle = 0.5
        theta_margin = 0.2
        #------------------------------------------------
        #----------- CONTINUE ---------------------------
        continue_flag = True
        #------------------------------------------------

        dirpath = '/home/panda/catkin_ws/src/softgrip/thesis_papad_efth/scripts/'
        # load npy file and show its content
        # data = np.load(dirpath + 'weights_arr.npy')
        # print(data)
        
        total_force = 0
        total_reward = 0
        total_td_err = 0
        iterations = 0
        update_counter = 0

        model = sarsa_modules(alpha, alpha_dec, gamma, epsilon, epsilon_decay, sc_start_angle, sc_start_r, sc_final_r, s_axial_diff, s_radial_div, horizontal_angle_array, ac_start_angle, a_radial_div, a_norm, track_threshold, track_threshold_pos_ang, track_threshold_0, sigma_s_11, sigma_s_22, sigma_s0_11, sigma_s0_22, sigma_a_11, sigma_a_22, state_dist_threshold, diff_weight, diff_weight_mult, force_diff_thr, cos_ampl, cos_angle, theta_margin)

        #------------------ Load the arrays from previous training *Change the paths, they are local*---------
        if continue_flag:
            model.weights = np.load(dirpath + 'weights_arr.npy')
            model.epsilon = np.load(dirpath + 'epsilon_arr.npy')
            model.alpha = np.load(dirpath + 'alpha_arr.npy')
            model.alpha_track = np.load(dirpath + 'track_arr.npy')
        
            self.rew_arr = np.load(dirpath + 'reward_arr.npy')
            self.f_arr = np.load(dirpath + 'force_arr.npy')
            self.td_err_arr = np.load(dirpath + 'td_error_arr.npy')
        
        
        while not self.read_flag_1:
            time.sleep(0.1)

        ######################## READ THE FORCES ############################
        fx = -self.force_x.data * np.pi/180
        fy = -self.force_y.data * np.pi/180

        print("Fx = ", np.round(fx,4), ", Fy = ", np.round(fy,4))
        #####################################################################

        force_prev = np.sqrt(fx**2 + fy**2)
        observation0 = [force_prev,np.arctan2(fy,fx)]
        
        ###################### CALCULATE ACTION #############################
        action0 = model.choose_action(observation0)
        print("Action:", np.round(action0,4))
        #####################################################################

        ################## PUBLISH ACTION ###################################
        action_msg = mushroom_fb2()
        action_msg.header.stamp = rospy.Time.now()
        action_msg.header.frame_id = 'mushroom_actions'
        action_msg.twisting.data = action0[0]
        action_msg.bending.data = action0[1]
        self.action_pub.publish(action_msg)
        # self.action_x_pub.publish(action0[0])
        # self.action_y_pub.publish(action0[1])
        #####################################################################
        
        #---------------------- Publish Graphs ------------------------------
        self.force_val_pub.publish(force_prev)
        #--------------------------------------------------------------------
        
        total_force += force_prev
        self.f_episode_arr.append(force_prev)

        self.read_flag_1 = False

        opposite_action_angle = 0.0
        opposite_action_x = 0.0
        opposite_action_y = 0.0
        
        self.pub_rate.sleep()
        
        while not rospy.is_shutdown():

            if self.read_flag_1 and self.read_flag_3:
                print ("----------------------------------------------------")
                print("Iteration:", iterations)
                iterations += 1
                ######################## READ THE FORCES ############################
                fx = -self.force_x.data * np.pi/180
                fy = -self.force_y.data * np.pi/180
                force_new = np.sqrt(fx**2 + fy**2)
                #####################################################################
                ######################## READ THE REAL ACTIONS ######################
                prev_action_x = action0[0]
                prev_action_y = action0[1]
                action0[0] = self.real_action_x.data
                action0[1] = self.real_action_y.data

                if action0[0] == 0.0 and action0[1] == 0.0:
                    self.invalid_movement = True
                    opposite_action_angle = -np.arctan2(prev_action_y,prev_action_x)
                elif action0[0] == 0.0:
                    self.invalid_movement_x = True
                    opposite_action_x = -prev_action_x
                elif action0[1] == 0.0:
                    self.invalid_movement_y = True
                    opposite_action_y = -prev_action_y
                
                real_act_angle = np.arctan2(action0[1],action0[0])
                action0[0] = model.a_norm * np.cos(real_act_angle)
                action0[1] = model.a_norm * np.sin(real_act_angle)
                #####################################################################

                observation1 = [force_new,np.arctan2(fy,fx)]
                print("force prev:", np.round(force_prev,4), ", force new:", np.round(force_new,4))

                reward = model.get_reward(force_prev, force_new, action0)
                print("Reward = ", np.round(reward,4))
                
                ###################### CALCULATE ACTION #############################
                action1 = model.choose_action(observation1)
                print("Action:", np.round(action1,4))
                #####################################################################

                #if observation0[0] != 0 or observation1[0] == 0:
                if not self.invalid_movement:
                    model.update_alpha(observation0)
                    td_err = model.update(observation0,observation1,reward,action0,action1)
                    update_counter += 1
                    total_td_err += td_err
                    self.td_err_episode_arr.append(td_err)
                
                total_force += force_new
                total_reward += reward
                self.f_episode_arr.append(force_new)
                self.rew_episode_arr.append(reward)
                #---------------------- Publish Graphs ------------------------------
                self.force_val_pub.publish(force_new)
                self.reward_pub.publish(reward)
                self.td_err_pub.publish(td_err)
                #--------------------------------------------------------------------
                
                observation0 = np.copy(observation1)
                action0 = np.copy(action1)
                force_prev = np.copy(force_new)

                if force_new > force_limit:
                    #---------- Save the necessary arrays for the training *Change the paths, they are local* ------------------------
                    np.save(dirpath + 'weights_arr.npy', model.weights)
                    np.save(dirpath + 'epsilon_arr.npy', model.epsilon)
                    np.save(dirpath + 'alpha_arr.npy', model.alpha)
                    np.save(dirpath + 'track_arr.npy', model.alpha_track)
                    
                    self.f_arr = np.append(self.f_arr,total_force/(iterations+1))
                    self.rew_arr = np.append(self.rew_arr,total_reward/iterations)
                    self.td_err_arr = np.append(self.td_err_arr,total_td_err/update_counter)
                    np.save(dirpath + 'force_arr.npy', self.f_arr)
                    np.save(dirpath + 'reward_arr.npy', self.rew_arr)
                    np.save(dirpath + 'td_error_arr.npy', self.td_err_arr)

                    np.save(dirpath + 'force_episode_arr.npy', np.array(self.f_episode_arr))
                    np.save(dirpath + 'reward_episode_arr.npy', np.array(self.rew_episode_arr))
                    np.save(dirpath + 'td_error_episode_arr.npy', np.array(self.td_err_episode_arr))

                    ######### PUBLISH TERMINATE SIGNAL #######
                    self.task_completed_pub.publish(Empty())
                    ##########################################

                    rospy.signal_shutdown("Force exceeded limit")
                elif self.success_flag:
                    #---------- Save the necessary arrays for the training *Change the paths, they are local* ------------------------
                    np.save(dirpath + 'weights_arr.npy', model.weights)
                    np.save(dirpath + 'epsilon_arr.npy', model.epsilon)
                    np.save(dirpath + 'alpha_arr.npy', model.alpha)
                    np.save(dirpath + 'track_arr.npy', model.alpha_track)
                    
                    self.f_arr = np.append(self.f_arr,total_force/(iterations+1))
                    self.rew_arr = np.append(self.rew_arr,total_reward/iterations)
                    self.td_err_arr = np.append(self.td_err_arr,total_td_err/update_counter)
                    np.save(dirpath + 'force_arr.npy', self.f_arr)
                    np.save(dirpath + 'reward_arr.npy', self.rew_arr)
                    np.save(dirpath + 'td_error_arr.npy', self.td_err_arr)
                    
                    np.save(dirpath + 'force_episode_arr.npy', np.array(self.f_episode_arr))
                    np.save(dirpath + 'reward_episode_arr.npy', np.array(self.rew_episode_arr))
                    np.save(dirpath + 'td_error_episode_arr.npy', np.array(self.td_err_episode_arr))

                    ######### PUBLISH TERMINATE SIGNAL #######
                    self.task_completed_pub.publish(Empty())
                    ##########################################


                    rospy.signal_shutdown("Episode successfully completed")
                    
                
                if self.invalid_movement:
                    print("Invalid movement")
                    action0[0] = model.a_norm * np.cos(model.explore_angle(opposite_action_angle, invalid_mov_expl_e))
                    action0[1] = model.a_norm * np.sin(model.explore_angle(opposite_action_angle, invalid_mov_expl_e))
                    self.invalid_movement = False
                elif self.invalid_movement_x:
                    print("Invalid twisting movement")
                    action0[0] = model.a_norm * np.cos(model.explore_angle(np.arctan2(action0[1],opposite_action_x), invalid_mov_expl_e))
                    action0[1] = model.a_norm * np.sin(model.explore_angle(np.arctan2(action0[1],opposite_action_x), invalid_mov_expl_e))
                    self.invalid_movement_x = False
                elif self.invalid_movement_y:
                    print("Invalid bending movement")
                    action0[0] = model.a_norm * np.cos(model.explore_angle(np.arctan2(opposite_action_y,action0[0]), invalid_mov_expl_e))
                    action0[1] = model.a_norm * np.sin(model.explore_angle(np.arctan2(opposite_action_y,action0[0]), invalid_mov_expl_e))
                    self.invalid_movement_y = False
                ################## PUBLISH ACTION ###################################
                action_msg = mushroom_fb2()
                action_msg.header.stamp = rospy.Time.now()
                action_msg.header.frame_id = 'mushroom_actions'
                action_msg.twisting.data = action0[0]
                action_msg.bending.data = action0[1]
                self.action_pub.publish(action_msg)
                # print("Action:", action0)
                # self.action_x_pub.publish(action0[0])
                # self.action_y_pub.publish(action0[1])
                #####################################################################

                self.read_flag_3 = self.read_flag_1 = False

            self.pub_rate.sleep()

    def turn_off(self):
        pass

def sarsa_py():
    rospy.init_node('sarsa_node', anonymous=True)
    rate = 10.0
    
    my_sarsa = sarsa(rate)
    
    rospy.on_shutdown(my_sarsa.turn_off)
    rospy.spin()

if __name__ == '__main__':
    try:
        sarsa_py()
    except rospy.ROSInterruptException:
        pass
