import numpy as np
import random
from scipy.optimize import minimize, NonlinearConstraint

class sarsa:
    
    def __init__(self, alpha, alpha_dec, gamma, epsilon, e_dec):
        
        self.state_centers = []
        self.state_centers.append([0,0])

        for i in range(8):
            for j in range(int((0.17 - 0.05)/0.04) + 1):
                state_norm = 0.05 + j*0.04
                state_angle = 0 + (i*2/8)*np.pi
                if state_angle > np.pi + 0.01:
                    state_angle -= 2*np.pi
                self.state_centers.append([round(state_norm,3),state_angle])
        
        self.state_centers = np.array(self.state_centers)
        
        self.action_centers = np.array([[0.1,0],
                                 [0.1,np.pi/4],
                                 [0.1,np.pi/2],
                                 [0.1,3*np.pi/4],
                                 [0.1,np.pi],
                                 [0.1,-3*np.pi/4],
                                 [0.1,-np.pi/2],
                                 [0.1,-np.pi/4]])
        
        self.weights = np.zeros(len(self.state_centers)*len(self.action_centers))
        self.gamma = gamma
        self.epsilon = np.array([epsilon for i in range(len(self.state_centers))])
        self.e_dec = e_dec
        self.alpha = np.array([alpha for i in range(len(self.state_centers))])
        self.alpha_track = np.zeros(len(self.state_centers))
        self.alpha_dec = alpha_dec
    
        
    def update_alpha(self, state):
        rbf = self.rbf_alpha(state)
        self.alpha_track += rbf
        for i in range(len(self.alpha_track)):
            if (self.alpha_track[i] > 12 and i != 0 and i > 8 and i < 29) or (self.alpha_track[i] > 4 and i!=0) or self.alpha_track[i] > 25:
                self.alpha_track[i] = 0
                self.alpha[i] *= self.alpha_dec
                self.epsilon[i] *= self.e_dec
                if self.alpha[i] < 10**(-3):
                    self.alpha[i] = 0
                if self.epsilon[i] < 10**(-3):
                    self.epsilon[i] = 0
                
        #print("alpha:", self.alpha)
        #print("epsilon:", self.epsilon)
      
        
    def rbf_alpha(self,state):
        sigma = np.array([[0.02**2,0],[0,0.62**2]])
        sigma_c0 = np.array([[0.006**2,0],[0,0.0005**2]])
        #det_sigma = np.linalg.det(sigma)
        phi = []
        rs = state[0]
        if rs > 0.185:
            rs = 0.185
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
        
        
    def rbf(self, state, action, printing = False):
        #sigma1 = np.array([[0.025**2,0],[0,0.025**2]])
        #sigma1_c0 = np.array([[0.008**2,0],[0,0.0005**2]])
        #sigma2 = np.array([[0.03**2,0],[0,0.03**2]])
        sigma1 = np.array([[0.02**2,0],[0,0.62**2]])
        sigma1_c0 = np.array([[0.006**2,0],[0,0.0005**2]])
        sigma2 = np.array([[0.025**2,0],[0,0.66**2]])
        #det_sigma1 = np.linalg.det(sigma1)
        phi1 = []
        phi2 = []
        rs = state[0]
        if rs > 0.185:
            rs = 0.185
        thetas = state[1]
        ra = np.sqrt(action[0]**2 + action[1]**2)
        thetaa = np.arctan2(action[1],action[0])
        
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
            
            #if printing:
            #    print("ax_diff:", ax_diff)
            #    print("rad_diff:", rad_diff)
            #    print("diff: ", np.sqrt(ax_diff**2 + rad_diff**2))
            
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
        
        if printing:
            print(np.outer(np.array(phi1),np.array(phi2)).flatten())
        
        return np.outer(np.array(phi1),np.array(phi2)).flatten()
        
    
    def q_approx(self,obs,act):
        return np.matmul(self.rbf(obs,act),self.weights)
    
    
    def update(self,obs0,obs1,reward,act0,act1,alpha = None):
        if alpha == None:
            alpha = self.alpha[np.argmax(self.rbf_alpha(obs0))]
        td_error = reward + self.gamma * self.q_approx(obs1,act1) - self.q_approx(obs0,act0)
        self.weights += 0.2 * alpha * td_error * self.rbf(obs0,act0,True)
        return td_error
    
    
    def choose_action(self, state, train_mode = True):
        action = np.zeros(2)
        epsilon = self.epsilon[np.argmax(self.rbf_alpha(state))]
      
        initial_guess = np.array([0.0,0.0])
        constraint = NonlinearConstraint(lambda action: np.sqrt(action[0]**2 + action[1]**2) - 0.1, lb = 0.0, ub = 0.0)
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
            action[0] = 0.1*np.cos(theta_new)
            action[1] = 0.1*np.sin(theta_new)
        return action