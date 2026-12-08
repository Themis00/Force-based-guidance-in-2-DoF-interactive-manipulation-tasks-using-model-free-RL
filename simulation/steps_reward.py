import numpy as np
from force_feedback import force
from sarsa import sarsa

checkpoints = [(6/20)*(i+1) for i in range(20)]

def init():
    global checkpoints
    checkpoints = [(6 / 20) * (i + 1) for i in range(20)]

def get_reward(force_prev, force_new, action):
   
    reward = 0
    force_diff = force_new - force_prev
    
    # Weights
    pos_weight_1 = 80 # 20
    pos_weight_2 = 1.4 * pos_weight_1
    neg_weight_1 = -80 # 28
    neg_weight_2 = 1.4 * neg_weight_1
        
    theta = np.arctan2(action[1],action[0])
    if theta > -np.pi/2 -0.2 and theta < np.pi/2 + 0.2:    
        reward += 7*np.cos(0.5*theta)  # 0.8
    
    print("Reward 1 = ", reward)
    
    if abs(force_diff) <= 0.07:
        if force_diff < 0:
            reward += pos_weight_1*abs(force_diff)
        else:
            reward += neg_weight_1*force_diff
    else:
        if force_diff < 0:
            reward += pos_weight_1*0.07 + pos_weight_2*(abs(force_diff) - 0.07)
        else:
            reward += neg_weight_1*0.07 + neg_weight_2*(force_diff-0.07)
        
    print("Reward = ", reward)
    
    return reward


def take_step(action, x, y, radi, force_prev, coord1, coord2):
    """
    makes a step.
    returns new observation, reward, whether episode is done or not and (optional) additional info.
    for more information see OpenAI Gym documentation.
    """

    done = False
    
    position0 = np.array([x, y])
    position1 = position0 + action

    ################# ??????????????????? ###################

    #print('TAKE STEP X AND Y:', position1[0][0], position1[0][1])

    f2 = force(position1[0], position1[1], float(radi), coord1, coord2)
    #print('values of f in take step are:', f2[0], f2[1], f2[2])
    force_new = f2[0]
    observation = [f2[0],np.arctan2(f2[2][1],f2[2][0])]

    if force_new > 0.45:
        done = True

    reward = get_reward(force_prev, force_new, action)

    x = position1[0]
    y = position1[1]

    if (x - float(radi) > coord1[-1, 0] and y > coord1[-1, 1] and y + float(radi) < coord2[-1, 1]):
        done = True
        #reward += 200
    
    if x + float(radi) < coord2[0, 0]:
        done = True
    
    return observation, reward, done, x, y, force_new



def take_step_test(action, x, y, r, coord1, coord2, force_prev):

    done = False

    position0 = np.array([x, y])

    position1 = position0 + action

    f5 = force(position1[0], position1[1], float(r), coord1, coord2)
    force_new = f5[0]
    observation = [f5[0],np.arctan2(f5[2][1],f5[2][0])]

    reward = get_reward(force_prev, force_new, action)

    x = position1[0]
    y = position1[1]

    if x - float(r) > coord1[-1, 0] and y - float(r) > coord1[-1, 1] and y + float(r) < coord2[-1, 1]:
        done = True

    dist = np.zeros(3)

    dist[0] = x - float(r) - coord1[-1, 0]
    dist[1] = y - float(r) - coord1[-1, 1]
    dist[2] = y + float(r) - coord2[-1, 1]

    return observation, reward, done, x, y, force_new, dist