import numpy as np
from scipy import interpolate, optimize
from matplotlib import pyplot as plt
from track_operations import compute_tangent,compute_normal
from track_operations import local_closest_func,global_closest_func
from track_operations import find_spline_points_with_line
import pickle

save = True

xmin = 0.0 ; xmax = 90.0
ymin = 0.0 ; ymax = 45.0

drange = 1.0
def tellme(s):
    plt.title(s, fontsize=12)

    plt.xlim([xmin-drange, xmax+drange])
    plt.ylim([ymin-drange, ymax+drange])
    plt.xlabel("Twisting angle (deg)")
    plt.ylabel("Bending angle (deg)")
    plt.gca().set_aspect('equal')
    plt.gca().invert_yaxis()
    plt.axhline(y=ymin, linewidth=1.0, color='c')
    plt.axhline(y=ymax, linewidth=1.0, color='c')
    plt.axvline(x=xmin, linewidth=1.0, color='c')
    plt.axvline(x=xmax, linewidth=1.0, color='c')
    #plt.grid()
    plt.draw()

plt.figure()
while True:
    plt.clf()
    plt.setp(plt.gca(), autoscale_on=False)
    dspl_msg = "WALL 1: You will generate a path in 2d-space..!"
    print(dspl_msg)
    tellme("Press any key to start...")
    plt.waitforbuttonpress()

    dspl_msg = "- Select the bending length at starting point"
    print(dspl_msg)
    while True:
        tellme("Press left-click to select...")
        track_1 = np.array([[xmin,ymax]])
        track_1_s = np.asarray(plt.ginput(1, timeout=-1),np.float64)
        track_1_s[0,1] = ymax
        points_tmp = np.array([
            0.75*track_1[0] + 0.25*track_1_s[0],
            0.50*track_1[0] + 0.50*track_1_s[0],
            0.25*track_1[0] + 0.75*track_1_s[0],
            track_1_s[0]])
        track_1 = np.concatenate((track_1,points_tmp),axis=0)
        points = plt.plot(track_1[:,0],track_1[:,1],marker='+',markersize=8,color='k')
        tellme("Keep the starting point? KEY for YES, MOUSE for NO")
        if plt.waitforbuttonpress():
            break
        else:
            for p in points:
                p.remove()

    print("- Complete the path")
    tellme("Press left/right-click to add/remove points, and middle-click to stop...")
    track_1 = np.concatenate((track_1,np.asarray(plt.ginput(-1, timeout=-1))),axis=0)
    points = plt.plot(track_1[:,0],track_1[:,1],marker='+',markersize=8,color='k')
    tellme("Choose the finishing point...")
    track_1_f = np.asarray(plt.ginput(1, timeout=-1),np.float64)
    # points_tmp = np.array([(track_1[-1]+track_1_f[0])/2,track_1_f[0]])
    points_tmp = np.array([
            0.75*track_1[-1] + 0.25*track_1_f[0],
            0.50*track_1[-1] + 0.50*track_1_f[0],
            0.25*track_1[-1] + 0.75*track_1_f[0],
            track_1_f[0]])
    track_1 = np.concatenate((track_1,points_tmp),axis=0)
    # print(track_1)
    for p in points:
        p.remove()

    resolution = 10000
    dof_x_orig = track_1[:,0]
    dof_y_orig = track_1[:,1]
    tck_1, u = interpolate.splprep([dof_x_orig, dof_y_orig], s=0)
    unew = np.linspace(0.0,1.0,resolution+1)
    wall_1_twist, wall_1_bend = interpolate.splev(unew, tck_1)
    wall_1 = np.transpose(np.vstack((wall_1_twist,wall_1_bend)))
    plt.plot(wall_1[:,0], wall_1[:,1], 'k')

    tellme('Happy? KEY for YES, MOUSE for NO')
    if plt.waitforbuttonpress():
        # np.savetxt('wall_1.txt', wall_1, delimiter=' ', fmt='%1.4f')
        break

while True:
    plt.clf()
    plt.setp(plt.gca(), autoscale_on=False)
    plt.plot(wall_1[:,0], wall_1[:,1], 'k')
    dspl_msg = "WALL 2: You will generate a path in 2d-space..!"
    print(dspl_msg)
    tellme("Press any key to start...")
    plt.waitforbuttonpress()

    dspl_msg = "- Select the twisting width at starting point"
    print(dspl_msg)
    while True:
        tellme("Press left-click to select...")
        track_2_s = np.asarray(plt.ginput(1, timeout=-1),np.float64)
        width = track_1[0,1] - track_2_s[0,1]
        track_2 = track_1[:5] - np.array([[0,width]])
        normal = compute_normal(tck_1,1.0,np.array([-1,1])).reshape(-1,2)
        normal /= np.linalg.norm(normal)
        points_tmp = track_1[-5:] - width*normal
        track_2 = np.concatenate((track_2,points_tmp),axis=0)
        points = plt.plot(track_2[:,0],track_2[:,1],marker='+',markersize=8,color='k')
        tellme("Keep the starting point? KEY for YES, MOUSE for NO")
        if plt.waitforbuttonpress():
            break
        else:
            for p in points:
                p.remove()

    print("- Complete the path")
    tellme("Press left/right-click to add/remove points, and middle-click to stop...")
    track_2 = np.concatenate((track_2[:5],np.asarray(plt.ginput(-1, timeout=-1)),track_2[-5:]),axis=0)
    # points = plt.plot(track_2[:,0],track_2[:,1],marker='+',markersize=8,color='k')
    # print(track_2)
    for p in points:
        p.remove()

    resolution = 10000
    dof_x_orig = track_2[:,0]
    dof_y_orig = track_2[:,1]
    tck_2, u = interpolate.splprep([dof_x_orig, dof_y_orig], s=0)
    unew = np.linspace(0.0,1.0,resolution+1)
    wall_2_twist, wall_2_bend = interpolate.splev(unew, tck_2)
    wall_2 = np.transpose(np.vstack((wall_2_twist,wall_2_bend)))
    plt.plot(wall_2[:,0], wall_2[:,1], 'k')

    tellme('Happy? KEY for YES, MOUSE for NO')
    if plt.waitforbuttonpress():
        # np.savetxt('wall_2.txt', wall_2, delimiter=' ', fmt='%1.4f')
        break

def define_freespace(plt_enable=True):

    tellme('Choose a point that belongs in the free-space')
    point_fs = np.asarray(plt.ginput(1, timeout=-1),np.float64) # point of the free space
    points = [plt.plot(point_fs[:,0],point_fs[:,1],marker='+',markersize=8,color='k')]

    closest_p_1,closest_t = global_closest_func(tck_1,point_fs)
    points.append(plt.plot([closest_p_1[0]],[closest_p_1[1]],marker='+',markersize=8,color='g'))
    # plt.waitforbuttonpress()

    # vector connecting the free-space point and the closest to wall_1
    check_vec = point_fs[0] - closest_p_1
    check_vec /= np.linalg.norm(check_vec)
    # tangent vector
    tan_vec_1 = compute_tangent(tck_1,closest_t).reshape(-1)
    # tan_vec = np.asarray(interpolate.splev(closest_t, tck_1, der=1),np.float64)
    # tan_vec /= np.linalg.norm(tan_vec)
    # WALL 1 - ASSUMPTION for normal vector's direction
    normal_dir_1 = np.array([-1,1])
    normal_vec_1 = np.array([normal_dir_1[0]*tan_vec_1[1], normal_dir_1[1]*tan_vec_1[0]])
    if np.dot(check_vec,normal_vec_1)<0:
        normal_dir_1 = np.array([1,-1])
        normal_vec_1 = np.array([normal_dir_1[0]*tan_vec_1[1], normal_dir_1[1]*tan_vec_1[0]])
    # WALL 2
    tan_vec_2 = compute_tangent(tck_2,closest_t).reshape(-1)
    normal_dir_2 = -1*normal_dir_1
    normal_vec_2 = np.array([normal_dir_2[0]*tan_vec_2[1], normal_dir_2[1]*tan_vec_2[0]])
    closest_p_2 = np.asarray(interpolate.splev(closest_t, tck_2),np.float64)

    if plt_enable:
        # plt.plot([closest_p_1[0],closest_p_1[0]+5.0*check_vec[0]],[closest_p_1[1],closest_p_1[1]+5.0*check_vec[1]],'b')
        points.append(plt.plot([closest_p_1[0],closest_p_1[0]+5.0*normal_vec_1[0]],[closest_p_1[1],closest_p_1[1]+5.0*normal_vec_1[1]],'g'))
        points.append(plt.plot([closest_p_2[0],closest_p_2[0]+5.0*normal_vec_2[0]],[closest_p_2[1],closest_p_2[1]+5.0*normal_vec_2[1]],'g'))
    plt.waitforbuttonpress()

    for n in range(len(points)):
        for p in points[n]:
            p.remove()

    return normal_dir_1,normal_dir_2

normal_dir_1,normal_dir_2 = define_freespace(plt_enable=True)
print(normal_dir_1)
print(normal_dir_2)

# structure = {'spl_1': tck_1, 'spl_2': tck_2, 'edges_0': edges_0, 'edges_1': edges_1}
if save:
    structure = {'spl_1': tck_1, 'spl_2': tck_2, 'nd_1': normal_dir_1, 'nd_2': normal_dir_2}
    with open('path_borders.pkl', 'wb') as file:
        pickle.dump(structure, file)

# with open('path_borders.pkl', 'rb') as file:
#     structure = pickle.load(file)
#     spl_1 = structure['spl_1']
#     spl_2 = structure['spl_2']
#     edges_0 = structure['edges_0']
#     edges_1 = structure['edges_1']

terminate_tol = 0.001
penetrated_wall = None
points = []
PENETRATION = False
while True:
    # choose the new CURRENT POSITION on plot
    tellme('Choose a point..!')
    point_cur = np.asarray(plt.ginput(1, timeout=-1),np.float64)[0] # position of the current point 1x2
    for n in range(len(points)):
        for p in points[n]:
            p.remove()
    if not PENETRATION:
        # WALL 1
        point_eq_1,t_eq_1 = global_closest_func(tck_1,point_cur,res=1000)
        if t_eq_1 < (1.0-terminate_tol):
            normal_eq = compute_normal(tck_1,t_eq_1,normal_dir_1).reshape(-1)
            surf2cur_vec_1 = point_cur - point_eq_1
            surf2cur_uvec_1 = surf2cur_vec_1 / np.linalg.norm(surf2cur_vec_1)
            fs_wall_1 = (np.dot(surf2cur_uvec_1,normal_eq)>=0)
        else:
            dspl_msg = "End of the path has been reached..!"
            print(dspl_msg)
            break
        # WALL 2
        point_eq_2,t_eq_2 = global_closest_func(tck_2,point_cur,res=1000)
        if t_eq_2 < (1.0-terminate_tol):
            normal_eq = compute_normal(tck_2,t_eq_2,normal_dir_2).reshape(-1)
            surf2cur_vec_2 = point_cur - point_eq_2
            surf2cur_uvec_2 = surf2cur_vec_2 / np.linalg.norm(surf2cur_vec_2)
            fs_wall_2 = (np.dot(surf2cur_uvec_2,normal_eq)>=0)
        else:
            dspl_msg = "End of the path has been reached..!"
            print(dspl_msg)
            break

        if fs_wall_1 and fs_wall_2:
            point_eq = np.copy(point_cur)
            PENETRATION = False
        else:
            PENETRATION = True
            if (not fs_wall_1) and (not fs_wall_2):
                if np.linalg.norm(surf2cur_vec_1)<np.linalg.norm(surf2cur_vec_2):
                    point_eq = np.copy(point_eq_1)
                    t_eq = np.copy(t_eq_1)
                    penetrated_wall = 1
                else:
                    point_eq = np.copy(point_eq_2)
                    t_eq = np.copy(t_eq_2)
                    penetrated_wall = 2
            elif not fs_wall_1:
                point_eq = np.copy(point_eq_1)
                t_eq = np.copy(t_eq_1)
                penetrated_wall = 1
            else:
                point_eq = np.copy(point_eq_2)
                t_eq = np.copy(t_eq_2)
                penetrated_wall = 2

    elif PENETRATION:
        # check if penetration still holds (TO DEFINE point_eq and t_eq)
        if penetrated_wall==1:
            point_eq,t_eq = local_closest_func(tck_1,point_cur,t0=t_eq)
            normal_eq = compute_normal(tck_1,t_eq,normal_dir_1).reshape(-1)
            surf2cur_vec = point_cur - point_eq
            fs_wall = (np.dot(surf2cur_vec,normal_eq)>=0)
        elif penetrated_wall==2:
            point_eq,t_eq = local_closest_func(tck_2,point_cur,t0=t_eq)
            normal_eq = compute_normal(tck_2,t_eq,normal_dir_2).reshape(-1)
            surf2cur_vec = point_cur - point_eq
            fs_wall = (np.dot(surf2cur_vec,normal_eq)>=0)

        if t_eq >= (1.0-terminate_tol):
            dspl_msg = "End of the path has been reached..!"
            print(dspl_msg)
            break

        # the cue has escaped from the penetrated wall
        if fs_wall:
            # find all the surface points between the cue's current position and the last surface point
            # WALL 1
            spl_p_1,spl_t_1 = find_spline_points_with_line(tck_1, point_eq, point_cur)
            if np.shape(spl_t_1)[0]>0:
                cur2surf_vec = spl_p_1.T - point_cur.reshape(1,-1)
                mask_1 = (np.dot( compute_normal(tck_1,spl_t_1,normal_dir_1).T,  cur2surf_vec.T)>0).reshape(-1)
                spl_p_1 = spl_p_1[:,mask_1]
                spl_t_1 = spl_t_1[mask_1]
            # WALL 2
            spl_p_2,spl_t_2 = find_spline_points_with_line(tck_2, point_eq, point_cur)
            if np.shape(spl_t_2)[0]>0:
                cur2surf_vec = spl_p_2.T - point_cur.reshape(1,-1)
                mask_2 = (np.dot( compute_normal(tck_2,spl_t_2,normal_dir_2).T,  cur2surf_vec.T)>0).reshape(-1)
                spl_p_2 = spl_p_2[:,mask_2]
                spl_t_2 = spl_t_2[mask_2]
            # intersection with at least one WALL
            if (np.shape(spl_p_1)[1]>0) | (np.shape(spl_p_2)[1]>0):
                # intersection with only WALL 1
                if (np.shape(spl_p_1)[1]>0) & (np.shape(spl_p_2)[1]==0):
                    dists = np.linalg.norm(spl_p_1.T - point_eq.reshape(1,-1),axis=1)
                    index = np.argmin(dists)
                    point_eq = spl_p_1[:,index]
                    t_eq = spl_t_1[index]
                    penetrated_wall = 1
                # intersection with only WALL 2
                elif (np.shape(spl_p_1)[1]==0) & (np.shape(spl_p_2)[1]>0):
                    dists = np.linalg.norm(spl_p_2.T - point_eq.reshape(1,-1),axis=1)
                    index = np.argmin(dists)
                    point_eq = spl_p_2[:,index]
                    t_eq = spl_t_2[index]
                    penetrated_wall = 2
                # intersection with both WALL 1 and 2
                else:
                    dists_1 = np.linalg.norm(spl_p_1.T - point_eq.reshape(1,-1),axis=1)
                    index_1 = np.argmin(dists_1)
                    dists_2 = np.linalg.norm(spl_p_2.T - point_eq.reshape(1,-1),axis=1)
                    index_2 = np.argmin(dists_2)
                    if dists_1[index_1]<dists_2[index_2]:
                        point_eq = spl_p_1[:,index_1]
                        t_eq = spl_t_1[index_1]
                        penetrated_wall = 1
                    else:
                        point_eq = spl_p_2[:,index_2]
                        t_eq = spl_t_2[index_2]
                        penetrated_wall = 2
            # no intersection, thus no penetration
            else:
                point_eq = np.copy(point_cur)
                PENETRATION = False

    if not PENETRATION:
        points = [plt.plot([point_cur[0]],[point_cur[1]],marker='+',markersize=8,color='g')]
    else:
        points = [plt.plot([point_cur[0]],[point_cur[1]],marker='+',markersize=8,color='r')]
    points.append(plt.plot([point_eq[0]],[point_eq[1]],marker='+',markersize=8,color='b'))
    dspl_msg = "PENETRATION" if PENETRATION else "NOT PENETRATION"
    print(dspl_msg, end='\r')
