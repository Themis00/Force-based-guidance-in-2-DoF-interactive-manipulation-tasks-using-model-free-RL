#!/usr/bin/env python3

"""
Spline-based track operations
"""

import numpy as np
from scipy import interpolate, optimize
from matplotlib import pyplot as plt
import pickle

def compute_tangent(tck,t):
    # tangent of splines, vector travels from t=0 to t=1
    vec = np.asarray(interpolate.splev(t, tck, der=1),np.float64).reshape(2,-1)
    return vec/np.linalg.norm(vec,axis=0) # (2 x n)

def compute_normal(tck,t,normal_dir):
    tan_vec = compute_tangent(tck,t)
    normal_vec = np.array([normal_dir[0]*tan_vec[1], normal_dir[1]*tan_vec[0]])
    return normal_vec # (2 x n)

def distance_func(tck,t,point):
    # Function to compute the distance between the spline and the given point
    spl_p = np.asarray(interpolate.splev(t, tck),np.float64)
    return np.linalg.norm( spl_p.reshape(-1) - point.reshape(-1) )

def local_closest_func(tck,point,t0=0.5):
    dist_func = lambda t: distance_func(tck, t, point)
    # initial_t_guess = 0.5
    result = optimize.minimize(dist_func, t0, bounds=[(0, 1)])
    closest_t = result.x[0]
    closest_p = np.asarray(interpolate.splev(closest_t, tck),np.float64)
    return closest_p,closest_t

def global_closest_func(tck,point,res=1000):
    u = np.linspace(0.0,1.0,res+1)
    wall_x, wall_y = interpolate.splev(u, tck)
    wall = np.transpose(np.vstack((wall_x,wall_y)))
    index = np.argmin( np.linalg.norm(point-wall,axis=1) )
    t0 = u[index]
    closest_p,closest_t = local_closest_func(tck,point,t0)
    return closest_p,closest_t

def find_spline_points_with_line(tck,p0,p1,tol=0.1):
    # Find all points on the spline that pass through x0
    
    # definition of the line's coefficients
    a = (p1[1] - p0[1]) / (p1[0] - p0[0])
    b = p0[1] - a * p0[0]
    
    # Function to compute the difference between the x-coordinate of the spline and x0
    t_values = np.linspace(0, 1, 1000)
    x_values,y_values = np.asarray(interpolate.splev(t_values,tck),np.float64)
    
    # Iterate over the parameter values to find roots
    root_func = np.vectorize( lambda t: interpolate.splev(t, tck)[1] - a*interpolate.splev(t, tck)[0] - b )
    mask = (np.abs(y_values - a*x_values-b) < tol)
    t_values = t_values[mask]
    if np.shape(t_values)[0]>0:
        try:
            t_all = optimize.newton(root_func, t_values)
        except RuntimeError:
            print("Failed to converge")
    
        t_all = np.round(t_all,4)
        t_all = np.unique(t_all)
        mask_t = (t_all >= 0.0) & (t_all <= 1.0)
        t_all = t_all[mask_t]

        points = np.asarray(interpolate.splev(t_all,tck),np.float64)
        mask_p = (points[1] - a*points[0] - b <= 0.001)
        points = points[:,mask_p]
        t_all = t_all[mask_p]

        if np.abs(a)<1.0:    
            if p0[0]<p1[0]:
                mask_ls = (points[0] >= p0[0]) & (points[0] <= p1[0])
            else:
                mask_ls = (points[0] >= p1[0]) & (points[0] <= p0[0])
        else:
            if p0[1]<p1[1]:
                mask_ls = (points[1] >= p0[1]) & (points[1] <= p1[1])
            else:
                mask_ls = (points[1] >= p1[1]) & (points[1] <= p0[1])
        points = points[:,mask_ls]
        t_all = t_all[mask_ls]
    
    else:
        points = []
        t_all = []

    return np.array(points).reshape(2,-1),np.array(t_all)