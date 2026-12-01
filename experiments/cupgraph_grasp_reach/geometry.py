"""Score visible surface support at the arm's reached pose."""

import math

import numpy as np


def jaw_overlap(points, half_open, padding):
    x,y,z=points.T
    near=(np.abs(x)<=.0105+padding)&(z>=-.0465-padding)&(z<=.00725+padding)
    band=near&(np.abs(y)<=half_open+padding)
    left=y[band&(y>=.002)]
    right=-y[band&(y<=-.002)]
    dl=float(np.quantile(left,.8)) if left.size else 0.
    dr=float(np.quantile(right,.8)) if right.size else 0.
    return [math.log1p(left.size),math.log1p(right.size),float(bool(left.size and right.size)),
            dl,dr,abs(dl-dr),math.log1p(int(band.sum()))]


def occupancy(points,half_open,pad):
    x,y,z=points.T
    open_jaw=(np.abs(x)<.0105+pad)&(z>-.0465-pad)&(z<.00725+pad)
    open_jaw &= (np.abs(y)>half_open-pad)&(np.abs(y)<half_open+.0264+pad)
    palm=(np.abs(x)<.03164+pad)&(np.abs(y)<.104+pad)&(z>-.131-pad)&(z<-.039+pad)
    return math.log1p(int(open_jaw.sum())),math.log1p(int(palm.sum()))


def features_for(candidate,clouds,probe):
    cmd=candidate["command"]
    swept,closed,dynamics=probe.probe(cmd)
    close_xyz,close_r,_=closed
    before_xyz,before_r,_=swept[-1]
    measured=np.asarray(candidate["prediction"]["world_xyz_m"])
    goal=np.asarray(cmd["position_world"])
    world,body,handle=clouds
    opening=cmd["opening_m"]/2
    before_handle=(handle-before_xyz)@before_r
    closed_handle=(handle-close_xyz)@close_r
    before_body=(body-before_xyz)@before_r
    closed_body=(body-close_xyz)@close_r
    delta=(measured-close_xyz)@close_r
    goal_yaw=cmd["quaternion_xyzw"][:2]
    v=[*dynamics,*goal,*goal_yaw,*delta,float(goal[2]-measured[2]),candidate["prediction"]["handle_probability"]]
    for margin in (0.,.006,.012):
        v.extend(jaw_overlap(before_handle,opening,margin))
        v.extend(jaw_overlap(closed_handle,opening,margin))
        v.extend(jaw_overlap(closed_body,opening,margin)[:2])
        v.extend(occupancy(before_body,opening,margin))
    along=np.asarray([occupancy((world-xyz)@r,opening,.003) for xyz,r,_ in swept])
    v.extend(along.max(0))
    v.extend(along[-1])
    features=np.asarray(v,dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite observed arm / handle features")
    return features
