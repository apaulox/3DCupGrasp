"""Diverse handle proposals and a TRAIN-outcome critic. Public inference only."""
import math

SELECTOR_VERSION = "cupgraph_graspcritic_v2"
PROPOSAL_CONFIG = {"per_view_candidates": 8, "min_separation_m": .004}
_CRITIC_ARRAY_CACHE = {}


def _sensor_cloud(observation):
    g = observation["geometry"]
    z, valid = np.asarray(g["depth_m"]), np.asarray(g["depth_valid"], bool)
    yy, xx = np.mgrid[0:z.shape[0]:2, 0:z.shape[1]:2]
    keep = valid[yy, xx] & np.isfinite(z[yy, xx]) & (z[yy, xx] > 0)
    return unproject_pixels(np.c_[xx[keep], yy[keep]], z[yy[keep], xx[keep]], g)


def candidate_command(observation, pixel, point, cloud=None):
    """Reproduce the shared PUBLIC depth-to-pose policy without importing robot code."""
    point = np.asarray(point, np.float64)
    g = observation["geometry"]
    packet = {"depth_m": g["depth_m"], "depth_valid": g["depth_valid"],
              "camera": {k:g[k] for k in ("K", "camera_to_world")}}
    normal = np.asarray(g["camera_to_world"], float)[:3, 3] - point
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    try:
        normal = local_surface_normal(packet, pixel)
    except ValueError:
        pass
    position = point - .004*normal
    cloud = _sensor_cloud(observation) if cloud is None else cloud
    selected = ((cloud[:,2] > .02) & (cloud[:,2] < .18)
                & (np.abs(cloud[:,2]-point[2]) < .065)
                & (np.linalg.norm(cloud[:,:2]-point[:2], axis=1) < POLICY["neighbour_radius_m"]))
    fit = fit_circle_near_point(cloud[selected,:2], point[:2])
    angle, raised, top, gap = math.pi, False, 0., 0.
    quaternion = [0., -1., 0., 0.]
    if fit is not None:
        radial = position[:2] - fit["centre_xy_m"]
        if np.linalg.norm(radial) >= .02:
            angle = math.atan2(radial[1],radial[0])
            quaternion = [math.sin(angle/2),-math.cos(angle/2),0.,0.]
        gap = float(np.linalg.norm(radial)-fit["radius_m"])
        if gap <= .0316158+.003:
            near = np.linalg.norm(cloud[:,:2]-fit["centre_xy_m"],axis=1) <= fit["radius_m"]+.008
            near &= (cloud[:,2] > .02) & (cloud[:,2] < .20)
            if int(near.sum()) >= 30:
                top = float(np.quantile(cloud[near,2],.99))
                original_z = float(position[2])
                target_z = max(original_z,min(original_z+.04,top-.0390378+.003))
                if target_z-original_z >= .010:
                    position[2] = target_z; raised = True
    command = {"position_world":position.tolist(),"quaternion_xyzw":quaternion,
               "opening_m":.08,"approach_distance_m":.16}
    return command, {"normal":normal,"fit":fit,"angle":angle,"raised":raised,"top":top,"gap":gap}


def candidate_features(observations, scene, cup, view, pixel, point, confidence, interior, score, command, pose):
    g = observations[view]["geometry"]
    camera = np.asarray(g["camera_to_world"],float)[:3,3]
    centre = np.asarray(cup["center_xy_m"])
    point = np.asarray(point,float); position = np.asarray(command["position_world"])
    relative = point[:2]-centre; radial = float(np.linalg.norm(relative))
    direction = relative/max(radial,1e-9)
    delta = camera-point; distance = float(np.linalg.norm(delta)); ray = delta/max(distance,1e-9)
    clearance = min([float(np.linalg.norm(point[:2]-c["center_xy_m"])-c["radius_m"])
                     for c in scene["cups"] if c["candidate_id"]!=cup["candidate_id"]] or [.5])
    fit = pose["fit"]
    fit_values = ([1.,*fit["centre_xy_m"],fit["radius_m"],fit["mean_inlier_residual_m"],
                   fit["support_points"]/max(fit["sample_points"],1)] if fit else [0.]*6)
    u,v = pixel; h,w = np.asarray(g["depth_m"]).shape
    patch = np.asarray(g["depth_m"])[max(0,v-2):v+3,max(0,u-2):u+3]
    good = np.asarray(g["depth_valid"])[max(0,v-2):v+3,max(0,u-2):u+3] & np.isfinite(patch) & (patch>0)
    values = [*point,*position,*pose["normal"],*centre,cup["radius_m"],*relative,radial,radial-cup["radius_m"],
              *direction,clearance,*camera,distance,*ray,u/max(w-1,1),v/max(h-1,1),
              confidence,interior,score,*fit_values,pose["gap"],float(pose["raised"]),
              position[2]-point[2],math.sin(pose["angle"]),math.cos(pose["angle"]),
              *command["quaternion_xyzw"][:2],pose["top"],float(good.mean()),
              float(np.std(patch[good])) if good.any() else 0.,
              *[float(view==x) for x in VIEWS]]
    features = np.asarray(values,np.float32)
    if not np.isfinite(features).all():raise ValueError("Non-finite public candidate features")
    return features.tolist()


def _diverse_indices(points, scores, count, separation):
    chosen = [int(np.argmax(scores))]
    # Cover several heights before farthest-point exploration of each measured surface.
    for low,high in [(.022,.045),(.045,.065),(.065,.09),(.09,.18)]:
        eligible = (points[:,2]>=low) & (points[:,2]<high)
        distance = np.linalg.norm(points[:,None]-points[chosen][None],axis=2).min(1)
        eligible &= distance>=separation
        if eligible.any():chosen.append(int(np.argmax(np.where(eligible,scores,-1))))
        if len(chosen)>=count:return chosen
    while len(chosen)<count:
        distance = np.linalg.norm(points[:,None]-points[chosen][None],axis=2).min(1)
        eligible = distance>=separation
        if not eligible.any():break
        utility = scores*np.minimum(distance/.015,1.)
        chosen.append(int(np.argmax(np.where(eligible,utility,-1))))
    return chosen


def generate_handle_candidates(probabilities, views, boxes, observations, scene, cup, config, prior, proposal=None):
    proposal = PROPOSAL_CONFIG if proposal is None else proposal
    candidates=[]
    for probability,view,bbox in zip(probabilities,views,boxes):
        x0,y0,x1,y1=bbox
        p=F.interpolate(probability[None].float(),size=(y1-y0,x1-x0),mode="bilinear",align_corners=False)[0,2]
        inside=F.avg_pool2d(p[None,None],5,stride=1,padding=2)[0,0]
        score=(p*inside.sqrt()).cpu().numpy(); confidence=p.cpu().numpy(); interior=inside.cpu().numpy()
        xyz,valid=scene["rasters"][view]; points=xyz[y0:y1,x0:x1]
        radial=np.linalg.norm(points[...,:2]-cup["center_xy_m"],axis=-1)
        keep=valid[y0:y1,x0:x1].copy() & (confidence>=config["min_probability"])
        keep &= ((points>=WORKSPACE_LOW+.006)&(points<=WORKSPACE_HIGH-.006)).all(-1)
        keep &= (points[...,2]>.022)&(points[...,2]<.18)
        keep &= (radial>cup["radius_m"]+config["radial_clearance_m"])&(radial<cup["radius_m"]+config["region_margin_m"])
        for other in scene["cups"]:
            if other["candidate_id"]!=cup["candidate_id"]:
                keep &= np.linalg.norm(points[...,:2]-other["center_xy_m"],axis=-1)>other["radius_m"]+.006
        if prior:
            zterm=((points[...,2]-prior["z_mean_m"])/prior["z_std_m"])**2
            gap=radial-cup["radius_m"]
            rterm=((gap-prior["gap_mean_m"])/prior["gap_std_m"])**2
            score *= .5+.5*np.exp(-.5*(zterm+rterm))
        vv,uu=np.nonzero(keep)
        if not len(uu):continue
        indices=_diverse_indices(points[vv,uu],score[vv,uu],proposal["per_view_candidates"],proposal["min_separation_m"])
        cloud=_sensor_cloud(observations[view]); g=observations[view]["geometry"]
        for rank,index in enumerate(indices):
            u,v=int(uu[index]),int(vv[index]); pixel=[u+x0,v+y0]
            point=pixel_to_world(np.asarray(pixel),np.asarray(g["depth_m"][pixel[1],pixel[0]]),g)
            command,pose=candidate_command(observations[view],pixel,point,cloud)
            features=candidate_features(observations,scene,cup,view,pixel,point,float(confidence[v,u]),
                float(interior[v,u]),float(score[v,u]),command,pose)
            candidates.append({"prediction":{"status":"PICK","selected_view":view,"pixel_uv":pixel,
                "world_xyz_m":point.tolist(),"candidate_id":cup["candidate_id"],"handle_probability":float(confidence[v,u])},
                "legacy_score":float(score[v,u]),"view_proposal_rank":rank,"features":features,"command":command})
    if candidates:
        legacy=max(range(len(candidates)),key=lambda i:candidates[i]["legacy_score"])
        for i,c in enumerate(candidates):c["is_legacy"]=i==legacy
    return candidates


def critic_probabilities(features, pack):
    x=np.asarray(features,np.float32)
    key=id(pack)
    if key not in _CRITIC_ARRAY_CACHE:
        arrays=[]
        for tree in pack["trees"]:
            arrays.append({k:(v.numpy() if torch.is_tensor(v) else np.asarray(v)) for k,v in tree.items()})
        _CRITIC_ARRAY_CACHE[key]=(pack,arrays)
    trees=_CRITIC_ARRAY_CACHE[key][1]
    if pack["kind"]=="extra_trees":
        result=np.zeros(len(x),np.float64)
        for tree in trees:
            nodes=np.zeros(len(x),np.int64)
            for _ in range(int(pack["max_depth"])+1):
                active=tree["feature"][nodes]>=0
                if not active.any():break
                rows=np.flatnonzero(active); n=nodes[rows]; f=tree["feature"][n]
                nodes[rows]=np.where(x[rows,f]<=tree["threshold"][n],tree["left"][n],tree["right"][n])
            result+=tree["probability"][nodes]
        return (result/len(trees)).astype(np.float32)
    raw=np.full(len(x),pack["bias"],np.float64)
    for tree in trees:
        nodes=np.zeros(len(x),np.int64)
        for _ in range(int(pack["max_depth"])+1):
            active=~tree["leaf"][nodes].astype(bool)
            if not active.any():break
            rows=np.flatnonzero(active);n=nodes[rows];f=tree["feature"][n]
            nodes[rows]=np.where(x[rows,f]<=tree["threshold"][n],tree["left"][n],tree["right"][n])
        raw+=tree["value"][nodes]
    return (1/(1+np.exp(-np.clip(raw,-60,60)))).astype(np.float32)


def rank_candidates(candidates,critic):
    legacy=next(i for i,c in enumerate(candidates) if c["is_legacy"])
    if critic is None:return legacy,np.zeros(len(candidates),np.float32)
    probabilities=critic_probabilities([c["features"] for c in candidates],critic)
    best=int(np.argmax(probabilities+np.asarray([c["legacy_score"] for c in candidates])*1e-5))
    rule=critic["selection_rule"]
    if (not rule.get("enabled",True) or probabilities[legacy]>=rule["legacy_safe_probability"]
        or probabilities[best]<rule["min_probability"]
        or probabilities[best]-probabilities[legacy]<rule["margin"]):best=legacy
    return best,probabilities


def choose_handle(probabilities, views, boxes, observations, scene, cup, config, prior, critic=None):
    proposal=critic.get('proposal_config',PROPOSAL_CONFIG) if critic is not None else PROPOSAL_CONFIG
    candidates=generate_handle_candidates(probabilities,views,boxes,observations,scene,cup,config,prior,proposal)
    if not candidates:
        return {"status":"NO_PICK","reason":"Selected cup has no valid handle surface candidate"},[]
    best,success=rank_candidates(candidates,critic)
    details=[{"view":c["prediction"]["selected_view"],"pixel_uv":c["prediction"]["pixel_uv"],
              "world_xyz_m":c["prediction"]["world_xyz_m"],"legacy_score":c["legacy_score"],
              "predicted_grasp_success":float(success[i]),"is_legacy":c["is_legacy"],"selected":i==best}
             for i,c in enumerate(candidates)]
    prediction=dict(candidates[best]["prediction"])
    prediction.update(selector_version=SELECTOR_VERSION,grasp_success_probability=float(success[best]),
                      legacy_handle_score=candidates[best]["legacy_score"])
    return prediction,details
