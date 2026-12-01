"""V4 local refinement around the existing highest-scoring grasp pixel."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cupgraph_clip_graspcritic.inference import Predictor as ClipPredictor
from experiments.cupgraph_graspcritic_v2.inference import (
    WORKSPACE_HIGH, WORKSPACE_LOW, _sensor_cloud, candidate_command, critic_probabilities,
    generate_handle_candidates, pixel_to_world,
)
from experiments.cupgraph_grasp_contact.inference import contact_features, handle_batch, observed_clouds

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
BASELINE = ROOT / "weights/cupgraph_clip_top_graspcritic.pth"
OFFSETS = tuple((dx*step,dy*step) for step in (1,2,3) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))


def nearest_candidates(anchor, obs, scene, cup, probs, views, boxes, config, prior):
    prediction = anchor["prediction"]
    view = prediction["selected_view"]
    index = views.index(view)
    x0,y0,x1,y1 = boxes[index]
    p = F.interpolate(probs[index][None].float(), size=(y1-y0,x1-x0),
                      mode="bilinear",align_corners=False)[0,2]
    interior = F.avg_pool2d(p[None,None],5,stride=1,padding=2)[0,0].cpu().numpy()
    p = p.cpu().numpy()
    geometry = obs[view]["geometry"]
    origin = prediction["pixel_uv"]
    scene_cloud = _sensor_cloud(obs[view])
    result = [anchor]
    for du,dv in OFFSETS:
        u,v = origin[0]+du,origin[1]+dv
        if not (x0 <= u < x1 and y0 <= v < y1):
            continue
        prob = float(p[v-y0,u-x0])
        depth = geometry["depth_m"][v,u]
        if (prob < config["min_probability"] or not geometry["depth_valid"][v,u]
                or not np.isfinite(depth) or depth <= 0):
            continue
        point = pixel_to_world(np.asarray([u,v]),np.asarray(depth),geometry)
        if not ((point >= WORKSPACE_LOW+.006) & (point <= WORKSPACE_HIGH-.006)).all():
            continue
        gap = np.linalg.norm(point[:2]-cup["center_xy_m"])-cup["radius_m"]
        if not (.022 < point[2] < .18 and config["radial_clearance_m"] < gap < config["region_margin_m"]):
            continue
        if any(other["candidate_id"] != cup["candidate_id"] and
               np.linalg.norm(point[:2]-other["center_xy_m"]) <= other["radius_m"]+.006
               for other in scene["cups"]):
            continue
        score = prob * math.sqrt(float(interior[v-y0,u-x0]))
        if prior:
            distance = ((point[2]-prior["z_mean_m"])/prior["z_std_m"])**2 + (
                        (gap-prior["gap_mean_m"])/prior["gap_std_m"])**2
            score *= .5+.5*math.exp(-.5*distance)
        command,_ = candidate_command(obs[view],[u,v],point,scene_cloud)
        result.append({"offset":[du,dv], "legacy_score":score, "command":command,
                       "prediction":{"status":"PICK","selected_view":view,"pixel_uv":[u,v],
                                     "world_xyz_m":point.tolist(),"candidate_id":cup["candidate_id"],
                                     "handle_probability":prob}})
    return result


def local_features(candidates, clouds, cup):
    geometry = contact_features(candidates, clouds, cup)
    # The shared command can move or rotate substantially with small pixel shifts.
    # Raw pose is public and helps learn position- and yaw-dependent execution risk.
    extra = []
    for p in candidates:
        cmd = p["command"]
        qx,qy = cmd["quaternion_xyzw"][:2]
        x,y,z = cmd["position_world"]
        extra.append([x,y,z,2*qx*qy, qy*qy-qx*qx, math.hypot(x,y)])
    return np.c_[geometry,np.asarray(extra,dtype=np.float32)]


def select_local(hold, contact, policy):
    if len(hold)<2 or hold[0]>policy["max_original_hold"]:
        return 0
    score=(1-policy["contact_weight"])*hold+policy["contact_weight"]*contact
    eligible=(hold>=policy["min_alternate_hold"]) & (contact-contact[0]>=policy["min_contact_gain"])
    eligible[0]=False
    idx=int(np.argmax(np.where(eligible,score,-np.inf)))
    if eligible[idx] and score[idx]-score[0]>=policy["min_gain"]:
        return idx
    return 0


class Predictor(ClipPredictor):
    def __init__(self,checkpoint=None,device="cpu",*,ranker_path=None):
        checkpoint=BASELINE if checkpoint is None else Path(checkpoint)
        super().__init__(checkpoint,device,policy_path=checkpoint.parent/"cupgraph_clip_top_policy.json",
                         grasp_modes=("ungated",))
        ranker_path=checkpoint.parent/"v4_ranker.pth" if ranker_path is None else Path(ranker_path)
        self.ranker=torch.load(ranker_path,map_location="cpu",weights_only=True)
        if self.ranker["schema"]!="cupgraph_grasp_v4":
            raise ValueError("Expected a V4 ranker")
        self.last_rank={}

    @torch.inference_mode()
    def grasp(self,obs,scene,cup):
        probs,views,boxes=handle_batch(self,obs,scene,cup)
        if probs is None:
            return {"status":"NO_PICK","reason":"Selected cup has no observed handle search region"},[],{}
        config=self.config["handle"]
        original=generate_handle_candidates(probs,views,boxes,obs,scene,cup,config,self.prior,
                                             self.critic["proposal_config"])
        if not original:
            return {"status":"NO_PICK","reason":"Selected cup has no valid handle surface candidate"},[],{}
        old_scores=critic_probabilities([c["features"] for c in original],self.critic)
        index=int(np.argmax(old_scores+1e-5*np.asarray([c["legacy_score"] for c in original])))
        anchor=original[index]
        clouds=observed_clouds(scene,cup,probs,views,boxes)
        policy=self.ranker["policy"]
        origin_features=local_features([anchor],clouds,cup)
        initial=critic_probabilities(origin_features,self.ranker["hold"])[0]
        pool=[anchor]
        if policy["enabled"] and initial<=policy["max_original_hold"]:
            pool=nearest_candidates(anchor,obs,scene,cup,probs,views,boxes,config,self.prior)
        x=local_features(pool,clouds,cup) if len(pool)>1 else origin_features
        hold=critic_probabilities(x,self.ranker["hold"])
        contact=critic_probabilities(x,self.ranker["contact"])
        i=select_local(hold,contact,policy) if policy["enabled"] else 0
        p=pool[i]
        self.last_rank={"candidate_count":len(pool),"original_index":0,"chosen_index":i,
                        "original":anchor["prediction"],"chosen":p["prediction"],
                        "original_hold":float(hold[0]),"chosen_hold":float(hold[i]),
                        "original_contact":float(contact[0]),"chosen_contact":float(contact[i])}
        details=[{"view":a["prediction"]["selected_view"],"pixel_uv":a["prediction"]["pixel_uv"],
                  "hold":float(hold[j]),"contact":float(contact[j])} for j,a in enumerate(pool)]
        return dict(p["prediction"]),details,{}

    def predict(self,obs,request):
        self.last_rank={}
        pred=super().predict(obs,request)
        return {k:pred[k] for k in ("status","selected_view","pixel_uv","world_xyz_m")} if pred["status"]=="PICK" else pred
