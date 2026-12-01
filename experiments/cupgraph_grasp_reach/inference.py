"""Use a public RGB-D scene and an empty-arm reach probe to select a stable lift."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.cupgraph_clip_graspcritic.inference import Predictor as ClipPredictor
from experiments.cupgraph_grasp_contact.inference import handle_batch, observed_clouds
from experiments.cupgraph_grasp_reach.arm_probe import ArmProbe
from experiments.cupgraph_grasp_reach.geometry import features_for
from experiments.cupgraph_grasp_v4.inference import nearest_candidates
from experiments.cupgraph_graspcritic_v2.inference import critic_probabilities,generate_handle_candidates
from experiments.cupgraph_sam_depth.inference import HandleSAM,add_proposals,map_views

EXP=Path(__file__).resolve().parent
ROOT=EXP.parents[1]
BASELINE=ROOT/"weights/cupgraph_clip_top_graspcritic.pth"


def choose(hold,policy):
    if len(hold)<2 or not policy["enabled"] or hold[0]>policy["max_original"]:
        return 0
    idx=1+int(np.argmax(hold[1:]))
    if hold[idx]>=policy["min_replacement"] and hold[idx]-hold[0]>=policy["margin"]:
        return idx
    return 0


def key_of(candidate):
    p=candidate["prediction"]
    return p["selected_view"],tuple(p["pixel_uv"])


def baseline_order(original,critic):
    p=critic_probabilities([a["features"] for a in original],critic)
    r=p+1e-5*np.asarray([a["legacy_score"] for a in original])
    return np.argsort(-r,kind="stable")


def merge_candidates(ordered,micro,sam):
    result=[]
    seen=set()
    for candidates in (ordered,micro,sam):
        for c in candidates:
            key=key_of(c)
            if key not in seen:
                seen.add(key)
                result.append(c)
    return result


class Predictor(ClipPredictor):
    def __init__(self,checkpoint=None,device="cpu",*,ranker_path=None):
        checkpoint=BASELINE if checkpoint is None else Path(checkpoint)
        super().__init__(checkpoint,device,policy_path=checkpoint.parent/"cupgraph_clip_top_policy.json",
                         grasp_modes=("ungated",))
        path=checkpoint.parent/"reach_ranker.pth" if ranker_path is None else Path(ranker_path)
        self.rank=torch.load(path,map_location="cpu",weights_only=True)
        if self.rank["schema"]!="cupgraph_grasp_reach_v1":
            raise ValueError("Unexpected reach checkpoint")
        self.arm=ArmProbe(self.rank["train_base_prior"])
        self.guide=None
        self.last_rank={}

    def close(self):
        self.arm.close()

    @torch.inference_mode()
    def grasp(self,obs,scene,cup):
        probs,views,boxes=handle_batch(self,obs,scene,cup)
        if probs is None:
            return {"status":"NO_PICK","reason":"Selected cup has no observed handle search region"},[],{}
        cfg=self.config["handle"]
        original=generate_handle_candidates(probs,views,boxes,obs,scene,cup,cfg,self.prior,
                                             self.critic["proposal_config"])
        if not original:
            return {"status":"NO_PICK","reason":"Selected cup has no valid handle surface candidate"},[],{}
        order=baseline_order(original,self.critic)
        anchor=original[order[0]]
        clouds=observed_clouds(scene,cup,probs,views,boxes)
        initial=features_for(anchor,clouds,self.arm)
        old=float(critic_probabilities(initial[None],self.rank["hold"])[0])
        policy=self.rank["policy"]
        pool=[anchor]
        hold=np.asarray([old])
        if policy["enabled"] and old<=policy["max_original"]:
            ordered=[original[n] for n in order[:1+self.rank["original_alternates"]]]
            micro=nearest_candidates(anchor,obs,scene,cup,probs,views,boxes,cfg,self.prior)
            sam_cfg=self.rank["sam_config"]
            if self.guide is None:
                self.guide=HandleSAM(self.device,sam_cfg)
            maps=map_views(self.guide,obs,scene,cup,views,boxes,probs,cfg)
            sam=add_proposals(obs,scene,cup,maps,original,sam_cfg)
            pool=merge_candidates(ordered,micro,sam)
            x=np.stack([initial]+[features_for(c,clouds,self.arm) for c in pool[1:]])
            hold=critic_probabilities(x,self.rank["hold"])
        picked=choose(hold,policy)
        candidate=pool[picked]
        self.last_rank={"candidate_count":len(pool),"original_index":0,"chosen_index":picked,
                        "original":anchor["prediction"],"chosen":candidate["prediction"],
                        "original_hold":old,"chosen_hold":float(hold[picked]),
                        "anchor_reach_error_m":float(initial[0]),"selected_sam":bool(candidate.get("sam_proposal",False))}
        return dict(candidate["prediction"]),[],{}

    def predict(self,obs,request):
        self.last_rank={}
        pred=super().predict(obs,request)
        return {k:pred[k] for k in ("status","selected_view","pixel_uv","world_xyz_m")} if pred["status"]=="PICK" else pred
