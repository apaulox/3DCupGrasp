"""Handlenet-prompted MobileSAM proposals with metric RGB-D checks."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cupgraph_clip_graspcritic.inference import Predictor as ClipPredictor
from experiments.cupgraph_graspcritic_v2.inference import (
    VIEWS, WORKSPACE_LOW, WORKSPACE_HIGH, handle_bbox, handle_input, pixel_to_world, world_to_pixel,
    generate_handle_candidates, candidate_command, candidate_features, _sensor_cloud, critic_probabilities,
)

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
FOUNDATION = EXP.parent / "cupgraph_foundation"
CLIP_RUN = EXP.parent / "cupgraph_clip_graspcritic/runs/20261130_202613_573950"
SELECTOR = "cupgraph_sam_depth"


def prepare_handles(model, obs, scene, cup):
    cfg = model.config["handle"]
    views, boxes, crops = [], [], []
    for view in VIEWS:
        box = handle_bbox(scene, cup, view, cfg["region_margin_m"])
        if box:
            image, _ = handle_input(obs[view], scene, cup, view, box, cfg["crop_size"])
            views.append(view)
            boxes.append(box)
            crops.append(image)
    if not crops:
        return [], [], None
    return views, boxes, model.handle(torch.stack(crops).to(model.device)).softmax(1)


def eligible_depth(scene, cup, view, box, config):
    x0, y0, x1, y1 = box
    xyz, valid = scene["rasters"][view]
    points = xyz[y0:y1, x0:x1]
    radial = np.linalg.norm(points[..., :2]-np.asarray(cup["center_xy_m"]), axis=-1)
    keep = valid[y0:y1, x0:x1].copy()
    keep &= ((points >= WORKSPACE_LOW+.006) & (points <= WORKSPACE_HIGH-.006)).all(-1)
    keep &= (points[...,2] > .022) & (points[...,2] < .18)
    keep &= radial > cup["radius_m"] + config["radial_clearance_m"]
    keep &= radial < cup["radius_m"] + config["region_margin_m"]
    for other in scene["cups"]:
        if other["candidate_id"] != cup["candidate_id"]:
            keep &= np.linalg.norm(points[..., :2]-other["center_xy_m"], axis=-1) > other["radius_m"]+.006
    return points, keep


class HandleSAM:
    def __init__(self, device, config):
        dependencies = str(FOUNDATION / "deps")
        if dependencies not in sys.path:
            sys.path.insert(0, dependencies)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(FOUNDATION / "cache"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_TELEMETRY", "false")
        import cv2
        from ultralytics import SAM, settings

        settings.update({"sync": False})
        self.cv2 = cv2
        self.device = str(device)
        weight = ROOT / config["sam_weight"]
        if not weight.is_file():
            raise FileNotFoundError(weight)
        self.model = SAM(weight)
        self.config = config

    @torch.inference_mode()
    def mask(self, rgb, confidence, body, keep):
        cv2 = self.cv2
        seed_domain = keep & (confidence >= self.config["seed_probability"])
        if seed_domain.sum() < 12:
            return None, {"state":"no_handlenet_seed"}
        # Choose a coherent high-confidence part as SAM foreground evidence.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(seed_domain.astype("uint8"), connectivity=8)
        if count <= 1:
            return None, {"state":"no_seed_component"}
        label = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        core = labels == label
        yy, xx = core.nonzero()
        if len(yy) < 12:
            return None, {"state":"small_seed_component"}
        distance = cv2.distanceTransform(core.astype("uint8"), cv2.DIST_L2, 5)
        rank = np.where(core, confidence + np.minimum(distance, 9.)*.03, -np.inf)
        coords = np.column_stack([xx, yy])
        chosen = [coords[int(rank[yy, xx].argmax())]]
        for _ in range(2):
            separation = np.linalg.norm(coords[:,None]-np.asarray(chosen)[None], axis=-1).min(1)
            if separation.max() < 5:
                break
            chosen.append(coords[int((separation * confidence[yy,xx]).argmax())])
        margin = 7
        x0,y0 = max(0,int(xx.min())-margin),max(0,int(yy.min())-margin)
        x1,y1 = min(rgb.shape[1]-1,int(xx.max())+margin),min(rgb.shape[0]-1,int(yy.max())+margin)
        prompts = [list(map(int,q)) for q in chosen]
        signs = [1] * len(prompts)
        negative_domain = np.zeros_like(keep)
        negative_domain[y0:y1+1,x0:x1+1] = True
        negative_domain &= (body > .75) & (confidence < .15)
        if negative_domain.any():
            y,x=np.unravel_index(np.where(negative_domain,body,-np.inf).argmax(),body.shape)
            prompts.append([int(x),int(y)])
            signs.append(0)
        # A low-probability gap within the tight box acts as background evidence.
        bg = negative_domain.copy()
        bg[:] = False
        bg[y0:y1+1,x0:x1+1] = True
        bg &= (confidence < .025) & (body < .2) & ~keep
        if bg.any():
            y,x=np.unravel_index(np.where(bg,distance,-np.inf).argmax(),body.shape)
            prompts.append([int(x),int(y)])
            signs.append(0)
        bgr=np.ascontiguousarray(rgb[...,::-1])
        response=self.model.predict(bgr, bboxes=[[x0,y0,x1,y1]], points=[prompts], labels=[signs],
                                    conf=.05,device=self.device,verbose=False)[0]
        if response.masks is None or len(response.masks.data)==0:
            return None, {"state":"sam_empty"}
        raw=response.masks.data[0].cpu().numpy().astype(bool)
        if raw.shape != keep.shape:
            raw=cv2.resize(raw.astype("uint8"),(keep.shape[1],keep.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
        overlap=float((raw & core).sum()/core.sum())
        merged=raw & keep
        if overlap < self.config["min_seed_coverage"] or merged.sum() < 12 or merged.sum() > 5*seed_domain.sum():
            return None, {"state":"reject_mask","seed_coverage":overlap}
        _,parts=cv2.connectedComponents(merged.astype("uint8"),connectivity=8)
        touched=np.unique(parts[core & merged])
        mask=np.isin(parts,touched[touched>0])
        if mask.sum() < 12:
            return None, {"state":"reject_depth_component","seed_coverage":overlap}
        return mask, {"state":"accepted","seed_coverage":overlap,"pixels":int(mask.sum()),
                      "prompts":prompts,"prompt_labels":signs,"sam_box":[x0,y0,x1,y1]}


def map_views(guide, obs, scene, cup, views, boxes, probabilities, handle_config):
    maps={}
    for view,box,prob in zip(views,boxes,probabilities):
        x0,y0,x1,y1=box
        p=F.interpolate(prob[None].float(),size=(y1-y0,x1-x0),mode="bilinear",align_corners=False)[0].cpu().numpy()
        xyz,keep=eligible_depth(scene,cup,view,box,handle_config)
        rgb=obs[view]["rgb"][y0:y1,x0:x1]
        mask,debug=guide.mask(rgb,p[2],p[1],keep)
        edge=guide.cv2.distanceTransform(mask.astype("uint8"),guide.cv2.DIST_L2,5) if mask is not None else np.zeros_like(p[2])
        maps[view]={"box":box,"xyz":xyz,"keep":keep,"hand":p[2],"body":p[1],"mask":mask,"edge":edge,"debug":debug}
    return maps


def add_proposals(obs, scene, cup, maps, existing, config):
    """Only use measured, depth-valid mask pixels outside the cup body."""
    results=[]
    used={(c["prediction"]["selected_view"],*c["prediction"]["pixel_uv"]) for c in existing}
    for view,entry in maps.items():
        mask=entry["mask"]
        if mask is None:
            continue
        x0,y0,x1,y1=entry["box"]
        p,xyz,edge=entry["hand"],entry["xyz"],entry["edge"]
        score=.55*p+.45*np.minimum(edge/8,1)
        chosen=[]
        z=xyz[...,2]
        # Wider coverage along handle height, including thin lower and upper sections.
        zones=[(.022,.043),(.043,.064),(.064,.087),(.087,.18)]
        probes=[]
        for low,high in zones:
            valid=mask & (z>=low) & (z<high)
            pixels=np.argwhere(valid)
            if len(pixels):
                y,x=pixels[int(np.argmax(score[valid]))]
                probes.append((float(score[y,x]),int(y),int(x)))
        remainder=np.argwhere(mask)
        descending=np.argsort(-score[mask],kind="stable")
        probes.extend((float(score[y,x]),int(y),int(x)) for y,x in remainder[descending[:100]])
        cloud=None
        for score_value,y,x in probes:
            u,v=x+x0,y+y0
            if (view,u,v) in used:
                continue
            point=xyz[y,x]
            if chosen and min(np.linalg.norm(point-q) for q in chosen)<.005:
                continue
            if cloud is None:
                cloud=_sensor_cloud(obs[view])
            geom=obs[view]["geometry"]
            world=pixel_to_world(np.array([u,v]),np.asarray(geom["depth_m"][v,u]),geom)
            command,pose=candidate_command(obs[view],[u,v],world,cloud)
            patch=p[max(0,y-2):y+3,max(0,x-2):x+3]
            interior=float(patch.mean())
            legacy=float(float(p[y,x])*interior**.5)
            features=candidate_features(obs,scene,cup,view,[u,v],world,float(p[y,x]),interior,legacy,command,pose)
            results.append({"prediction":{"status":"PICK","selected_view":view,"pixel_uv":[u,v],
                "world_xyz_m":world.tolist(),"candidate_id":cup["candidate_id"],"handle_probability":float(p[y,x])},
                "legacy_score":legacy,"is_legacy":False,"features":features,"command":command,
                "proposal_quality":score_value,"sam_proposal":True})
            used.add((view,u,v))
            chosen.append(point)
            if len(chosen)>=config["extra_per_view"]:
                break
    results.sort(key=lambda p:p["proposal_quality"],reverse=True)
    return results[:config["extra_per_request"]]


def features_for(obs, maps, candidate):
    pred=candidate["prediction"]
    current=pred["selected_view"]
    u,v=pred["pixel_uv"]
    world=np.array(pred["world_xyz_m"],dtype=float)
    entry=maps[current]
    x,y=u-entry["box"][0],v-entry["box"][1]
    mask=entry["mask"]
    accepted=mask is not None
    membership=bool(accepted and mask[y,x])
    patch=entry["xyz"][max(0,y-3):y+4,max(0,x-3):x+4]
    valid=entry["keep"][max(0,y-3):y+4,max(0,x-3):x+4]
    support=float((valid & (np.linalg.norm(patch-world,axis=-1)<.008)).mean())
    n_match=n_sam=0
    for view,other in maps.items():
        if current==view:
            continue
        geom=obs[view]["geometry"]
        uv,depth=world_to_pixel(world,geom)
        if depth<=0 or not np.isfinite(uv).all():
            continue
        i,j=np.rint(uv).astype(int)
        if not (0<=i<geom["depth_m"].shape[1] and 0<=j<geom["depth_m"].shape[0]):
            continue
        if geom["depth_valid"][j,i] and abs(float(geom["depth_m"][j,i])-float(depth))<.006:
            n_match+=1
            a,b,c,d=other["box"]
            if a<=i<c and b<=j<d and other["mask"] is not None and other["mask"][j-b,i-a]:
                n_sam+=1
    return [*candidate["features"],float(accepted),float(membership),float(entry["edge"][y,x])/8,
            float(entry["body"][y,x]),support,float(n_match),float(n_sam),
            float(candidate.get("sam_proposal",False))]


def combine(candidates,base_scores,new_scores,policy,primary):
    if not policy["enabled"]:
        return primary
    combined=(1-policy["weight"])*base_scores + policy["weight"]*new_scores
    best=int(np.argmax(combined+np.asarray([c["legacy_score"] for c in candidates])*1e-5))
    if (new_scores[best]<policy["min_score"] or combined[best]-combined[primary]<policy["margin"]
            or new_scores[best]-new_scores[primary]<policy["min_improvement"]):
        return primary
    return best


class Predictor(ClipPredictor):
    def __init__(self, checkpoint=None, device="cpu", run=None):
        if run is None:
            run=Path((EXP/"LATEST_RUN.txt").read_text().strip())
        run=Path(run)
        super().__init__(checkpoint,device,policy_path=CLIP_RUN/"policy.json",grasp_modes=("gated",))
        self.sam_config=json.loads((run/"source/config.json").read_text())
        self.guide=HandleSAM(self.device,self.sam_config)
        self.sam_ranker=torch.load(run/"sam_ranker.pth",weights_only=True,map_location="cpu")
        self.sam_policy=json.loads((run/"rank_policy.json").read_text())["selection"]

    def grasp(self,obs,scene,cup):
        views,boxes,probabilities=prepare_handles(self,obs,scene,cup)
        if not views:
            return {"status":"NO_PICK","reason":"Selected cup has no observed handle search region"},[],{}
        cfg=self.config["handle"]
        original=generate_handle_candidates(probabilities,views,boxes,obs,scene,cup,cfg,self.prior,self.critic["proposal_config"])
        maps=map_views(self.guide,obs,scene,cup,views,boxes,probabilities,cfg)
        self.last_debug["sam_masks"]={v:m["debug"] for v,m in maps.items()}
        extra=add_proposals(obs,scene,cup,maps,original,self.sam_config)
        candidates=original+extra
        if not candidates:
            return {"status":"NO_PICK","reason":"Selected cup has no valid handle surface candidate"},[],{}
        base=critic_probabilities([c["features"] for c in candidates],self.critic)
        primary=int(np.argmax(base[:len(original)]+np.asarray([c["legacy_score"] for c in original])*1e-5)) if original else 0
        new=critic_probabilities([features_for(obs,maps,c) for c in candidates],self.sam_ranker)
        selected=combine(candidates,base,new,self.sam_policy,primary)
        prediction=dict(candidates[selected]["prediction"],grasp_success_probability=float(base[selected]),
                        sam_rank_score=float(new[selected]))
        self.last_debug["sam_grasp"]={"original_count":len(original),"extra_count":len(extra),"selected_idx":selected,
                                    "base_idx":primary,"base_prediction":original[primary]["prediction"] if original else None}
        trace=[{"prediction":c["prediction"],"base_score":float(base[i]),"sam_score":float(new[i]),
                "sam_proposal":bool(c.get("sam_proposal",False))} for i,c in enumerate(candidates)]
        return prediction,trace,{}

    def predict(self,observations,request):
        p=super().predict(observations,request)
        if p["status"]=="PICK":
            p["selector_version"]=SELECTOR
        return p

