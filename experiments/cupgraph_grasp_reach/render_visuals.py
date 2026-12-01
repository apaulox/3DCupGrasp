"""Render reports from the final paired predictions and original RGB-D observations."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence
import torch

from common.catalog import DATA, samples
from common.public_io import load_observations
from experiments.cupgraph_grasp_contact.inference import handle_batch
from experiments.cupgraph_grasp_contact.label_train import BASELINE, read, save, sha
from experiments.cupgraph_graspcritic_v2.inference import Predictor, VIEWS, build_scene
from experiments.cupgraph_sam_depth.inference import HandleSAM, map_views
from robot.executor import execute

BASE_RECORD = ROOT / ("experiments/cupgraph_clip_graspcritic/runs/20261130_202613_573950/"
                      "ungated_predictions/picking_20261130_204236_775543/records.json")
EXAMPLE = "scene376/request03"
COLORS = ["#0da8b6","#e88626","#dc4280","#7b6ce5","#31865c","#b43fc1","#4b7695","#9f6948"]
INK = "#142942"
MUTED = "#455a71"
BG = "#f2f6fa"
CYAN = np.asarray([9, 205, 219], dtype=np.float32)
GREEN = "#59ff98"
RED = "#ff4269"

plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":INK,
                     "xtick.color":MUTED, "ytick.color":MUTED, "axes.titleweight":"bold"})


def label_name(identifier):
    return identifier.replace("cup_", "C")


def heading(fig, title, subtitle):
    fig.text(.035,.963,title,fontsize=21,fontweight="bold",va="top")
    fig.text(.035,.918,subtitle,fontsize=10.5,color=MUTED,va="top")


def camera_panel(ax, rgb, title):
    ax.imshow(rgb)
    ax.set_axis_off()
    ax.set_title(title,loc="left",fontsize=11,pad=7)


def sample_material(model, guide, row, picked_cup):
    obs = load_observations(row, DATA)
    scene = build_scene(obs, model.config)
    cup = next(c for c in scene["cups"] if c["candidate_id"] == picked_cup)
    probs, views, boxes = handle_batch(model, obs, scene, cup)
    assert probs is not None
    return obs, scene, map_views(guide, obs, scene, cup, views, boxes, probs, model.config["handle"])


def correspondence(obs, scene, config, output):
    fig = plt.figure(figsize=(13.6,8.5),facecolor=BG)
    heading(fig,"The same cup in four cameras",
            f"{EXAMPLE}  |  Color and C-ID follow each RANSAC body estimate across views.")
    grid=fig.add_gridspec(2,3,left=.035,right=.966,bottom=.08,top=.865,wspace=.20,hspace=.22,
                         width_ratios=(1,1,1.33))
    cups=scene["cups"]
    color={c["candidate_id"]:COLORS[i % len(COLORS)] for i,c in enumerate(cups)}
    for i,view in enumerate(VIEWS):
        ax=fig.add_subplot(grid[i//2,i%2])
        camera_panel(ax,obs[view]["rgb"],view.upper())
        for cup in cups:
            box=cup["views"][view]["body_bbox"]
            if box is None:
                continue
            x0,y0,x1,y1=box
            col=color[cup["candidate_id"]]
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,linewidth=1.7,edgecolor=col,facecolor="none"))
            ax.text(x0,max(y0-2,12),label_name(cup["candidate_id"]),color="white",fontsize=8,
                    fontweight="bold",ha="left",va="bottom",
                    bbox={"facecolor":col,"edgecolor":"none","pad":2.1})
    xy_grid=grid[:,2].subgridspec(2,1,height_ratios=(3.7,1),hspace=.20)
    ax=fig.add_subplot(xy_grid[0,0]); ax.set_facecolor("#fbfdff")
    ax.set_title("World XY · merged depth points",loc="left",fontsize=12,pad=10)
    geom=config["geometry"]
    stride=geom["sample_stride"]
    clouds=[]
    for xyz,valid in scene["rasters"].values():
        points=xyz[::stride,::stride]
        good=valid[::stride,::stride] & (points[:,:,2]>geom["z_range_m"][0]) & (points[:,:,2]<geom["z_range_m"][1])
        clouds.append(points[good,:2])
    xy=np.concatenate(clouds,0)*1000
    centers=np.asarray([cup["center_xy_m"] for cup in cups])*1000
    radii=np.asarray([cup["radius_m"] for cup in cups])[:,None]*1000
    low=(centers-radii).min(0)-32
    high=(centers+radii).max(0)+32
    xy=xy[((xy>=low)&(xy<=high)).all(1)]
    ax.scatter(*xy.T,s=2.1,c="#94a3b4",alpha=.35,linewidths=0,rasterized=True)
    for cup in cups:
        center=np.asarray(cup["center_xy_m"])*1000
        radius=cup["radius_m"]*1000
        col=color[cup["candidate_id"]]
        support=np.abs(np.linalg.norm(xy-center,axis=1)-radius)<=geom["surface_tolerance_m"]*1000
        ax.scatter(*xy[support].T,s=3.5,c=col,alpha=.48,linewidths=0)
        ax.add_patch(Circle(center,radius,fill=False,edgecolor=col,linewidth=2))
        ax.scatter(*center,c=col,s=40,marker="+",linewidths=2.2)
        ax.plot([center[0]-radius,center[0]],[center[1],center[1]],color=col,linewidth=1.2,alpha=.85)
        ax.annotate(label_name(cup["candidate_id"]),center,xytext=(5,6),textcoords="offset points",
                    fontsize=8,fontweight="bold",color=col)
    ax.set_xlim(low[0],high[0])
    ax.set_ylim(low[1],high[1])
    legend=fig.add_subplot(xy_grid[1,0])
    legend.set_axis_off()
    legend.text(.03,.95,"Fitted center and radius (mm)",fontweight="bold",fontsize=11,va="top")
    for i,cup in enumerate(cups):
        cx,cy=np.asarray(cup["center_xy_m"])*1000
        rad=cup["radius_m"]*1000
        yy=.73-.15*i
        legend.text(.03,yy,label_name(cup["candidate_id"]),fontweight="bold",fontsize=10,color=color[cup["candidate_id"]],
                    va="top")
        legend.text(.22,yy,f"X {cx:.1f}    Y {cy:.1f}    r {rad:.1f}",fontsize=9.5,va="top")
    ax.set_aspect("equal",adjustable="box")
    ax.set_xlabel("World X (mm)")
    ax.set_ylabel("World Y (mm)")
    ax.grid(color="#dfe8ef",alpha=.55,linewidth=.6)
    fig.text(.035,.023,"Left  ·  matching instance IDs on the RGB frames     Right  ·  colored circle inliers, fitted centers (+), and radii",
             color=MUTED,fontsize=9)
    fig.savefig(output,dpi=150,facecolor=BG)
    plt.close(fig)


def depth_panels(obs, maps, before, after, probability, output):
    fig=plt.figure(figsize=(13.6,11.2),facecolor=BG)
    heading(fig,"Where a handle pixel has valid depth",
            f"{EXAMPLE}  |  HandleNet proposals pass the sensor and workspace checks before 2D-to-3D conversion.")
    grid=fig.add_gridspec(4,3,left=.043,right=.898,bottom=.057,top=.865,wspace=.22,hspace=.23)
    all_depth=[]
    for view,m in maps.items():
        x0,y0,x1,y1=m["box"]
        geometry=obs[view]["geometry"]
        valid=m["keep"] & (m["hand"]>=probability)
        all_depth.extend(geometry["depth_m"][y0:y1,x0:x1][valid]*1000)
    lo,hi=float(min(all_depth)),float(max(all_depth))
    cmap=plt.get_cmap("viridis").copy()
    cmap.set_bad("#233450")
    depth_plot=None
    for i,view in enumerate(VIEWS):
        if view not in maps:
            continue
        m=maps[view]
        x0,y0,x1,y1=m["box"]
        rgb=obs[view]["rgb"][y0:y1,x0:x1]
        geometry=obs[view]["geometry"]
        valid=m["keep"] & (m["hand"]>=probability)
        ax=fig.add_subplot(grid[i,0]);camera_panel(ax,rgb,f"{view.upper()} · RGB handle search area")
        for pred,col in ((before,RED),(after,GREEN)):
            if pred["selected_view"]==view:
                u,v=pred["pixel_uv"]; ax.scatter(u-x0,v-y0,s=92,color=col,marker="+",linewidths=2.6)
        ax=fig.add_subplot(grid[i,1]);camera_panel(ax,tint(rgb,valid),f"{view.upper()} · eligible handle pixels")
        ax=fig.add_subplot(grid[i,2])
        depth=np.where(valid,geometry["depth_m"][y0:y1,x0:x1]*1000,np.nan)
        depth_plot=ax.imshow(depth,cmap=cmap,vmin=lo,vmax=hi,interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"{view.upper()} · measured camera depth",loc="left",fontsize=10.5)
    if depth_plot is not None:
        cax=fig.add_axes([.913,.20,.014,.56]); fig.colorbar(depth_plot,cax=cax,label="Optical Z (mm)")
    fig.text(.043,.021,"Cyan overlay · HandleNet + valid Depth + geometry checks     Red + · previous pick     Green + · final pick",color=MUTED,fontsize=9)
    fig.savefig(output,dpi=142,facecolor=BG)
    plt.close(fig)


def tint(rgb, mask):
    image=np.asarray(rgb).astype(np.float32).copy()
    if mask is not None:
        image[mask]=.64*image[mask]+.36*CYAN
    return np.clip(image,0,255).astype(np.uint8)


def crop_region(mask, uw, vw, image_shape):
    height,width=image_shape[:2]
    if mask is not None and mask.any():
        v,u=np.nonzero(mask)
    else:
        u=np.array([uw]); v=np.array([vw])
    x0,x1=min(uw,int(u.min())),max(uw,int(u.max()))
    y0,y1=min(vw,int(v.min())),max(vw,int(v.max()))
    span=min(max(x1-x0,y1-y0)+34,max(width,height))
    span=max(span,78)
    cx,cy=(x0+x1)//2,(y0+y1)//2
    b0=min(max(cx-span//2,0),max(width-span,0))
    b1=min(max(cy-span//2,0),max(height-span,0))
    return b0,b1,min(b0+span,width),min(b1+span,height)


def view_panel(ax,obs,entry,record,name,color):
    pred=record["prediction"]; view=pred["selected_view"]; u,v=pred["pixel_uv"]
    rgb=obs[view]["rgb"]; h,w=rgb.shape[:2]
    mask=np.zeros((h,w),dtype=bool)
    if entry and entry["mask"] is not None:
        x0,y0,x1,y1=entry["box"]; mask[y0:y1,x0:x1]=entry["mask"]
    b0,b1,b2,b3=crop_region(mask,u,v,rgb.shape)
    piece=mask[b1:b3,b0:b2]
    depth=obs[view]["geometry"]["depth_m"][v,u]*1000
    camera_panel(ax,tint(rgb[b1:b3,b0:b2],piece),
                 f"{name} · {view.upper()} ({u}, {v}) · Z {depth:.0f} mm")
    if piece.any() and (~piece).any():
        ax.contour(piece,levels=[.5],colors=["#1cf2fa"],linewidths=[1.2])
    ax.scatter(u-b0,v-b1,s=208,color="#132238",marker="+",linewidths=5)
    ax.scatter(u-b0,v-b1,s=178,color=color,marker="+",linewidths=2.6)


def comparison(row,obs,maps,old,new,output):
    fig=plt.figure(figsize=(9.6,5.55),facecolor=BG)
    status="NEW SUCCESS" if new["success"] and not old["success"] else "SUCCESS RETAINED"
    heading(fig,f"{row['sample_id']}  ·  {status}",row["request"]["text"])
    gs=fig.add_gridspec(1,2,left=.05,right=.95,bottom=.154,top=.82,wspace=.16)
    for i,(record,caption,col) in enumerate(((old,"Previous",RED),(new,"Reach + SAM",GREEN))):
        ax=fig.add_subplot(gs[0,i])
        pred=record["prediction"]; view_panel(ax,obs,maps.get(pred["selected_view"]),record,caption,col)
        hold=record["robot"]["metric"]["terminal_hold_seconds"]
        outcome=record["outcome"].replace("_"," ")
        fig.text(.05+i*.47,.087,f"Robot outcome · {outcome}   |   terminal hold {hold:.2f} s",fontsize=9,color=MUTED)
    fig.text(.05,.036,"Cyan · accepted MobileSAM mask intersected with valid Depth and geometry checks",fontsize=8.5,color=MUTED)
    fig.savefig(output,dpi=125,facecolor=BG)
    plt.close(fig)


def font(size,bold=False):
    suffix="-Bold" if bold else ""
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf",size)


def robot_visual(row,old,new,output):
    with TemporaryDirectory() as temp:
        folders=[Path(temp)/q for q in ("before","after")]
        for folder,rec in zip(folders,(old,new),strict=True):
            metric=execute(row,rec["conversion"],record=True,output=folder)["metric"]
            assert metric["success"]==rec["success"]
            np.testing.assert_allclose(metric["terminal_hold_seconds"],rec["robot"]["metric"]["terminal_hold_seconds"],atol=1e-10)
        clips=[]
        for folder in folders:
            with Image.open(folder/"robot.gif") as g:
                clips.append([f.convert("RGB").resize((340,340),Image.Resampling.LANCZOS)
                              for f in ImageSequence.Iterator(g)])
    frames=[]
    for i in range(max(map(len,clips))):
        base=Image.new("RGB",(718,461),BG)
        pen=ImageDraw.Draw(base)
        pen.text((14,10),"A reachable grasp lifts the cup",fill=INK,font=font(22,True))
        pen.text((14,43),f"{row['sample_id']}  |  matched simulation runs",fill=MUTED,font=font(12))
        for j,(p,rec) in enumerate(zip(clips,(old,new),strict=True)):
            x=12+j*354
            base.paste(p[min(i,len(p)-1)],(x,92))
            u,v=rec["prediction"]["pixel_uv"]
            title=("Previous pick" if j==0 else "Reach-ranked SAM pick")+f"  ·  {rec['prediction']['selected_view'].upper()} ({u}, {v})"
            pen.text((x,68),title,fill=("#a52946" if j==0 else "#167148"),font=font(11,True))
            hold=rec["robot"]["metric"]["terminal_hold_seconds"]
            pen.text((x,440),f"{rec['outcome'].replace('_',' ').title()}  ·  hold {hold:.2f} s",fill=MUTED,font=font(11))
        frames.append(base)
    frames[0].save(output/"robot_lift_before_after.gif",save_all=True,append_images=frames[1:],
                   duration=100,loop=0,optimize=True)
    frames[-1].save(output/"robot_lift_final_frame.png")
    return len(frames)


@torch.inference_mode()
def render(run,output):
    torch.set_num_threads(4)
    result=read(run/"comparison.json")
    previous=read(BASE_RECORD)["records"]
    records=read(ROOT/result["picking_dir"]/"records.json")["records"]
    traces=[json.loads(line) for line in (run/"rank_traces.jsonl").read_text().splitlines()]
    rows=samples(3,"val",DATA)
    assert len(previous)==len(records)==len(traces)==len(rows)==546
    output.mkdir(parents=True,exist_ok=True)
    cases=output/"sam_cases";cases.mkdir(exist_ok=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=Predictor(BASELINE,device)
    guide=HandleSAM(device,read(ROOT/"experiments/cupgraph_sam_depth/config.json"))
    listing=[]
    frames=0
    for row,old,new,trace in zip(rows,previous,records,traces,strict=True):
        assert row["sample_id"]==old["sample_id"]==new["sample_id"]
        if not trace.get("selected_sam"):
            continue
        obs,scene,maps=sample_material(model,guide,row,trace["selected_cup"])
        p=new["prediction"]; u,v=p["pixel_uv"]
        mask=maps[p["selected_view"]]
        x0,y0,x1,y1=mask["box"]
        assert x0<=u<x1 and y0<=v<y1 and mask["mask"][v-y0,u-x0]
        assert obs[p["selected_view"]]["geometry"]["depth_valid"][v,u]
        filename=row["sample_id"].replace("/","_")+".png"
        comparison(row,obs,maps,old,new,cases/filename)
        listing.append({"sample_id":row["sample_id"],"level":row["level"],"request":row["request"]["text"],
                        "before":{"view":old["prediction"]["selected_view"],"pixel_uv":old["prediction"]["pixel_uv"],
                                  "outcome":old["outcome"]},
                        "after":{"view":p["selected_view"],"pixel_uv":p["pixel_uv"],"outcome":new["outcome"],
                                 "hold_seconds":new["robot"]["metric"]["terminal_hold_seconds"]},
                        "is_gain":not old["success"] and new["success"],"image":"sam_cases/"+filename})
        if row["sample_id"]==EXAMPLE:
            correspondence(obs,scene,model.config,output/"ransac_four_view_correspondence.png")
            depth_panels(obs,maps,old["prediction"],new["prediction"],model.config["handle"]["min_probability"],
                         output/"valid_handle_depth.png")
            frames=robot_visual(row,old,new,output)
        print("Rendered",row["sample_id"],flush=True)
    assert len(listing)==result["extra_statistics"]["sam_points_selected"]==24
    assert sum(r["is_gain"] for r in listing)==5 and frames>1
    save(output/"visualization_manifest.json",{"example":EXAMPLE,"robot_gif_frames":frames,
         "comparison_sha256":sha(run/"comparison.json"),"sam_point_cases":listing})
    print("VISUALS",output,"cases",len(listing),"GIF frames",frames,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    render(args.run.resolve(),args.output.resolve())
