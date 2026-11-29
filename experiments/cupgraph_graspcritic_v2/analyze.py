"""Render only measured full-VAL results and same-request examples."""
from pathlib import Path
import csv,json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];EXP=Path(__file__).resolve().parent
sys.path.append(str(ROOT));sys.path.insert(0,str(ROOT/'experiments/cupgraph_convnext_v1'))
from data import read_rows,load_public_observations,read_labels

def main(run):
    run=Path(run).resolve();report=json.loads((run/'evaluation_summary.json').read_text());pairs=json.loads((run/'paired_546_requests.json').read_text())
    newrecords={r['sample_id']:r for r in json.loads((Path(report['picking_dir'])/'records.json').read_text())['records']}
    rows={r['sample_id']:r for r in read_rows(ROOT,'val')};comparison=report['comparison']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5));x=np.arange(4)
    old=np.array([r['v1_successes']/r['requests']*100 for r in comparison]);new=np.array([r['v2_successes']/r['requests']*100 for r in comparison])
    axes[0].bar(x-.18,old,.36,label='CupGraph v1',color='#7d8d9d');axes[0].bar(x+.18,new,.36,label='GraspCritic v2',color='#277f78')
    axes[0].set_xticks(x,[r['level'] for r in comparison]);axes[0].set_ylabel('Robot success (%)');axes[0].set_ylim(0,106);axes[0].legend()
    for i,(a,b) in enumerate(zip(old,new)):
        axes[0].text(i-.18,a+1,f'{a:.2f}',ha='center',fontsize=9);axes[0].text(i+.18,b+1,f'{b:.2f}',ha='center',fontsize=9)
    axes[1].bar(x-.18,[r['gains'] for r in comparison],.36,label='Recovered failures',color='#277f78')
    axes[1].bar(x+.18,[r['regressions'] for r in comparison],.36,label='New failures',color='#bd3b59')
    axes[1].set_xticks(x,[r['level'] for r in comparison]);axes[1].set_ylabel('Requests');axes[1].legend()
    fig.suptitle('Same fixed VAL: frozen recognition/HandleNet and unchanged robot controller')
    fig.tight_layout();fig.savefig(run/'v1_v2_comparison.png',dpi=160);plt.close(fig)
    gains=[p for p in pairs if not p['v1_success'] and p['v2_success']]
    regress=[p for p in pairs if p['v1_success'] and not p['v2_success']]
    unresolved=[p for p in pairs if not p['v1_success'] and not p['v2_success']]
    selected=[]
    physical=[p for p in unresolved if p['v2_outcome']=='pick_failed']
    upstream=[p for p in unresolved if p['v2_outcome'] in ['other_cup_lifted','no_pick']]
    for group in [gains,regress if regress else physical,upstream if upstream else unresolved]:
        if group:selected.append(group[0])
    for p in gains+regress+unresolved:
        if len(selected)>=3:break
        if p not in selected:selected.append(p)
    bg=(246,248,252);ink=(24,43,66);muted=(62,85,111)
    fontdir=Path('/usr/share/fonts/truetype/dejavu')
    def font(size,bold=False):return ImageFont.truetype(str(fontdir/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
    canvas=Image.new('RGB',(1576,930),bg);draw=ImageDraw.Draw(canvas)
    draw.text((16,14),f"GraspCritic v2 | {report['picking_summary']['successes']} successes / 546 requests",font=font(27,True),fill=ink)
    draw.text((16,56),'Red cross: v2 prediction | Yellow ring: valid reference | Green outline: target | Cyan: target handle',font=font(17),fill=muted)
    selected_meta=[]
    for i,p in enumerate(selected):
        row=rows[p['sample_id']];record=newrecords[p['sample_id']];pred=record['prediction'];view=pred.get('selected_view','sw')
        obs=load_public_observations(ROOT/'dataset'/row['scene_path']);parts,ann=read_labels(ROOT,row)
        rgb=obs[view]['rgb'].copy();mask=Image.fromarray((parts[view]>0).astype(np.uint8)*255)
        edge=(np.asarray(mask.filter(ImageFilter.MaxFilter(3)))>0)&~(np.asarray(mask.filter(ImageFilter.MinFilter(3)))>0)
        rgb[parts[view]==2]=[55,215,225];rgb[edge]=[40,245,55]
        panel=Image.fromarray(rgb);pd=ImageDraw.Draw(panel)
        if ann[view]['coordinate_loss_valid'] and ann[view]['reference_uv'] is not None:
            u,v=ann[view]['reference_uv'];pd.ellipse((u-8,v-8,u+8,v+8),outline=(255,230,20),width=3)
        uv=pred.get('pixel_uv')
        if uv is not None:
            u,v=uv;pd.line((u-12,v,u+12,v),fill=(255,20,92),width=4);pd.line((u,v-12,u,v+12),fill=(255,20,92),width=4)
        x=8+i*524;canvas.paste(panel,(x,96))
        kind='Recovered failure' if not p['v1_success'] and p['v2_success'] else ('New failure' if p['v1_success'] else 'Remaining failure')
        draw.text((x+4,620),f"{chr(65+i)}. {p['sample_id']} | {p['level']} | {view.upper()}",font=font(18,True),fill=ink)
        draw.text((x+4,653),kind,font=font(20,True),fill=(38,115,83) if p['v2_success'] else (190,43,67))
        draw.text((x+4,685),p['v1_outcome']+' -> '+p['v2_outcome'],font=font(17),fill=muted)
        notes=[row['request']['color']+' / '+row['request']['pattern'],
            'v1 view: '+str(p['v1_prediction'].get('selected_view','NO_PICK')).upper(),
            'v2 pixel: '+str(uv),'Target max rise: '+f"{record['robot']['metric']['max_rise_m']*1000:.1f} mm",
            'Terminal hold: '+f"{record['robot']['metric']['terminal_hold_seconds']:.3f} s"]
        if uv is not None:
            u,v=uv;l=max(0,min(int(u)-48,416));t=max(0,min(int(v)-48,416));canvas.paste(panel.crop((l,t,l+96,t+96)).resize((168,168),Image.Resampling.NEAREST),(x+4,738))
        for j,line in enumerate(notes):draw.text((x+188,742+30*j),line,font=font(16),fill=muted)
        selected_meta.append({'sample_id':p['sample_id'],'kind':kind,'request':row['request'],'record':record})
    canvas.save(run/'measured_case_examples.png');(run/'selected_examples.json').write_text(json.dumps(selected_meta,ensure_ascii=False,indent=2)+'\n')
    print('Measured figures saved:',run/'v1_v2_comparison.png',run/'measured_case_examples.png')
if __name__=='__main__':main(Path(sys.argv[1]))
