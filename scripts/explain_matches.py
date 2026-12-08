"""Illustrate already-selected E1 examples without changing the experiment."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/e0-matplotlib')
from pathlib import Path
import json
import itertools
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.dataset import write_csv

scene='rgbd_dataset_freiburg1_desk'
base=ROOT/'outputs/tum_expanded64'/scene
out=ROOT/'outputs/matching_explanation'
out.mkdir(exist_ok=True)
meta=json.loads((base/'candidate_metadata.json').read_text())
all_records=json.loads((ROOT/'outputs/matched_view_sets.json').read_text())
records=[]
for n in [4,8,16]:
    available=[r for r in all_records if r['scene_id']==scene and r['candidate_pool']=='expanded64'
               and r['experiment_id']=='E1' and r['N']==n]
    records.append(min(available,key=lambda r:r['matching_error']))
with np.load(base/'voxel_0.020/visibility_sets.npz') as f:
    sets=[f[f'view_{i}'] for i in range(64)]
with np.load(base/'voxel_0.020/overlap_matrix.npz') as f:
    overlap=f['overlap']
universe=np.unique(np.concatenate(sets))
unions={r['N']:np.unique(np.concatenate([sets[i] for i in r['candidate_indices']])) for r in records}
details=[]
for r in records:
    n=r['N'];ids=r['candidate_indices'];pairs=[]
    for i,j in itertools.combinations(ids,2):
        pairs.append(dict(candidate_i=i,candidate_j=j,intersection_voxels=len(np.intersect1d(sets[i],sets[j])),
                          union_voxels=len(np.union1d(sets[i],sets[j])),IoU=float(overlap[i,j])))
    write_csv(out/f'example_N{n}_pair_overlap.csv',pairs)
    details.append(dict(**r,reference_voxels=len(universe),union_voxels=len(unions[n]),
                        pair_count=len(pairs),pair_IoU_sum=sum(p['IoU'] for p in pairs)))
cross=[]
for a,b in itertools.combinations([4,8,16],2):
    cross.append(dict(N_a=a,N_b=b,union_surface_IoU=len(np.intersect1d(unions[a],unions[b]))/len(np.union1d(unions[a],unions[b]))))
(out/'example_details.json').write_text(json.dumps(dict(scene_id=scene,examples=details,cross_surface_overlap=cross),indent=2))

fig,axs=plt.subplots(4,8,figsize=(19,9.5),gridspec_kw={'hspace':.30,'wspace':.03})
for ax in axs.flat:ax.axis('off')
for record,rows in zip(records,[[0],[1],[2,3]]):
    axes=[axs[row,col] for row in rows for col in range(8)]
    for ax,index in zip(axes,record['candidate_indices']):
        frame=meta['frames'][index]
        image=cv2.imread(str(ROOT/'data/tum'/scene/frame['rgb_path']))
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        ax.set_title(f'View {index} | {frame["rgb_id"]}',fontsize=7,pad=3)
    first=axs[rows[0],0]
    first.text(0,1.24,f'N={record["N"]}   O={100*record["O_mean"]:.4f}%   C={100*record["C"]:.4f}%',
               transform=first.transAxes,fontsize=12,fontweight='bold',ha='left')
fig.suptitle('Actual selected RGB images: three independently selected sets from the same 64-view pool\nFreiburg1 desk; labels use original candidate IDs (0-based), not new frame numbers',fontsize=14,y=1.01)
fig.savefig(out/'selected_rgb_sets.png',dpi=170,bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(11,4.3))
for ax,field,target,eps,label in zip(axs,['O_mean','C'],[.05,.27],[.02,.03],
                                    ['Mean pairwise overlap O (%)','Candidate-pool coverage C (%)']):
    ax.axhspan((target-eps)*100,(target+eps)*100,color='#dce8ef',alpha=.8,label='Accepted target band')
    ax.axhline(target*100,color='black',ls='--',lw=1,label='Common target')
    for k,r in enumerate(records):
        ax.scatter(k,r[field]*100,s=65,color=['#EE6677','#228833','#AA3377'][k],zorder=3)
        ax.annotate(f'{r[field]*100:.4f}%',(k,r[field]*100),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
    ax.set(xticks=[0,1,2],xticklabels=['N=4','N=8','N=16'],ylabel=label,xlim=(-.5,2.5))
    ax.grid(axis='y',alpha=.15)
axs[0].legend(loc='lower left',fontsize=8)
fig.suptitle('Matching means selecting real combinations close to the same target, without changing their metrics')
fig.tight_layout();fig.savefig(out/'actual_values_and_tolerance.png',dpi=180,bbox_inches='tight');plt.close(fig)
print(json.dumps(dict(examples=[{k:r[k] for k in ['N','candidate_indices','O_mean','C','union_voxels','reference_voxels','pair_count','pair_IoU_sum','baseline_mean','rotation_mean']} for r in details],cross_surface_overlap=cross),indent=2))
