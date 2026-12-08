import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
scene='rgbd_dataset_freiburg1_desk'
base=ROOT/'outputs/tum_expanded64'/scene
out=ROOT/'outputs/matching_explanation'
out.mkdir(exist_ok=True)
meta=json.loads((base/'candidate_metadata.json').read_text())
records=json.loads((ROOT/'outputs/matched_view_sets.json').read_text())
chosen=[]
for n in (4,8,16):
    pool=[r for r in records if r['scene_id']==scene and r['candidate_pool']=='expanded64' and r['experiment_id']=='E1' and r['N']==n]
    chosen.append(min(pool,key=lambda r:r['matching_error']))
with np.load(base/'candidates.npz') as data:
    poses=data['poses']
centers=poses[:,:3,3]
# Camera optical axis is +Z for the TUM optical camera convention used in the run.
forward=np.einsum('nij,j->ni',poses[:,:3,:3],np.array([0.,0.,1.]))
# Use a common readable arrow length, independent of scene scale.
extent=np.ptp(centers,axis=0)
arrow_len=max(float(np.linalg.norm(extent))*0.055,0.12)
colors={4:'#d95f5f',8:'#2f9e62',16:'#8e4aa8'}

fig=plt.figure(figsize=(15,11))
ax=fig.add_subplot(221,projection='3d')
for panel,record in zip([ax],chosen[:1]):
    ax.scatter(centers[:,0],centers[:,1],centers[:,2],s=10,c='#b9c0c8',alpha=.42,depthshade=False)
    for n in (4,8,16):
        r=next(x for x in chosen if x['N']==n)
        ids=np.array(r['candidate_indices'])
        p=centers[ids]; d=forward[ids]*arrow_len
        ax.scatter(p[:,0],p[:,1],p[:,2],s=34,c=colors[n],depthshade=False)
        ax.quiver(p[:,0],p[:,1],p[:,2],d[:,0],d[:,1],d[:,2],color=colors[n],length=1,normalize=False,linewidth=.9,arrow_length_ratio=.25)
    ax.set_title('All three selected sets in one world frame',pad=12)

# Individual panels allow the arrows to be inspected without overlap from other Ns.
for subplot,n in zip((222,223,224),(4,8,16)):
    ax=fig.add_subplot(subplot,projection='3d')
    ax.scatter(centers[:,0],centers[:,1],centers[:,2],s=8,c='#c8cdd3',alpha=.30,depthshade=False)
    r=next(x for x in chosen if x['N']==n);ids=np.array(r['candidate_indices']);p=centers[ids];d=forward[ids]*arrow_len
    ax.scatter(p[:,0],p[:,1],p[:,2],s=38,c=colors[n],depthshade=False)
    ax.quiver(p[:,0],p[:,1],p[:,2],d[:,0],d[:,1],d[:,2],color=colors[n],length=1,normalize=False,linewidth=1.1,arrow_length_ratio=.25)
    for i,(xyz,vec) in zip(ids,zip(p,d)):
        ax.text(*(xyz+vec*0.10),str(int(i)),fontsize=7,color=colors[n])
    ax.set_title(f'N={n}: {len(ids)} cameras',pad=8)

for ax in fig.axes:
    ax.set_xlabel('World X (m)',labelpad=5)
    ax.set_ylabel('World Y (m)',labelpad=5)
    ax.set_zlabel('World Z (m)',labelpad=5)
    ax.set_box_aspect(extent)
    ax.view_init(elev=25,azim=-60)

legend=[Line2D([0],[0],marker='o',color='w',markerfacecolor='#b9c0c8',markersize=7,label='All 64 candidate cameras'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor=colors[4],markersize=7,label='Selected N=4'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor=colors[8],markersize=7,label='Selected N=8'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor=colors[16],markersize=7,label='Selected N=16')]
fig.legend(handles=legend,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.02))
fig.suptitle('Freiburg1 desk: selected camera poses at O≈0.05 and C≈0.27\nArrows show camera optical axis (+Z); all panels use the same world coordinates',fontsize=15,y=.98)
fig.subplots_adjust(top=.91,bottom=.09,wspace=.07,hspace=.10)
fig.savefig(out/'selected_pose_visualization.png',dpi=190,bbox_inches='tight')
plt.close(fig)

# Save a compact table with positions and forward directions.
rows=[]
for r in chosen:
    for i in r['candidate_indices']:
        rows.append(dict(N=r['N'],candidate_index=i,image_id=meta['frames'][i]['rgb_id'],
                         camera_x_m=float(centers[i,0]),camera_y_m=float(centers[i,1]),camera_z_m=float(centers[i,2]),
                         forward_x=float(forward[i,0]),forward_y=float(forward[i,1]),forward_z=float(forward[i,2])))
import csv
with (out/'selected_pose_table.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(out/'selected_pose_visualization.png')
