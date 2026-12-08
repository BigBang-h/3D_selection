from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

COLORS = {2:'#4477AA',4:'#EE6677',8:'#228833',16:'#AA3377'}


def save(fig,path):
    fig.savefig(path,dpi=170,bbox_inches='tight')
    plt.close(fig)


def scene_plots(folder,stats,summary,config):
    p = folder/'plots'
    p.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,6))
    for n,s in stats.items():
        step=max(1,len(s['C'])//12000)
        ax.scatter(s['O_mean'][::step],s['C'][::step],s=3,alpha=.18,color=COLORS[n],rasterized=True,label=f'N={n} ({len(s["C"]):,} searched)')
    ax.set(xlabel='Mean pairwise surface voxel IoU, O',ylabel='Coverage of candidate-observable surface, C',
           title=f'{summary["scene_id"]}\n{folder.name}; observed combinations')
    ax.legend(markerscale=3,fontsize=8)
    ax.grid(alpha=.2)
    save(fig,p/'oc_scatter.png')
    for field,name in [('O_mean','overlap_distribution'),('C','coverage_distribution')]:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.boxplot([stats[n][field] for n in stats],tick_labels=[f'N={n}' for n in stats],showfliers=False)
        ax.set(ylabel=field,title='Distribution over searched combinations')
        ax.grid(axis='y',alpha=.2)
        save(fig,p/f'{name}.png')
    fig,ax=plt.subplots(figsize=(7,5))
    eps=np.array([config['epsilon_O'],config['epsilon_C']])
    targets=np.unique(np.round(np.concatenate([np.column_stack((s['O_mean'],s['C'])) for s in stats.values()])/(eps/2)),axis=0)*(eps/2)
    from scipy.spatial import cKDTree
    counts=np.column_stack([cKDTree(np.column_stack((s['O_mean'],s['C']))/eps).query_ball_point(targets/eps,1,p=np.inf,return_length=True) for s in stats.values()])
    sc=ax.scatter(targets[:,0],targets[:,1],c=np.log10(1+counts.min(axis=1)),s=15,cmap='viridis')
    fig.colorbar(sc,ax=ax,label='log10(1 + minimum count across all N)')
    ax.set(xlabel='Target O',ylabel='Target C',title='Actual observations within matching rectangles')
    save(fig,p/'common_region.png')
    # Compare selected E1 (or exploratory E2/E3) with natural search distribution.
    chosen=[r for r in summary['matched_sets'] if r['experiment_id']=='E1']
    if not chosen:
        chosen=summary['matched_sets']
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,field,label in zip(axs,['baseline_mean','rotation_mean'],['Mean camera baseline (m)','Mean relative rotation (degrees)']):
        for k,n in enumerate(stats):
            ax.boxplot([stats[n][field]],positions=[k],widths=.5,showfliers=False)
            selected=[r[field] for r in chosen if r['N']==n]
            if selected:ax.scatter(np.full(len(selected),k),selected,color=COLORS[n],s=25,zorder=3)
        ax.set(xticks=range(len(stats)),xticklabels=[f'N={n}' for n in stats],ylabel=label)
    fig.suptitle('Search distribution and selected sets (coloured points)')
    save(fig,p/'geometry_before_after.png')


def candidate_plots(root,scene,config,metadata,points,poses,output):
    p=output/'plots';p.mkdir(exist_ok=True)
    fig=plt.figure(figsize=(9,7));ax=fig.add_subplot(projection='3d')
    for i,(cloud,pose) in enumerate(zip(points,poses)):
        sample=cloud[::max(1,len(cloud)//1200)]
        ax.scatter(*sample.T,s=.2,alpha=.2,color=plt.cm.turbo(i/len(points)),rasterized=True)
        t=pose[:3,3];d=pose[:3,2]*.25
        ax.quiver(*t,*d,length=1,color='black',linewidth=.6)
    ax.set(xlabel='World X (m)',ylabel='World Y (m)',zlabel='World Z (m)',title='Candidate reference depth surfaces and optical axes')
    ax.set_box_aspect(np.ptp(np.concatenate(points),axis=0))
    save(fig,p/'candidate_surfaces_and_cameras.png')
    nrows=int(np.ceil(len(metadata['frames'])/8))
    fig,axs=plt.subplots(nrows,8,figsize=(16,nrows*1.8))
    for ax,frame in zip(axs.flat,metadata['frames']):
        im=cv2.imread(str(root/config['data_root']/scene['id']/frame['rgb_path']))
        ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.set_title(f'{frame["candidate_index"]}: {frame["rgb_id"]}',fontsize=6);ax.axis('off')
    for ax in axs.flat:ax.axis('off')
    save(fig,p/'candidate_rgb_contact_sheet.png')


def matched_plots(folder,summary,points,poses,sets,universe,dims,origin,size):
    p=folder/'plots';p.mkdir(exist_ok=True)
    chosen=[r for r in summary['matched_sets'] if r['experiment_id']=='E1']
    if not chosen:chosen=summary['matched_sets']
    # One example per experiment / N; all frame IDs stay in JSON.
    seen=set()
    for record in chosen:
        key=(record['experiment_id'],record['N'])
        if key in seen:continue
        seen.add(key)
        ids=record['candidate_indices']
        fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(projection='3d')
        for i in ids:
            q=sets[i][::max(1,len(sets[i])//2000)]
            z=q%dims[2];y=(q//dims[2])%dims[1];x=q//(dims[1]*dims[2])
            xyz=(np.column_stack((x,y,z))+.5)*size+origin
            ax.scatter(*xyz.T,s=.4,alpha=.25,rasterized=True)
            t=poses[i,:3,3];d=poses[i,:3,2]*.3
            ax.quiver(*t,*d,color='black');ax.text(*t,str(i),fontsize=7)
        ax.set(xlabel='World X (m)',ylabel='World Y (m)',zlabel='World Z (m)',
               title=f'{key[0]}, N={key[1]}, O={record["O_mean"]:.3f}, C={record["C"]:.3f}')
        ax.set_box_aspect(np.ptp(np.concatenate(points),axis=0))
        save(fig,p/f'selected_{key[0]}_N{key[1]}.png')


def sensitivity_plot(output,all_stats,config):
    primary=config['primary_voxel_size_m'];rows=[]
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,field in zip(axs,['O_mean','C']):
        for n in config['N_values']:
            scales=sorted(all_stats)
            deltas=[np.median(all_stats[size][n][field]-all_stats[primary][n][field]) for size in scales]
            ax.plot(np.array(scales)*100,deltas,'o-',color=COLORS[n],label=f'N={n}')
        ax.axhline(0,color='grey',lw=.7);ax.set(xlabel='Voxel size (cm)',ylabel=f'Median change in {field} vs 2 cm');ax.legend()
    save(fig,output/'plots'/'voxel_sensitivity.png')
    for size,stats in all_stats.items():
        for n in stats:
            for field in ['O_mean','C']:
                a=stats[n][field];b=all_stats[primary][n][field]
                rows.append(dict(voxel_size_m=size,N=n,metric=field,median=float(np.median(a)),
                                 median_delta_from_2cm=float(np.median(a-b)),
                                 p95_absolute_delta=float(np.quantile(np.abs(a-b),.95)),
                                 rank_correlation=float(spearmanr(a,b).statistic)))
    return rows
