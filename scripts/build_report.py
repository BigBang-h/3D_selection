import csv
import itertools
import json
import os
from pathlib import Path
import platform
import shutil

import cv2
import numpy as np
import yaml

os.environ.setdefault('MPLCONFIGDIR','/tmp/e0-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                      ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    runs=[]
    for label,path in [('pilot32','configs/tum_pilot.yaml'),('expanded64','configs/tum_expanded64.yaml')]:
        config=yaml.safe_load((ROOT/path).read_text())
        for scene in config['scenes']:
            folder=ROOT/config['output_root']/scene['id']
            summary=folder/'run_summary.json'
            if not summary.exists():
                raise RuntimeError(f'Missing completed run: {summary}')
            runs.append(dict(label=label,config=config,scene=scene,folder=folder,
                             metadata=json.loads((folder/'candidate_metadata.json').read_text()),
                             result=json.loads(summary.read_text())))
    manifest=[]
    for scene in runs[0]['config']['scenes']:
        data=ROOT/runs[0]['config']['data_root']/scene['id']
        download=json.loads((data/'.e0_download_complete.json').read_text())
        meta=next(r['metadata'] for r in runs if r['scene']['id']==scene['id'])
        manifest.append(dict(data_path=str(data),**download,
                             rgb_frames=meta['rgb_frames'],depth_frames=meta['depth_frames'],
                             reference_poses=meta['gt_poses'],associated_frames=meta['associated_frames'],
                             reference_geometry='registered sensor depth; no independent mesh GT',
                             depth_unit='PNG/5000 metres',intrinsics=json.dumps(scene['intrinsics'])))
    def write_csv(path,rows):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv(OUT/'dataset_manifest.csv',manifest)
    matched=[];repeats=[];sensitivity_matches=[]
    all_csv=OUT/'combination_stats.csv'
    with all_csv.open('w',newline='') as stream:
        writer=None
        for run in runs:
            folder=run['folder']/'voxel_0.020'
            for n in [2,4,8,16]:
                with (folder/f'combination_stats_N{n}.csv').open() as source:
                    for row in csv.DictReader(source):
                        row=dict(candidate_pool=run['label'],voxel_size_m=.02,**row)
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row)
            records=run['result']['summaries']['0.02']['matched_sets']
            for record in records:
                matched.append(dict(candidate_pool=run['label'],voxel_size_m=.02,**record))
            for n in [4,8,16]:
                examples=[r for r in records if r['experiment_id']=='E1' and r['N']==n]
                for a,b in itertools.combinations(examples,2):
                    aa,bb=set(a['image_ids']),set(b['image_ids'])
                    repeats.append(dict(scene_id=run['scene']['id'],candidate_pool=run['label'],N=n,
                                        combination_a=a['combination_index'],combination_b=b['combination_index'],
                                        image_jaccard=len(aa&bb)/len(aa|bb),shared_images=len(aa&bb)))
            # Re-evaluate the exact 2 cm selected sets at every voxel scale.
            e1=[r for r in records if r['experiment_id']=='E1']
            if e1:
                for size in ['0.01','0.02','0.05']:
                    values={'O_mean':[],'C':[]}
                    means={}
                    for n in sorted(set(r['N'] for r in e1)):
                        selected=[r['combination_index'] for r in e1 if r['N']==n]
                        with np.load(run['folder']/f'voxel_{float(size):.3f}'/f'combination_stats_N{n}.npz') as saved:
                            means[n]={}
                            for field in values:
                                q=saved[field][selected];values[field].extend(q.tolist());means[n][field]=float(q.mean())
                    sensitivity_matches.append(dict(scene_id=run['scene']['id'],candidate_pool=run['label'],
                        voxel_size_m=float(size),O_full_range=max(values['O_mean'])-min(values['O_mean']),
                        C_full_range=max(values['C'])-min(values['C']),
                        O_range_across_N_means=max(x['O_mean'] for x in means.values())-min(x['O_mean'] for x in means.values()),
                        C_range_across_N_means=max(x['C'] for x in means.values())-min(x['C'] for x in means.values())))
    (OUT/'matched_view_sets.json').write_text(json.dumps(matched,indent=2))
    if repeats:write_csv(OUT/'repeat_image_overlap.csv',repeats)
    if sensitivity_matches:write_csv(OUT/'matched_set_voxel_sensitivity.csv',sensitivity_matches)

    lines=['# E0：TUM RGB-D 初步实验报告','',
           '**总体结论：CONDITIONAL GO（探索阶段）。** 已完成真实 RGB-D 上的指标计算、两个候选池规模的搜索和分辨率分析。是否可以把后续实验解释为近似单变量实验，还取决于分辨率稳定性、残余几何差异及有效重复数。不能将匹配 O/C 等同于全部观测条件一致。','',
           '本次关键观察：64 帧池、2 cm 下，两个场景均找到 N=4/8/16 的共同 O-C 区域；N=2 未找到每组至少 10 个候选的全 N 匹配方案。固定 N=8 的 E2/E3 三水平候选在两场景均数量充足。但第二场景在 1 cm 下没有找到 N=4/8/16 的共同区域，且匹配后基线、相对旋转和较高阈值的共视连通性仍可能不同。支持继续探索，不足以宣称严格单因素控制。','',
           '## 1. 实际完成的工作','',
           '下载 TUM 官方两个序列，保留原始压缩包和原始文件；校验 gzip/tar 可解析性并记录本地 SHA-256（未与上游可信校验和比对）。关联 RGB、Depth、参考轨迹；插值相机位姿；按相机位置和朝向筛选 32/64 个候选视角；计算统一世界网格下的表面体素及 IoU、覆盖率、基线、旋转和共视连通性；搜索 E1/E2/E3；对两个场景和两个候选池均完成 1/2/5 cm 分辨率分析。未运行任何重建模型。','',
           table(['序列','RGB / Depth / 参考位姿','匹配帧数','压缩包 GB','解压 GB'],
                 [[m['scene_id'],f"{m['rgb_frames']} / {m['depth_frames']} / {m['reference_poses']}",m['associated_frames'],
                   f"{m['archive_bytes']/1e9:.3f}",f"{m['extracted_bytes']/1e9:.3f}"] for m in manifest]),'',
           '## 2. 数据口径与几何验证','',
           '- 这里的参考表面来自带噪 Kinect/Asus RGB-D 深度，**不是独立高精度扫描 GT**。本实验替代了原 ScanNet++ 计划的数据来源，证据强度相应降低。',
           '- 深度 PNG 除以 5000 得到米；已发布数据的深度修正已由官方应用，不重复缩放。',
           '- Freiburg 1 按官方对预注册深度的建议使用 ROS 默认内参，不额外去畸变；Freiburg 3 使用其公布的已去畸变 RGB 内参。',
           '- RGB/Depth 一对一时间关联，最大时间差 25 ms。位姿平移线性插值、旋转 SLERP 到 RGB 时刻；跨越超过 100 ms 的参考轨迹缺口不使用。注册深度近似视为该 RGB 时刻的观测，残余时间误差仍存在。',
           '- 深度保留 0.35–5 m，移除相邻深度跳变超过 5 cm 的边缘像素；不对三维表面作人为改形或补全。使用全部有效像素，避免 1 cm 分辨率被额外像素下采样影响。',
           '- 初始质量检查每 5 个已关联帧检查一次；有效深度比例至少 25%。候选采用位置距离/轨迹尺度 + 旋转角/180° 的最远点选择，排除同时小于 3 cm 和 3° 的重复视角。阈值可配置。',
           '- 每个候选池固定帧清单、世界网格原点和覆盖率分母。32→64 帧会改变参考可见并集，二者作为独立实验记录，**不直接比较其 C 的绝对值**。分辨率变化时重新量化同一帧池；这本身也是敏感性分析的一部分。','',
           table(['场景 / 候选数','有效预选池','RGB-D 时间差中位 / 最大 ms','相邻视角深度残差中位 cm','5 cm 内比例中位'],
                 [[r['scene']['id']+f" / {r['metadata']['frames'].__len__()}",r['metadata']['valid_pool_frames'],
                   f"{np.median([f['rgb_depth_dt'] for f in r['metadata']['frames']])*1000:.2f} / {max(f['rgb_depth_dt'] for f in r['metadata']['frames'])*1000:.2f}",
                   f"{r['result']['geometry_validation']['median_pair_absolute_residual_m']*100:.2f}",
                   f"{r['result']['geometry_validation']['median_pair_fraction_within_5cm']:.3f}"] for r in runs]),'',
           '重投影残差比较每个候选与位置/朝向最邻近的另一个视角；包含遮挡、视角差异、时间误差和深度误差，不可直接解释成标定精度。这是合理性检查，不构成独立 GT 精度证明。','',
           '## 3. 搜索范围和匹配规则','',
           '32 帧池：N=2 枚举 496 对，N=4 枚举 35,960 组，N=8/16 各采样 10,000 个不同组合。64 帧池：N=2 枚举 2,016 对，N=4/8/16 各采样 50,000 个不同组合。随机种子 20261123。三个体素尺度使用相同候选和组合，便于逐组合比较。',
           '',
           'O 为所有图像对的表面体素 IoU 均值；C 为所选视角并集除以该候选池全部视角并集。匹配容差为 |O−O*|≤0.02、|C−C*|≤0.03，没有为得到理想结果放宽。目标网格步长为 0.01/0.015，使用真实观测点的矩形邻域计数；每个 N 至少 10 组视为数量充足，再挑选 3 组尽量减少图像重合。只代表已搜索的经验可行区域，不是数学完整可行域。未达到全 N 匹配时，还运行 1,000 次单视角替换的局部搜索。','',
           '本次两个 64 帧池的子集匹配目标恰好都是 O*=0.05、C*=0.27；相应绝对容差分别相当于目标的 40% 和约 11%。这是初步筛选尺度，不能把“落入同一容差带”解释为数值完全相等。组合间最大允许差可达两倍容差；下文保留实际差异供后续分析。','',
           '## 4. 2 cm 下的实际范围','',
           table(['场景','候选池','N','组合数','O 范围','C 范围'],
                 [[r['scene']['id'],r['label'],n,s['count'],f"{s['O_min']:.4f}–{s['O_max']:.4f}",f"{s['C_min']:.4f}–{s['C_max']:.4f}"]
                  for r in runs for n,s in r['result']['summaries']['0.02']['ranges'].items()]),'',
           '## 5. E1 联合匹配与决策','',
           table(['场景','候选池','全部 N 最佳最小计数','N=4/8/16 目标 (O,C)','N=4/8/16 计数','决策情形'],
                 [[r['scene']['id'],r['label'],r['result']['summaries']['0.02']['all_N']['max_min_count'],
                   str([round(v,4) for v in r['result']['summaries']['0.02']['N4_8_16']['target']]),
                   str(r['result']['summaries']['0.02']['N4_8_16']['counts']),r['result']['summaries']['0.02']['decision_case']] for r in runs]),'']

    for r in runs:
        s=r['result']['summaries']['0.02'];lines.extend([f"### {r['scene']['id']} / {r['label']}",''])
        if not s['all_N']['sufficient']:
            lines.append('全 N 的联合匹配数量未达要求。局部交换的实际结果：'+json.dumps(s['local_exchange'],ensure_ascii=False)+'。')
        lines.append('')
    lines.extend(['## 6. 匹配后仍然存在的几何差异','',
       '下表汇总每个 N 的 3 个 E1 示例。连通性边规则为 IoU 严格大于阈值。生成树使用最大重叠生成树（等价于以 1−IoU 为距离的最小生成树），避免把最弱共视边误当成最优连接。归一化基线除以候选可见点包围盒对角线，而非完整建筑的真实尺度。',''])
    geometry_rows=[]
    for r in runs:
        examples=r['result']['summaries']['0.02']['matched_sets']
        for n in [2,4,8,16]:
            q=[x for x in examples if x['experiment_id']=='E1' and x['N']==n]
            if not q:continue
            geometry_rows.append([r['scene']['id'],r['label'],n,
              f"{min(x['baseline_mean'] for x in q):.3f}–{max(x['baseline_mean'] for x in q):.3f}",
              f"{min(x['rotation_mean'] for x in q):.1f}–{max(x['rotation_mean'] for x in q):.1f}",
              f"{sum(x['connectivity']['connected_at_0.01'] for x in q)}/{len(q)}",
              f"{sum(x['connectivity']['connected_at_0.05'] for x in q)}/{len(q)}"])
    lines.extend([table(['场景','池','N','平均基线范围 m','平均相对旋转范围 °','0.01 连通','0.05 连通'],geometry_rows),'',
       '重复组合的图像共享数与 Jaccard 见 repeat_image_overlap.csv。减少共享是选择偏好，不保证完全独立；尤其 N=16 时必须关注重复使用图像的问题。即使 O/C 匹配成功，也只能称为 O/C 近似控制，不能声称基线、旋转或共视结构完全一致。','',
       '## 7. E2 / E3 的实际可用范围','',
       '固定 N=8。对被固定变量扫描容差带，在带内比较被改变变量的 5%–95% 分位范围，构造低/中/高三个水平，并统计每个水平的真实邻域计数。优先选择三个水平各至少 10 组的方案，再挑选每水平 3 个示例。这个结果是候选设计，不是重建性能实验。','',
       table(['场景','池','实验','固定变量目标 ± 容差','变化变量目标','各水平计数','数量/分离度充足'],
         [[r['scene']['id'],r['label'],name,
           f"{c['fixed_variable']}={c['fixed_target']:.4f} ± {c['fixed_tolerance']:.2f}",
           ', '.join(f"{x['target']:.4f}" for x in c['levels']),str([x['count'] for x in c['levels']]),str(c['sufficient'])]
          for r in runs for name,c in r['result']['summaries']['0.02']['contrasts'].items() if c]),'',
       '被固定变量在两端组合间最多仍可相差两倍容差。实际 O/C、基线、旋转及图像 ID 均保存在 matched_view_sets.json；后续应使用实际数值分析，避免把目标值当成精确测量值。','',
       '## 8. 分辨率敏感性','',
       table(['场景','池','体素 cm','参考体素数','全部 N 最佳最小计数','N4/8/16 最佳最小计数'],
             [[r['scene']['id'],r['label'],float(size)*100,s['reference_voxels'],s['all_N']['max_min_count'],s['N4_8_16']['max_min_count']]
              for r in runs for size,s in r['result']['summaries'].items()]),'',
       '同一批 2 cm 匹配组合在其他尺度的 O/C 跨 N 均值差：','',
       table(['场景','池','体素 cm','跨 N 均值 O 极差','跨 N 均值 C 极差'],
             [[x['scene_id'],x['candidate_pool'],x['voxel_size_m']*100,f"{x['O_range_across_N_means']:.4f}",f"{x['C_range_across_N_means']:.4f}"] for x in sensitivity_matches]),'',
       '每组合的差值、95% 绝对差分位和排序相关系数见各场景 voxel_sensitivity.csv。不同尺度下共视体素数变化，既有量化边界影响，也有传感器深度/位姿误差和可见面采样密度影响。粗体素会把相邻但不同的表面并入同一格，提高部分 IoU；细体素可能让同一表面的带噪观测落入不同格，降低 IoU。结果不能证明 1 cm 或 5 cm 哪个天然正确，也不能只挑最容易得到匹配的尺度。2 cm 仅保留为本次基准设置，尚未确认为正式实验唯一尺度。','',
       '## 9. 建议的正式实验方案与下一步','',
       '1. 将 E1 先作为 N=4/8/16 的探索性匹配实验；只有在具体场景对应表中数量充足时使用。N=2 单独列为低视角补充，不强行与其他 N 混为严格单变量实验。若某个池的实际结果支持全部 N，可保留该池方案，但仍需检查几何差异和尺度稳定性。',
       '2. E2/E3 优先使用表中数量与分离度充足的 N=8 三水平方案，逐场景设目标，不要求两场景使用同一覆盖率目标。',
       '3. 模型实验前复核选中 RGB 的模糊/动态物体，并对基线、旋转、共视结构和图像重合进行再筛选或在统计分析中记录。当前只有两个场景，不能支撑广泛泛化结论；多个共享图像组合不是独立场景重复。',
       '4. 若要建立对体素尺度更稳健的表面指标，另做基于共同参考表面/融合 surfel 的可见性方案，并与本次原始观测体素定义并列报告。它是后续待验证方案，不能当作本次已经完成的结果。',
       '5. 当前 E0 支持进一步开展小规模重建试验；尚不支持“已严格解耦所有几何因素”的结论。正式推理的 GPU 要求应在选择模型及输入分辨率后另行评估。','',
       '## 10. 运行资源、复现与产物','',
       table(['场景','候选池','处理时间 s','进程峰值 RSS MiB'],
             [[r['scene']['id'],r['label'],f"{r['result']['elapsed_seconds']:.1f}",f"{r['result']['process_peak_rss_mib']:.1f}"] for r in runs]),'',
       '上表含数据关联、几何、组合统计和绘图，不含下载、环境安装、报告合并。实际使用 CPU；没有运行 CUDA。具体配置保存在 configs/tum_pilot.yaml 与 configs/tum_expanded64.yaml，依赖版本在 requirements-lock.txt。缓存记录原始包 SHA、元数据 SHA、配置与实现文件哈希。候选点、可见体素和重叠矩阵可复用，组合统计可从保存的组合清单重算。','',
       '复现命令：','',
       '```bash','cd /home/hwx/image_understanding/E0',
       '.venv/bin/python scripts/download_tum.py',
       'PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v',
       '.venv/bin/python scripts/run_e0.py --config configs/tum_pilot.yaml',
       '.venv/bin/python scripts/run_e0.py --config configs/tum_expanded64.yaml',
       '.venv/bin/python scripts/build_report.py','```','',
       '产物索引：dataset_manifest.csv；combination_stats.csv（两个候选池在 2 cm 下的全部组合，含几何统计）；matched_view_sets.json；repeat_image_overlap.csv；matched_set_voxel_sensitivity.csv。每个输出根目录下包含候选清单、质量检查、参考深度点缓存、每尺度 visibility_sets.npz / overlap_matrix.npz、组合 NPZ、feasible_regions.csv、匹配清单和图表。','',
       '官方来源： [TUM 下载页面](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)、[格式、内参与深度单位说明](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)。具体下载链接保存在配置及数据清单。','',
       '## 11. 证据边界','',
       '- **实际计算结果**：下载文件、时间关联、参考深度重投影、体素、组合统计、匹配计数和图表。',
       '- **统计观察**：上述有限帧池与搜索组合中的 O/C 范围、共同区域及残余差异。',
       '- **工程假设**：官方标定适用于所选数据、相邻时间 RGB-D 可近似配准、过滤后的传感器深度可用于探索可见表面。',
       '- **尚未验证**：独立 GT 下是否相同、匹配组合是否改善模型公平比较、结果能否推广到其他房间和所有正式模型。'])
    lines.extend(['','## 12. 主要图表','',
                  '下列图来自 64 帧候选池；各自使用固定的场景内覆盖率分母。完整图集同时保存在 32 帧和各体素尺度的 plots 目录。',''])
    for run in runs:
        if run['label']!='expanded64':continue
        lines.extend([f"### {run['scene']['id']}",''])
        figures=[('O-C 实际搜索分布','voxel_0.020/plots/oc_scatter.png'),
                 ('共同目标邻域计数','voxel_0.020/plots/common_region.png'),
                 ('候选相机与参考可见表面','plots/candidate_surfaces_and_cameras.png'),
                 ('N=8 匹配示例的相机和可见体素','voxel_0.020/plots/selected_E1_N8.png'),
                 ('基线与旋转的匹配前后分布','voxel_0.020/plots/geometry_before_after.png'),
                 ('体素尺度敏感性','plots/voxel_sensitivity.png')]
        for label,relative in figures:
            path=run['folder']/relative
            if path.exists():lines.extend([f'![{label}]({path})',''])
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    colours={2:'#4477AA',4:'#EE6677',8:'#228833',16:'#AA3377'}
    for ax,run in zip(axes,[r for r in runs if r['label']=='expanded64']):
        for n in [2,4,8,16]:
            with np.load(run['folder']/'voxel_0.020'/f'combination_stats_N{n}.npz') as saved:
                indices=np.linspace(0,len(saved['C'])-1,min(7000,len(saved['C'])),dtype=int)
                ax.scatter(saved['O_mean'][indices],saved['C'][indices],s=3,alpha=.25,color=colours[n],label=f'N={n}')
        summary=run['result']['summaries']['0.02']
        o,c=summary['N4_8_16']['target']
        ax.add_patch(Rectangle((o-.02,c-.03),.04,.06,fill=False,edgecolor='black',lw=1.4))
        ax.set(title=run['scene']['id'].replace('rgbd_dataset_',''),xlabel='Mean pairwise voxel IoU, O',xlim=(-.01,.6))
        ax.text(.97,.97,'N=4/8/16 matches: '+ '/'.join(str(summary['N4_8_16']['counts'][str(n)]) for n in [4,8,16]),
                transform=ax.transAxes,ha='right',va='top',fontsize=8)
        ax.grid(alpha=.2);ax.legend(loc='upper right',bbox_to_anchor=(1,.92))
    axes[0].set_ylabel('Coverage of each fixed candidate pool, C')
    fig.suptitle('TUM E0: 64 candidate views, 2 cm voxels; black rectangles mark matching targets')
    fig.tight_layout();fig.savefig(OUT/'E0_oc_summary.png',dpi=180,bbox_inches='tight');plt.close(fig)
    (OUT/'E0_report.md').write_text('\n'.join(lines)+'\n')
    disk=shutil.disk_usage(ROOT)
    (OUT/'resource_audit.md').write_text((OUT/'resource_audit.md').read_text().split('\n## TUM E0 实际执行补充')[0]+
       '\n## TUM E0 实际执行补充\n\n已完成两个 TUM RGB-D 序列的下载与解码准备，数据目录为 E0/data/tum。每序列具备 RGB、Depth、时间戳和参考轨迹，无独立 GT Mesh。格式与版本来源、文件体积和本地 SHA 见 dataset_manifest.csv。32/64 候选池、1/2/5 cm 均已完成。无 GPU 依赖。处理时长和进程峰值内存见 E0_report.md；报告生成时磁盘剩余约 '+f'{disk.free/2**30:.1f} GiB。\n')
    print('Wrote E0_report.md, dataset_manifest.csv, combination_stats.csv, matched_view_sets.json')


if __name__=='__main__':main()
