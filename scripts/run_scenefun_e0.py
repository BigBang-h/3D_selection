"""Run the approved CPU-only, single-scene SceneFun3D reference-surface pilot."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/e0-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import yaml
from src.dataset import sha256
from src.geometry import overlap_matrix
from src.search import make_combinations
from src.scenefun_dataset import (prepare_frames,read_laser_scan,surface_sample,
    surface_visibility,pack_reference_visibility,geometry_audit)
from src.scenefun_analysis import analyze_surface_case
from src.scenefun_plots import plot_case


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def combinations_for(m, config):
    cfg=dict(config)
    cfg['enumerate_n4']=m<=32
    cfg['random_samples']=config['random_samples'] if m<=32 else 50000
    large=[n for n in cfg['N_values'] if n<=m and math.comb(m,n)>cfg['random_samples']]
    small=[n for n in cfg['N_values'] if n<=m and n not in large]
    result={n:np.asarray(list(itertools.combinations(range(m),n)),dtype=np.int16) for n in small}
    if large:
        result.update(make_combinations(m,{**cfg,'N_values':large}))
    return dict(sorted(result.items())),cfg


def representative_records(summary, experiment):
    chosen={}
    for record in summary['matched_sets']:
        if record['experiment_id']==experiment:
            chosen.setdefault(record['level'],record)
    return list(chosen.values())


def write_report(output, record, cases):
    main=cases[record['primary_case']]
    summary=main['summary']
    folder=Path(record['primary_case'])
    metadata=record['metadata']
    assets=record['download_manifest']['assets']
    nbytes=sum(item['bytes'] for item in assets.values())
    selected=record.get('selected_frames_manifest')
    if selected:
        nbytes+=sum(item['bytes'] for item in selected['files'])
        data_note=(f"本地保留四类基础资产和按需提取的 {sum(f['asset']=='hires_depth' for f in selected['files'])} 张深度图、"
            f"{sum(f['asset']=='hires_wide' for f in selected['files'])} 张 RGB 图共 {nbytes/2**30:.3f} GiB；"
            '保留逐文件 SHA-256、CRC 和远程 ZIP 中央目录，无需保存完整 RGB/深度 ZIP。')
    else:
        data_note=f"六类资产共 {nbytes/2**30:.3f} GiB；保留 ZIP 和 SHA-256，RGB/深度只解压所需帧。"
    lines=['# SceneFun3D E0：单场景变量解耦可行性验证', '',
        f"场景 `{metadata['scene_id']}` / 视频 `{metadata['video_id']}`。本机 CPU 执行；未训练或运行重建模型。", '',
        '## 实验边界与指标', '',
        '本实验寻找真实视角组合中的局部条件可行性，不声称严格正交或重建质量的因果效应。',
        '参考表面来自裁剪后的 Faro 点云：每个体素保留一个实际扫描点。它是表面占用近似，不是精确面积积分。',
        '每帧 V_i 是通过视锥、正深度、有效渲染深度及遮挡一致性筛选的公共表面 ID 集合。',
        'N=选中图像数；O=所有相机对可见表面 IoU 的平均；C=选中视角表面并集 / 固定参考帧池表面并集 U。',
        '32/64 候选及不同 N 共用同一个 U；U 不是候选池并集，也不是整个房间的面积。网格尺度或可见容差变化时会建立其各自的 U，敏感性只比较结论，不将绝对值视为同一指标。',
        '本指标与旧 TUM 的观测深度体素口径不同，绝对 O/C 数值不直接横向比较。', '',
        '## 数据准备与几何核对', '',
        f"- {data_note}",
        f"- 精确对应帧 {metadata['exact_correspondences']}；固定参考帧 {metadata['reference_frame_count']}；候选最多 {len(metadata['frames'])}。",
        f"- 原始 Faro 点 {record['laser']['original_vertices']:,}；crop 后有效点 {record['laser']['finite_cropped_vertices']:,}。",
        '- 轨迹 Rodrigues world→camera 求逆为 camera→world；平移米；深度毫米除以 1000；逐帧内参与横/竖屏尺寸核对；未额外旋转 RGB，未使用 Faro→ARKit 变换。',
        '- 精确时间戳求交集，不进行无界最近位姿匹配；投影排除图像四边 2px，要求 z>0.05m、D>0。',
        '- 主可见容差为 |z-D| <= max(0.02m, 0.01D)，并记录更紧/更宽的敏感性。',
        f"- 核对 {record['geometry_validation']['frames_checked']} 帧，渲染深度反投影到 Faro 参考点的距离中位数（逐帧中位数再取中位数）{record['geometry_validation']['median_depth_to_reference_m']*100:.2f} cm；5cm 内比例中位数 {record['geometry_validation']['median_fraction_depth_to_reference_within_5cm']:.1%}。",
        '- 深度由 Faro Mesh 渲染，与点云共享来源；以上属于数据接入一致性检查，不是独立几何精度评测。', '',
        '![几何投影检查](geometry_projection_audit.png)', '',
        '## 主实验结果', '',
        f"主案例：`{record['primary_case']}`；固定参考表面 {summary['reference_count']:,} 个元素；候选池可覆盖该参考范围的 {summary['candidate_union_coverage']:.2%}。", '',
        '| N | 搜索组合数 | O 范围 | C 范围 |', '|---|---:|---|---|']
    for n,row in summary['ranges'].items():
        lines.append(f"| {n} | {row['count']:,} | {row['O_min']:.4f}–{row['O_max']:.4f} | {row['C_min']:.4f}–{row['C_max']:.4f} |")
    region=summary['N4_8_16']
    actual_target=summary['E1_target']
    lines += ['',f"E1：{summary['E1_status']}。实际示例覆盖 N={summary['E1_primary_N_values']}，目标 O={actual_target[0]:.4f}、C={actual_target[1]:.4f}；目标半宽为 O±0.02、C±0.03。完整 N=4/8/16 搜索的最大最小命中数为 {region['max_min_count']}，该窗口各 N 命中数为 `{region['counts']}`。",
        '“固定在目标±eps”允许两个组合之间相差最多 2eps；下面同时给出实际值，不能把窗口匹配称为完全相等。', '',
        f"![O-C可行域]({folder.as_posix()}/oc_feasible.png)", '']
    for experiment in ['E1','E2','E3']:
        reps=representative_records(summary,experiment)
        lines += [f'### {experiment}', '']
        if experiment!='E1':
            contrast=summary['contrasts'][experiment]
            if contrast:
                lines += [f"状态 `{contrast['status']}`；固定 {contrast['fixed_variable']}={contrast['fixed_target']:.4f} ± {contrast['fixed_tolerance']:.4f}；变化量 {contrast['varied_variable']} 的选中中位数跨度 {contrast['actual_median_contrast']:.4f}。",
                    f"相邻选中区间间距 `{contrast['adjacent_observed_gaps']}`；同一组合跨水平重复：否。", '']
        lines += ['| 水平 | N | 实际 O | 实际 C | 固定量残差 |', '|---|---:|---:|---:|---|']
        for row in reps:
            residual=(f"dO={row['fixed_residual_O']:+.5f}, dC={row['fixed_residual_C']:+.5f}" if experiment=='E1'
                else f"{row['fixed_variable']}: {row['fixed_residual']:+.5f}")
            lines.append(f"| {row['level']} | {row['N']} | {row['O_mean']:.5f} | {row['C']:.5f} | {residual} |")
        lines += ['',f"![{experiment}方形相机]({folder.as_posix()}/{experiment}_selected_cameras.png)",
            '每个子图只画该组合选中的 N 个方形相机；灰点是 Faro 表面，不是相机。编号为当前候选池索引。', '']
        for row in reps:
            lines += [f"![{experiment}-{row['level']}-RGB]({folder.as_posix()}/{experiment}_{row['level']}_rgb.png)", '']
    lines += ['## 候选数、尺度与容差敏感性', '',
        '| 案例 | 固定分母元素数 | N4/8/16 最少命中数 | E2 | E3 |', '|---|---:|---:|---|---|']
    for name,case in cases.items():
        s=case['summary'];e2=s['contrasts']['E2'];e3=s['contrasts']['E3']
        lines.append(f"| {name} | {s['reference_count']:,} | {s['N4_8_16']['max_min_count']} | {e2['status'] if e2 else 'not_found'} | {e3['status'] if e3 else 'not_found'} |")
    lines += ['', '主案例匹配容差敏感性（同一批组合，不额外寻找新相机）：', '',
        '| O 半宽 | C 半宽 | N4/8/16 最少命中数 |', '|---:|---:|---:|']
    for row in summary['tolerance_sensitivity']:
        lines.append(f"| {row['epsilon_O']:.3f} | {row['epsilon_C']:.3f} | {row['max_min_count']} |")
    lines += ['', '## 解释与后续建议', '',
        '- 组合共享图像，不是独立场景重复；共享帧比例保存在各案例 selected_example_frame_sharing.csv。',
        '- 平均 O/C 相似不保证基线、旋转、共视拓扑相同；各组合保留相关诊断。',
        '- 低/中/高实际跨度和固定量残差比是否勉强凑满三水平更重要；弱对比按 weak_contrast 报告。',
        '- 未找到仅意味着当前候选池、容差与有限搜索预算内未发现，不证明不存在。',
        '- 本轮只有一个场景，确认三方向可行后宜增加另一个几何布局不同的场景；重建质量实验需单独设计。', '',
        '## 复现与文件', '',
        '```bash', 'cd /home/hwx/image_understanding',
        'E0/.venv/bin/python E0/scripts/download_scenefun3d.py --assets crop_mask hires_poses hires_wide_intrinsics laser_scan_5mm',
        *(['E0/.venv/bin/python E0/scripts/fetch_scenefun_frames.py --frames-only'] if selected else
          ['E0/.venv/bin/python E0/scripts/download_scenefun3d.py --assets hires_depth hires_wide']),
        'E0/.venv/bin/python E0/scripts/run_scenefun_e0.py', '```', '',
        '- 配置：../../configs/scenefun3d_pilot.yaml；完整运行参数：resolved_config.yaml。',
        '- candidate_metadata.json / camera_poses.npz：参考/候选帧、原始内参、时间戳、位姿及来源哈希。',
        '- surface_*/reference_surface.npz 与 reference_visibility.npz：公共表面、元素 ID 和每个参考帧可见集合。',
        '- 各案例 summary.json、selected_examples.csv、matched_view_sets.json、组合统计 CSV/NPZ：原始数值与选择依据。',
        f"- 实验流程用时 {record['elapsed_seconds']:.1f} 秒（不含网络下载）；进程峰值 RSS {record['process_peak_rss_mib']:.1f} MiB；CPU，无 GPU。", '',
        '## 官方来源', '',
        '- https://scenefun3d.github.io/documentation/dataset/file-structure/',
        '- https://scenefun3d.github.io/documentation/toolkit/data-downloader/',
        '- https://scenefun3d.github.io/documentation/license/',
        '- https://github.com/SceneFun3D/scenefun3d/blob/main/utils/data_parser.py',
        '- https://github.com/SceneFun3D/scenefun3d/blob/main/utils/fusion_util.py',
        '- https://github.com/SceneFun3D/scenefun3d/blob/main/examples/project_rgb_on_laser_scan.py', '']
    (output/'E0_SceneFun3D_report.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(ROOT/'configs/scenefun3d_pilot.yaml'))
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    output=ROOT/config['output_root'];output.mkdir(parents=True,exist_ok=True)
    data=ROOT/config['data_root']/config['visit_id']
    manifest=json.loads((data/'download_manifest.json').read_text())
    selected_path=data/config['video_id']/'selected_frames_manifest.json'
    selected_manifest=json.loads(selected_path.read_text()) if selected_path.exists() else None
    needed={'hires_wide_intrinsics','hires_poses','crop_mask','laser_scan_5mm'}
    if not (selected_manifest and selected_manifest.get('complete')):
        selected_manifest=None
        needed|={'hires_wide','hires_depth'}
    if not needed.issubset(manifest['assets']):
        raise RuntimeError(f'Download not complete; missing {needed-set(manifest["assets"])}')
    start=time.monotonic()
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    metadata,reference_poses=prepare_frames(data,config,output)
    print(f'FRAMES reference={len(reference_poses)}, candidates={len(metadata["frames"])}',flush=True)
    points,laser=read_laser_scan(data/f'{config["visit_id"]}_laser_scan.ply',data/f'{config["visit_id"]}_crop_mask.npy')
    print(f'LASER {laser}',flush=True)
    origin=np.floor(points.min(axis=0)/.05)*.05
    source_sha={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),
        ROOT/'scripts/download_scenefun3d.py',ROOT/'scripts/fetch_scenefun_frames.py',
        ROOT/'src/geometry.py',ROOT/'src/search.py',ROOT/'src/dataset.py',*ROOT.glob('src/scenefun*.py')]}
    dump(output/'implementation_sha256.json',source_sha)
    cases={};reference_indices=np.asarray(metadata['candidate_reference_indices'])
    candidate_poses=reference_poses[reference_indices]
    counts=[c for c in config['candidate_counts'] if c<=len(reference_indices)]
    if not counts:counts=[len(reference_indices)]
    combinations={m:combinations_for(m,config) for m in counts}
    audit=None;surface_metadata={}
    for size in config['voxel_sizes_m']:
        sfolder=output/f'surface_{size:.3f}';sfolder.mkdir(exist_ok=True)
        surface,original_ids=surface_sample(points,size,origin)
        np.savez_compressed(sfolder/'reference_surface.npz',points=surface,source_cropped_point_indices=original_ids,
            origin=origin,voxel_size_m=size,cache_key=metadata['cache_key'])
        print(f'SURFACE size={size} points={len(surface)}',flush=True)
        if audit is None:
            audit=geometry_audit(surface,metadata,reference_poses,output)
            print(f'GEOMETRY median={audit["median_depth_to_reference_m"]:.5f}m',flush=True)
        extra=config['visibility_sensitivity'] if size==config['primary_voxel_size_m'] else {}
        sets,extra_sets=surface_visibility(surface,metadata['reference_frames'],reference_poses,
            config['visibility_abs_tolerance_m'],config['visibility_relative_tolerance'],extra)
        np.savez_compressed(sfolder/'reference_visibility.npz',cache_key=metadata['cache_key'],
            **{f'view_{i}':ids for i,ids in enumerate(sets)})
        universe,reference_bits=pack_reference_visibility(sets)
        np.savez_compressed(sfolder/'reference_universe.npz',surface_indices=universe,
            frame_ids=metadata['reference_frame_ids'],reference_count=len(universe))
        surface_metadata[str(size)]={'sampled_points':len(surface),'reference_count':len(universe),'surface_folder':sfolder.name}
        all_candidate_bits=[reference_bits[i] for i in reference_indices]
        for m in counts:
            relative=f'candidate{m}/voxel_{size:.3f}'
            folder=output/relative
            bits=all_candidate_bits[:m]
            case_metadata={**metadata,'frames':metadata['frames'][:m]}
            combos,cfg=combinations[m]
            stats,summary=analyze_surface_case(config['visit_id'],combos,overlap_matrix(bits),bits,
                len(universe),candidate_poses[:m],case_metadata,cfg,folder)
            figures=[]
            if size==config['primary_voxel_size_m']:
                figures=plot_case(folder,stats,summary,case_metadata,surface,candidate_poses[:m],cfg)
            cases[relative]={'summary':summary,'figures':figures}
            print(f'CASE COMPLETE {relative}: E1={summary["E1_status"]}',flush=True)
        if extra_sets:
            m=max(counts);combos,cfg=combinations[m]
            for label,tsets in extra_sets.items():
                relative=f'candidate{m}/visibility_{label}'
                tu,tbits=pack_reference_visibility(tsets)
                cbits=[tbits[i] for i in reference_indices[:m]]
                _,summary=analyze_surface_case(config['visit_id'],combos,overlap_matrix(cbits),cbits,
                    len(tu),candidate_poses[:m],{**metadata,'frames':metadata['frames'][:m]},cfg,output/relative)
                np.savez_compressed(output/relative/'reference_universe.npz',surface_indices=tu,
                    absolute_tolerance_m=extra[label][0],relative_tolerance=extra[label][1])
                cases[relative]={'summary':summary,'figures':[]}
                print(f'CASE COMPLETE {relative}',flush=True)
    record=dict(metadata=metadata,download_manifest=manifest,selected_frames_manifest=selected_manifest,config=config,laser=laser,
        geometry_validation=audit,surfaces=surface_metadata,
        primary_case=f'candidate{max(counts)}/voxel_{config["primary_voxel_size_m"]:.3f}',
        cases={key:{'summary_path':key+'/summary.json','figures':case['figures']} for key,case in cases.items()},
        elapsed_seconds=time.monotonic()-start,process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cpu_only=True,implementation_sha256=source_sha)
    dump(output/'run_summary.json',record)
    write_report(output,record,cases)
    print(f'COMPLETE report={output/"E0_SceneFun3D_report.md"} elapsed={record["elapsed_seconds"]:.1f}s peak_RSS={record["process_peak_rss_mib"]:.1f}MiB',flush=True)


if __name__=='__main__':
    main()
