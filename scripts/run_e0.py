"""Run after download_tum.py; small independent stages are cached on disk."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ.setdefault('MPLCONFIGDIR','/tmp/e0-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import yaml
from src.dataset import prepare_scene,validate_geometry,write_csv
from src.search import visibility,make_combinations,analyze_scene
from src.plots import candidate_plots,scene_plots,matched_plots,sensitivity_plot


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(ROOT/'configs/tum_pilot.yaml'))
    parser.add_argument('--scene',default=None)
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    output_root=ROOT/config['output_root'];output_root.mkdir(parents=True,exist_ok=True)
    (output_root/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    for scene in config['scenes']:
        if args.scene and args.scene!=scene['id']:continue
        start=time.monotonic()
        output=output_root/scene['id'];output.mkdir(exist_ok=True)
        print(f'START {scene["id"]}',flush=True)
        metadata,points,poses=prepare_scene(ROOT,scene,config,output)
        check=validate_geometry(ROOT,scene,config,metadata,points,poses,output)
        print(f'GEOMETRY {check}',flush=True)
        candidate_plots(ROOT,scene,config,metadata,points,poses,output)
        combinations=make_combinations(len(points),config)
        origin=np.asarray(metadata['origin'])
        all_stats={};summaries={}
        sizes=[config['primary_voxel_size_m']]+[s for s in config['voxel_sizes_m'] if s!=config['primary_voxel_size_m']]
        for size in sizes:
            folder,sets,universe,bits,overlaps,dims=visibility(points,origin,size,output,metadata['cache_key'])
            print(f'VISIBILITY {scene["id"]} {size}m: {len(universe)} reference voxels',flush=True)
            stats,summary=analyze_scene(scene['id'],combinations,overlaps,bits,universe,poses,metadata,config,folder,
                                        detailed=size==config['primary_voxel_size_m'])
            scene_plots(folder,stats,summary,config)
            matched_plots(folder,summary,points,poses,sets,universe,dims,origin,size)
            all_stats[size]=stats;summaries[str(size)]=summary
            print(f'RESULT {scene["id"]} {size}m: case={summary["decision_case"]}, allN={summary["all_N"]}, subset={summary["N4_8_16"]}',flush=True)
        sensitivity=sensitivity_plot(output,all_stats,config)
        write_csv(output/'voxel_sensitivity.csv',sensitivity)
        record=dict(scene_id=scene['id'],candidate_count=len(points),geometry_validation=check,
                    elapsed_seconds=time.monotonic()-start,process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    summaries=summaries,sensitivity=sensitivity)
        (output/'run_summary.json').write_text(json.dumps(record,indent=2))
        print(f'COMPLETE {scene["id"]} {record["elapsed_seconds"]:.1f}s, peak {record["process_peak_rss_mib"]:.1f} MiB',flush=True)


if __name__=='__main__':main()
