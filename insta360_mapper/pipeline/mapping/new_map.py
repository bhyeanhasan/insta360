#!/usr/bin/env python3
"""Create a new map and stage the SLAM output into it. The start of every map.

Replaces the "mkdir a session, cp two files out of docker/output, then paste a
python -c blob to downsample" ritual, and -- because each map is its own
directory under maps/ -- adding one no longer means deleting the last one.

    cd /home/rukon/Desktop/vidilabs/seekrP2P/lidar_data_visualize/hloc_v3
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/mapping/new_map.py \
        --id office_2026_08_03 --bags Office_DataBag_2026-07-31-16-45-15

Then everything downstream takes `--map office_2026_08_03` (or set it once with
--set-default / export VPS_MAP=...).

What it does:
  1. maps/<id>/ + map.json     the manifest: label, world frame, source bags,
                               calibration, which SLAM produced it
  2. cloud/all_raw_points.pcd  <- <slam-output>/colored_map.pcd   (copied, not
                               moved: the next SLAM run overwrites docker/output,
                               and a map must own its data)
  3. cloud/trajectory.txt      <- <slam-output>/trajectory.tum
  4. cloud/all_downsampled_points.pcd   VOXEL m downsample -- projecting 21 M
                               points into 700+ keyframes is far too slow
  5. cloud/topdown_xy.npy      world-XY float32, the numpy-only plot backdrop

4 and 5 are DERIVED. Rebuild the map and they must be rebuilt too -- rerun this
with --restage, which redoes them from the cloud already in the map.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb

VOXEL_M = 0.03          # downsample size; 3 cm is what lift/QC/plots all read
BACKDROP_MAX_PTS = 600_000   # cap on topdown_xy.npy, so plots stay interactive


def stage_cloud(m, slam_output, voxel, backdrop_max):
    """Copy the SLAM cloud + trajectory in, then derive the downsample + backdrop."""
    src = Path(slam_output)
    pcd_src, tum_src = src / 'colored_map.pcd', src / 'trajectory.tum'
    for p in (pcd_src, tum_src):
        if not p.exists():
            raise SystemExit(f'missing {p} -- run Phase 0 (docker/run.sh) first')

    m.cloud_dir.mkdir(parents=True, exist_ok=True)
    mb = pcd_src.stat().st_size / 1e6
    print(f'[1/3] {pcd_src} -> {m.cloud_raw}  ({mb:.0f} MB)')
    shutil.copyfile(pcd_src, m.cloud_raw)
    shutil.copyfile(tum_src, m.traj)
    if (src / 'trajectory.png').exists():
        shutil.copyfile(src / 'trajectory.png', m.cloud_dir / 'trajectory.png')

    derive_cloud(m, voxel, backdrop_max)


def derive_cloud(m, voxel, backdrop_max):
    """all_downsampled_points.pcd + topdown_xy.npy from the map's own raw cloud."""
    import open3d as o3d

    if not m.cloud_raw.exists():
        raise SystemExit(f'no {m.cloud_raw} -- stage the SLAM output first '
                         f'(run without --restage)')
    print(f'[2/3] downsampling {m.cloud_raw.name} at {voxel} m ...')
    cloud = o3d.io.read_point_cloud(str(m.cloud_raw))
    down = cloud.voxel_down_sample(voxel)
    o3d.io.write_point_cloud(str(m.cloud), down)
    print(f'      {len(cloud.points):,} -> {len(down.points):,} points  -> {m.cloud}')

    pts = np.asarray(down.points)[:, :2].astype(np.float32)
    step = max(1, len(pts) // backdrop_max)
    np.save(m.topdown_xy, pts[::step])
    print(f'[3/3] backdrop: {len(pts[::step]):,} points (every {step})  -> {m.topdown_xy}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--id', required=True, help='map id, e.g. office_2026_08_03 '
                                                '(becomes maps/<id>/)')
    ap.add_argument('--label', default=None, help='human name, e.g. "Vidilabs office, 1st floor"')
    ap.add_argument('--bags', default=None, help='the ROS1 bag directory this map was scanned from')
    ap.add_argument('--calibration', default=None, help='default <bags>/calibration.yaml')
    ap.add_argument('--slam-output', default='docker/output',
                    help='where Phase 0 left colored_map.pcd + trajectory.tum')
    ap.add_argument('--voxel', type=float, default=VOXEL_M)
    ap.add_argument('--backdrop-max', type=int, default=BACKDROP_MAX_PTS)
    ap.add_argument('--no-stage', action='store_true',
                    help='only create maps/<id>/ + manifest, copy nothing')
    ap.add_argument('--restage', action='store_true',
                    help='existing map: rebuild the downsample + backdrop from its raw cloud')
    ap.add_argument('--set-default', action='store_true',
                    help='write maps/DEFAULT so bare commands and the server use this map')
    args = ap.parse_args()

    if args.restage:
        m = mapdb.load(args.id)
        derive_cloud(m, args.voxel, args.backdrop_max)
    else:
        bags = Path(args.bags).resolve() if args.bags else None
        calib = Path(args.calibration).resolve() if args.calibration else (
            bags / 'calibration.yaml' if bags else None)
        if calib and not Path(calib).exists():
            print(f'!! {calib} does not exist -- extract_keyframes.py will need a '
                  f'real --calibration')
        m = mapdb.create(
            args.id,
            label=args.label or args.id,
            world_frame=f'{args.id} SLAM world (FAST-LIO2, gravity-aligned), '
                        f'metres, single floor',
            slam='FAST-LIO2 (ROS1 Noetic, docker/)',
            source_bags=str(bags) if bags else None,
            calibration=str(calib) if calib else None,
        )
        print(f'created {m.root}/')
        if not args.no_stage:
            stage_cloud(m, args.slam_output, args.voxel, args.backdrop_max)

    if args.set_default:
        print(f'default map -> {mapdb.set_default(m.id)}')

    print(f'\nmap {m.id!r} ({m.label})')
    for name, ok, path in m.summary():
        print(f'  [{"x" if ok else " "}] {name:11s} {path}')
    if not args.restage:
        print(f'\nnext: python pipeline/mapping/extract_keyframes.py --map {m.id}')


if __name__ == '__main__':
    main()
