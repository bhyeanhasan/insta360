#!/usr/bin/env python3
"""Phase 1 step 5 — keyframe coverage QC.

Scatter keyframe positions over a top-down view of the point cloud, so gaps
along walkable routes (future localization dead zones) are obvious. Also prints
inter-keyframe spacing stats and flags any jumps larger than a threshold.

Usage (conda activate pcd):
    python3 pipeline/mapping/keyframe_coverage_qc.py --map <id>
    python3 pipeline/mapping/keyframe_coverage_qc.py --map <id> --gap 2.0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb


def main():
    ap = argparse.ArgumentParser()
    mapdb.add_map_arg(ap)
    ap.add_argument('--poses', default=None, help='default <map>/keyframes/poses.json')
    ap.add_argument('--pcd', default=None, help='default <map>/cloud/all_downsampled_points.pcd')
    ap.add_argument('--out', default=None, help='default <map>/keyframes/coverage_qc.png')
    ap.add_argument('--gap', type=float, default=2.0, help='flag consecutive keyframes farther apart than this (m)')
    args = ap.parse_args()

    m = mapdb.load(args.map)
    m.fill(args, poses='poses', pcd='cloud', out='coverage_qc')

    with open(args.poses) as f:
        meta = json.load(f)
    kfs = meta['keyframes']
    pos = np.array([k['t_world_odom'] for k in kfs])  # odom pose is fine for coverage
    print(f'{len(kfs)} keyframes')

    # spacing stats between consecutive keyframes
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    print(f'inter-keyframe spacing: mean={d.mean():.2f} m  median={np.median(d):.2f} m  '
          f'p95={np.percentile(d,95):.2f} m  max={d.max():.2f} m')
    big = np.where(d > args.gap)[0]
    if len(big):
        print(f'\n{len(big)} gap(s) > {args.gap} m (possible dead zones):')
        for i in big:
            print(f'  kf {kfs[i]["id"]} -> {kfs[i+1]["id"]}: {d[i]:.2f} m '
                  f'at ({pos[i,0]:.1f},{pos[i,1]:.1f})')
    else:
        print(f'No consecutive gap > {args.gap} m. Coverage looks continuous.')

    cloud = o3d.io.read_point_cloud(args.pcd)
    pts = np.asarray(cloud.points)

    fig, ax = plt.subplots(figsize=(20, 10))
    # subsample cloud for a light backdrop
    step = max(1, len(pts) // 2_000_000)
    ax.scatter(pts[::step, 0], pts[::step, 1], s=0.2, c='lightgray', linewidths=0)
    ax.plot(pos[:, 0], pos[:, 1], '-', color='steelblue', linewidth=0.6, alpha=0.6, zorder=2)
    ax.scatter(pos[:, 0], pos[:, 1], s=8, c='red', linewidths=0, zorder=3, label=f'{len(kfs)} keyframes')
    if len(big):
        mid = (pos[big] + pos[big + 1]) / 2
        ax.scatter(mid[:, 0], mid[:, 1], s=90, facecolors='none', edgecolors='orange',
                   linewidths=1.5, zorder=4, label=f'gaps > {args.gap} m')
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title(f'Keyframe coverage over point cloud (top-down)\n'
                 f'{len(kfs)} keyframes, mean spacing {d.mean():.2f} m')
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
