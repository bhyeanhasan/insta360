#!/usr/bin/env python3
"""Phase 2 step 9 — package the VPS map database into one standalone HDF5.

Merges the Phase 1/2 artifacts into a single file that loads without the bag,
the point cloud, or the keyframe images:

    /                       attrs: pinhole intrinsics, counts, provenance
    /retrieval/names        (N,)      keyframe names, index-aligned with below
    /retrieval/global       (N,4096)  NetVLAD descriptors  -> top-K retrieval
    /keyframes/<name>/
        pose_t      (3,)    camera position in world
        pose_q      (4,)    camera orientation, xyzw
        keypoints   (M,2)   pixel coords (original 1280x1024 space)
        descriptors (M,256) SuperPoint descriptors
        xyz         (M,3)   LiDAR-lifted 3D world point per keypoint
        scores      (M,)    SuperPoint detection score

Only keypoints that were successfully depth-lifted are kept: on the map side a
keypoint without 3D cannot contribute a 2D-3D constraint to PnP, so storing it
would just inflate the database.

Run with pcd env (h5py):
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/mapping/package_database.py --map <id>
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--poses', default=None, help='default <map>/keyframes/poses.json')
    ap.add_argument('--features', default=None, help="default the map's local features")
    ap.add_argument('--globals', default=None, help="default the map's global features")
    ap.add_argument('--lifted', default=None, help='default <map>/keyframes/lifted-points.h5')
    ap.add_argument('--out', default=None, help='default <map>/vps_map.h5')
    args = ap.parse_args()

    m = mapdb.load(args.map)
    m.fill(args, poses='poses', features='feats', globals='globals', lifted='lifted',
           out='database')

    with open(args.poses) as f:
        meta = json.load(f)
    intr = meta['pinhole_intrinsics']
    kfs = meta['keyframes']

    names, globals_ = [], []
    n_pts = 0

    with h5py.File(args.features, 'r') as feats, \
         h5py.File(args.globals, 'r') as gfeats, \
         h5py.File(args.lifted, 'r') as lifted, \
         h5py.File(args.out, 'w') as out:

        for k, v in intr.items():
            out.attrs[f'intrinsics_{k}'] = v
        out.attrs['n_keyframes'] = len(kfs)
        # which map this is: the database travels on its own, and a pose is
        # meaningless without the world frame it belongs to
        out.attrs['map_id'] = m.id
        out.attrs['world_frame'] = m.world_frame
        out.attrs['source'] = meta['source']
        out.attrs['trans_thresh_m'] = meta['trans_thresh_m']
        out.attrs['rot_thresh_deg'] = meta['rot_thresh_deg']
        out.attrs['pose_frame_note'] = meta['pose_frame_note']
        out.attrs['undistort_hfov_deg'] = meta['fisheye_intrinsics']['undistort_hfov_deg']

        grp = out.create_group('keyframes')
        for i, kf in enumerate(kfs):
            name = Path(kf['image']).name
            kp_idx = lifted[name]['kp_idx'][:]
            if len(kp_idx) == 0:
                continue
            kp = feats[name]['keypoints'][:][kp_idx]
            desc = feats[name]['descriptors'][:][:, kp_idx].T   # (256,N) -> (M,256)
            sc = feats[name]['scores'][:][kp_idx]
            xyz = lifted[name]['xyz'][:]

            g = grp.create_group(name)
            g.create_dataset('pose_t', data=np.array(kf['t_world_cam'], np.float32))
            g.create_dataset('pose_q', data=np.array(kf['q_world_cam'], np.float32))
            g.create_dataset('keypoints', data=kp.astype(np.float32))
            g.create_dataset('descriptors', data=desc.astype(np.float16))
            g.create_dataset('xyz', data=xyz.astype(np.float32))
            g.create_dataset('scores', data=sc.astype(np.float32))

            names.append(name)
            globals_.append(gfeats[name]['global_descriptor'][:])
            n_pts += len(kp_idx)
            if i % 200 == 0:
                print(f'  [{i}/{len(kfs)}] {name}: {len(kp_idx)} pts')

        ret = out.create_group('retrieval')
        ret.create_dataset('names', data=np.array(names, dtype=h5py.string_dtype()))
        ret.create_dataset('global', data=np.stack(globals_).astype(np.float16))
        out.attrs['n_3d_points'] = n_pts

    size = Path(args.out).stat().st_size
    print(f'\n=== step 9: database packaged ===')
    print(f'file          : {args.out}')
    print(f'keyframes     : {len(names)}')
    print(f'3D points     : {n_pts}  (mean {n_pts/len(names):.0f} per keyframe)')
    print(f'retrieval     : {len(names)} x 4096 NetVLAD')
    print(f'size on disk  : {size/1e6:.1f} MB')


if __name__ == '__main__':
    main()
