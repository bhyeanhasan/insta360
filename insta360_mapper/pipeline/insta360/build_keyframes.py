#!/usr/bin/env python3
"""Insta360 step 4 -- write the map in the LiDAR-HLoc layout.

Replaces new_map.py's staging + extract_keyframes.py + phase2_extract_features.py
+ lift_keypoints.py of the LiDAR path. From the final reconstruction it writes:

  cloud/trajectory.txt        IMU body poses, TUM, gravity-aligned (as FAST-LIO2's)
  cloud/all_raw_points.pcd    the SfM points (coloured), filtered like the lift, and within
                              --cloud-max-range m of the path (also as cloud/sparse_points.pcd;
                              dense.py replaces all_raw_points.pcd with the dense cloud)
  cloud/trajectory.png
  keyframes/images/kf_<idx>_<sensor>.jpg   every registered view
  keyframes/poses.json        same schema as extract_keyframes.py (+ sensor, frame_idx)
  keyframes/<local feats>.h5  the SAME keypoints the SfM used (masked), flat names
  keyframes/<global feats>.h5 NetVLAD, flat names
  keyframes/lifted-points.h5  per keyframe: kp_idx -> xyz of its TRIANGULATED SfM
                              point (track >= min_track_len, error <= max_reproj_px)
                              -- the LiDAR lift's replacement, same schema

The local features are not re-extracted: lifted kp_idx must index exactly the
keypoints the 3D points were triangulated from.

Afterwards the LiDAR path's own scripts take over unchanged:
  new_map.py --id <id> --restage, keyframe_coverage_qc.py, package_database.py, export_map.py

    python pipeline/insta360/build_keyframes.py --map <id>
"""
import os, sys
if sys.platform == 'darwin':   # macOS: torch and pycolmap each bundle libomp; without this the 2nd aborts
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import (kf_name, map_kalibr, load_map, load_views_meta, params,
                                           parse_view_name, sensor_T_view_imu, stamps, work_dir)


def write_pcd(path, xyz, rgb):
    """Binary PCD (x y z rgb), as Open3D/PCL write it. Not via open3d: it may bundle its
    own libomp, which clashes with pycolmap's on macOS."""
    packed = ((rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8)
              | rgb[:, 2].astype(np.uint32)).view(np.float32)
    data = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<f4')])
    data['x'], data['y'], data['z'], data['rgb'] = xyz[:, 0], xyz[:, 1], xyz[:, 2], packed
    head = (f'# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\n'
            f'SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(xyz)}\nHEIGHT 1\n'
            f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA binary\n')
    with open(path, 'wb') as f:
        f.write(head.encode())
        f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--min-track-len', type=int, default=None)
    ap.add_argument('--max-reproj-px', type=float, default=None)
    ap.add_argument('--cloud-max-range', type=float, default=15.0,
                    help='point cloud only: drop SfM points farther than this (m) from every camera')
    args = ap.parse_args()
    m = load_map(args.map)
    p = params(m, {'min_track_len': args.min_track_len, 'max_reproj_px': args.max_reproj_px})
    work = work_dir(m)
    S = work / 'sfm'
    if not (S / 'final').exists():
        raise SystemExit(f'no {S / "final"} -- run reconstruct.py first')
    state = json.loads((S / 'state.json').read_text())
    raw_feats, glob_feats = S / Path(state['features']['raw']).name, S / Path(state['features']['glob']).name
    cams = map_kalibr(m, p['cams'])
    meta = load_views_meta(work)
    st = stamps(work)
    rec = pycolmap.Reconstruction(S / 'final')
    m.mkdirs()
    if m.images.exists():
        shutil.rmtree(m.images)
    m.images.mkdir(parents=True)

    # ---- cloud
    shutil.copyfile(S / 'trajectory_imu.tum', m.traj)
    pts = [(P.xyz, P.color) for P in rec.points3D.values()
           if P.track.length() >= p['min_track_len'] and P.error <= p['max_reproj_px']]
    xyz_all = np.array([x for x, _ in pts], np.float32).reshape(-1, 3)
    rgb_all = np.array([c for _, c in pts], np.uint8).reshape(-1, 3)
    # the cloud only: drop points far from every camera position (glass, windows, outliers);
    # the lifted 3D for localization keeps them
    C = []
    for im in rec.images.values():
        if im.has_pose:
            T = np.eye(4)
            T[:3] = im.cam_from_world().matrix()
            C.append(-T[:3, :3].T @ T[:3, 3])
    near = cKDTree(np.array(C)).query(xyz_all, k=1)[0] <= args.cloud_max_range
    n_far = int((~near).sum())
    xyz_all, rgb_all = xyz_all[near], rgb_all[near]
    write_pcd(m.cloud_raw, xyz_all, rgb_all)
    write_pcd(m.cloud_raw.parent / 'sparse_points.pcd', xyz_all, rgb_all)
    print(f'cloud: {len(xyz_all)}/{rec.num_points3D()} SfM points kept ({n_far} farther than '
          f'{args.cloud_max_range:g} m from the path dropped) -> {m.cloud_raw}')

    # ---- keyframes, features, lifted 3D
    local_name = Path(raw_feats).name
    global_name = Path(glob_feats).name
    pin = meta['pinhole']
    K = np.array([[pin['fx'], 0, pin['cx']], [0, pin['fy'], pin['cy']], [0, 0, 1]])
    kfs, errs = [], []
    n_kp = n_lift = 0
    with h5py.File(S / 'feats-masked.h5', 'r') as fsrc, h5py.File(glob_feats, 'r') as gsrc, \
            h5py.File(m.keyframes / local_name, 'w') as fdst, \
            h5py.File(m.keyframes / global_name, 'w') as gdst, \
            h5py.File(m.lifted, 'w') as ldst:
        ims = sorted((im for im in rec.images.values() if im.has_pose),
                     key=lambda im: (parse_view_name(im.name)[1], im.name))
        for im in ims:
            s, idx = parse_view_name(im.name)
            fn = kf_name(s, idx)
            shutil.copyfile(work / 'views' / im.name, m.images / fn)
            g = fdst.create_group(fn)
            for k in fsrc[im.name].keys():
                g.create_dataset(k, data=fsrc[im.name][k][:])
            gg = gdst.create_group(fn)
            for k in gsrc[im.name].keys():
                gg.create_dataset(k, data=gsrc[im.name][k][:])
            kp = fsrc[im.name]['keypoints'][:]
            ids, xyz = [], []
            for j, p2 in enumerate(im.points2D):
                if p2.has_point3D():
                    P = rec.points3D[p2.point3D_id]
                    if P.track.length() >= p['min_track_len'] and P.error <= p['max_reproj_px']:
                        ids.append(j)
                        xyz.append(P.xyz)
            ids = np.array(ids, np.int32)
            xyz = np.array(xyz, np.float64).reshape(-1, 3)
            T_cw = np.eye(4)
            T_cw[:3] = im.cam_from_world().matrix()
            T_wc = np.linalg.inv(T_cw)
            pc_ = (xyz - T_wc[:3, 3]) @ T_wc[:3, :3]
            if len(ids):
                proj = (pc_ / pc_[:, 2:3]) @ K.T
                err = np.hypot(proj[:, 0] - kp[ids, 0], proj[:, 1] - kp[ids, 1])
            else:
                err = np.zeros(0)
            lg = ldst.create_group(fn)
            lg.create_dataset('kp_idx', data=ids)
            lg.create_dataset('xyz', data=xyz.astype(np.float32))
            lg.create_dataset('depth', data=pc_[:, 2].astype(np.float32))
            lg.create_dataset('px_offset', data=np.zeros(len(ids), np.float32))
            lg.create_dataset('reproj_err', data=err.astype(np.float32))
            n_kp += len(kp)
            n_lift += len(ids)
            errs.append(err)
            T_wi = T_wc @ sensor_T_view_imu(cams, meta, s)
            kfs.append({'id': len(kfs), 'image': f'images/{fn}', 'timestamp': st[idx], 'bag': Path(m.manifest['source_bags']).name,
                        'sensor': s, 'frame_idx': idx,
                        't_world_cam': T_wc[:3, 3].tolist(),
                        'q_world_cam': Rotation.from_matrix(T_wc[:3, :3]).as_quat().tolist(),
                        't_world_odom': T_wi[:3, 3].tolist(),
                        'q_world_odom': Rotation.from_matrix(T_wi[:3, :3]).as_quat().tolist()})
    shutil.copyfile(m.lifted, S / 'lifted-sfm.h5')     # SfM-only lift, the base dense.py adds to
    e = np.concatenate(errs) if errs else np.zeros(1)
    print(f'keyframes: {len(kfs)} views; lifted {n_lift}/{n_kp} keypoints '
          f'({100 * n_lift / max(n_kp, 1):.1f}%), median reproj {np.median(e):.2f} px')
    if n_lift / max(n_kp, 1) < 0.15:
        print('  !! under 15% of keypoints have 3D -- localization will be weak (texture? matches?)')

    report = json.loads((S / 'report.json').read_text())
    poses = {
        'map_id': m.id,
        'camera': f"Insta360 {'+'.join(p['cams'])} -> {len(p['yaws_deg'])} upright pinhole views per lens",
        'source': m.manifest['source_bags'],
        'trajectory': str(m.traj),
        'trans_thresh_m': 0.0, 'rot_thresh_deg': 0.0,
        'sampling': f"every {p['sfm_step']}th camera frame, all views",
        'world_frame': m.world_frame,
        'pose_frame_note': 'q/t_world_cam: rig SfM (hloc + pycolmap) scaled and gravity-aligned with the IMU; '
                           'q/t_world_odom: the IMU body pose at the same instant. No LiDAR.',
        'pinhole_intrinsics': pin,
        'fisheye_intrinsics': {**{c: cams[c].to_dict() for c in p['cams']},
                               'undistort_hfov_deg': p['view_hfov_deg']},
        'R_cam_view': {k: v.tolist() for k, v in meta['R_cam_view'].items()},
        'T_cam_imu': {c: cams[c].T_cam_imu.tolist() for c in p['cams']},
        'imu_alignment': report['imu'],
        'keyframes': kfs,
    }
    m.poses.write_text(json.dumps(poses, indent=1))
    m.update_manifest(local_features=local_name, global_features=global_name,
                      local_conf=p['local_conf'], global_conf=p['global_conf'])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tr = np.loadtxt(m.traj)
    plt.figure(figsize=(8, 7))
    xy = xyz_all[:, :2]
    plt.scatter(xy[::3, 0], xy[::3, 1], s=0.2, c='0.7')
    plt.plot(tr[:, 1], tr[:, 2], 'r-', lw=1)
    plt.plot(tr[0, 1], tr[0, 2], 'go')
    plt.axis('equal')
    plt.title(f'{m.id}: Insta360 trajectory ({len(tr)} frames)')
    plt.savefig(m.cloud_dir / 'trajectory.png', dpi=100)
    print(f'-> {m.root}\nnext: python pipeline/mapping/new_map.py --id {m.id} --restage')


if __name__ == '__main__':
    main()
