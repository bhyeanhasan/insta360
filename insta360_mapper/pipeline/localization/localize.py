#!/usr/bin/env python3
"""Phase 3 step 10 — single-image localization against the LiDAR VPS map.

Pipeline (server-side):
    query image -> NetVLAD -> retrieve top-K keyframes
                -> LightGlue match vs each candidate's SuperPoint
                -> matched query 2D  <->  candidate's LiDAR-lifted 3D
                -> PnP + RANSAC -> 6-DoF camera pose

Retrieval + matching reuse HLoc's proven code paths; the 3D comes from our
LiDAR lift (lifted-points.h5), not COLMAP SfM. Matches are made against the
standard map feature h5, then joined to 3D via each keyframe's kp_idx -> xyz.

Evaluated against ground-truth poses of held-out frames (make_queries.py).

Run with vps env:
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/localization/localize.py
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from hloc import match_features, pairs_from_retrieval
from hloc.match_features import confs as match_confs
from hloc.utils.parsers import names_to_pair

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb


def pose_from_pnp(rvec, tvec):
    """solvePnP gives world->cam (p_cam = R_cw p_w + t_cw). Return camera-in-world."""
    R_cw, _ = cv2.Rodrigues(rvec)
    R_wc = R_cw.T
    t_wc = (-R_wc @ tvec).ravel()
    return t_wc, R_wc


def rot_err_deg(R_a, R_b):
    return np.rad2deg(np.abs(Rotation.from_matrix(R_a.T @ R_b).magnitude()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--queries', default=None,
                    help='eval-set directory (default queries/<map_id>)')
    ap.add_argument('--gt', default=None, help='default <queries>/gt_poses.json')
    ap.add_argument('--q-feats', default=None, help='default <queries>/feats-...h5')
    ap.add_argument('--q-global', default=None, help='default <queries>/global-feats-...h5')
    ap.add_argument('--map-feats', default=None, help="default the map's local features")
    ap.add_argument('--map-global', default=None, help="default the map's global features")
    ap.add_argument('--lifted', default=None, help='default <map>/keyframes/lifted-points.h5')
    ap.add_argument('--pairs', default=None, help='default <queries>/pairs-netvlad.txt')
    ap.add_argument('--matches', default=None, help='default <queries>/matches-lightglue.h5')
    ap.add_argument('--out', default=None, help='default <queries>/localization_results.json')
    ap.add_argument('--topk', type=int, default=10, help='retrieved candidates per query')
    ap.add_argument('--reproj-thresh', type=float, default=8.0, help='RANSAC reprojection threshold (px)')
    ap.add_argument('--min-inliers', type=int, default=12)
    ap.add_argument('--skip-match', action='store_true', help='reuse existing pairs/matches')
    args = ap.parse_args()

    m = mapdb.load(args.map)
    m.fill(args, queries='queries', map_feats='feats', map_global='globals', lifted='lifted')
    q = Path(args.queries)
    for flag, name in (('gt', 'gt_poses.json'),
                       ('q_feats', Path(m.feats).name), ('q_global', Path(m.globals).name),
                       ('pairs', 'pairs-netvlad.txt'), ('matches', 'matches-lightglue.h5'),
                       ('out', 'localization_results.json')):
        if getattr(args, flag) is None:
            setattr(args, flag, str(q / name))

    with open(args.gt) as f:
        gt = json.load(f)
    intr = gt['pinhole_intrinsics']
    K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
    queries = gt['queries']

    if not args.skip_match:
        print(f'[retrieval] NetVLAD top-{args.topk} ...')
        pairs_from_retrieval.main(Path(args.q_global), Path(args.pairs), args.topk,
                                  db_descriptors=Path(args.map_global))
        print('[matching] SuperPoint + LightGlue ...')
        match_features.main(match_confs['superpoint+lightglue'], Path(args.pairs),
                            features=Path(args.q_feats), matches=Path(args.matches),
                            features_ref=Path(args.map_feats))

    # query -> list of retrieved db keyframes
    retrieved = {}
    for line in Path(args.pairs).read_text().splitlines():
        q, d = line.split()
        retrieved.setdefault(q, []).append(d)

    results = []
    with h5py.File(args.q_feats, 'r') as qf, h5py.File(args.map_feats, 'r') as mf, \
         h5py.File(args.lifted, 'r') as lif, h5py.File(args.matches, 'r') as mt:

        lut_cache = {}
        for qi, q in enumerate(queries):
            qname = Path(q['image']).name
            qkp = qf[qname]['keypoints'][:]
            pts2d, pts3d = [], []

            for dname in retrieved.get(qname, []):
                pair = names_to_pair(qname, dname)
                if pair not in mt:
                    continue
                m0 = mt[pair]['matches0'][:]           # (Nq,) db kp index or -1
                valid = np.nonzero(m0 >= 0)[0]
                if valid.size == 0:
                    continue
                if dname not in lut_cache:
                    n_kp = mf[dname]['keypoints'].shape[0]
                    kp_idx = lif[dname]['kp_idx'][:]
                    lut = np.full(n_kp, -1, np.int64)
                    lut[kp_idx] = np.arange(len(kp_idx))
                    lut_cache[dname] = (lut, lif[dname]['xyz'][:])
                lut, xyz = lut_cache[dname]
                pos = lut[m0[valid]]                   # -> row in xyz, or -1 if kp had no 3D
                has3d = pos >= 0
                if not has3d.any():
                    continue
                pts2d.append(qkp[valid[has3d]])
                pts3d.append(xyz[pos[has3d]])

            rec = {'id': q['id'], 'image': qname, 'dist_to_nearest_kf': q['dist_to_nearest_kf']}
            if not pts2d:
                rec.update(success=False, reason='no 2D-3D correspondences', n_corr=0)
                results.append(rec); continue

            pts2d = np.concatenate(pts2d).astype(np.float64)
            pts3d = np.concatenate(pts3d).astype(np.float64)
            rec['n_corr'] = int(len(pts2d))

            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                pts3d, pts2d, K, None, flags=cv2.SOLVEPNP_EPNP,
                reprojectionError=args.reproj_thresh, iterationsCount=10000, confidence=0.9999)
            n_inl = 0 if inl is None else len(inl)
            if not ok or n_inl < args.min_inliers:
                rec.update(success=False, reason=f'PnP failed / {n_inl} inliers', n_inliers=int(n_inl))
                results.append(rec); continue

            # refine on inliers
            inl = inl.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(pts3d[inl], pts2d[inl], K, None, rvec, tvec)
            t_wc, R_wc = pose_from_pnp(rvec, tvec)

            gt_t = np.array(q['gt_t_world_cam'])
            gt_R = Rotation.from_quat(q['gt_q_world_cam']).as_matrix()
            rec.update(success=True, n_inliers=int(n_inl),
                       pos_err_m=float(np.linalg.norm(t_wc - gt_t)),
                       rot_err_deg=float(rot_err_deg(R_wc, gt_R)),
                       t_world_cam=t_wc.tolist(),
                       q_world_cam=Rotation.from_matrix(R_wc).as_quat().tolist())
            results.append(rec)
            if qi % 40 == 0:
                print(f'  [{qi}/{len(queries)}] {qname}: {rec["n_corr"]} corr, '
                      f'{n_inl} inl, err {rec["pos_err_m"]:.2f} m / {rec["rot_err_deg"]:.2f} deg')

    with open(args.out, 'w') as f:
        json.dump({'topk': args.topk, 'results': results}, f, indent=1)

    ok = [r for r in results if r.get('success')]
    pe = np.array([r['pos_err_m'] for r in ok]); re_ = np.array([r['rot_err_deg'] for r in ok])
    print(f'\n=== Phase 3 step 10: single-image localization ===')
    print(f'queries              : {len(results)}')
    print(f'localized            : {len(ok)}  ({100*len(ok)/len(results):.1f}%)')
    if len(ok):
        print(f'position error (m)   : median {np.median(pe):.3f}  p90 {np.percentile(pe,90):.3f}  max {pe.max():.2f}')
        print(f'rotation error (deg) : median {np.median(re_):.2f}  p90 {np.percentile(re_,90):.2f}  max {re_.max():.2f}')
        for thr in (0.10, 0.25, 0.50, 1.00, 5.00):
            print(f'  within {thr:4.2f} m     : {100*(pe<thr).mean():5.1f}%')
        print(f'inliers              : median {np.median([r["n_inliers"] for r in ok]):.0f}')
        gross = pe > 5.0
        print(f'gross failures >5 m  : {gross.sum()} / {len(ok)}  <- aliasing suspects')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
