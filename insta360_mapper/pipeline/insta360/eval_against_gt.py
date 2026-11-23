#!/usr/bin/env python3
"""Optional -- score an Insta360 map against a reference trajectory (e.g. the Hilti
LiDAR ground truth). The reference is used ONLY here, never to build the map.

1. Trajectory: the map's cam0 trajectory vs the reference -> ATE after SE3
   alignment (IMU scale kept as is) and the Sim3 scale correction (= scale error).
2. Localization: held-out frames (idx % sfm_step == sfm_step/2, never in the map)
   are rendered to views, posed by the reference (SE3-aligned into the map frame),
   written to output/work/<id>/eval/queries/ and localized with the LiDAR path's own localize.py.
   Reports the absolute error (includes map drift) and the error RELATIVE TO THE
   MAP (query vs nearest keyframe, both in map and in reference) -- the number
   that matters for "you are here" + routing inside one map.

    python pipeline/insta360/eval_against_gt.py --map <id> \\
        --gt groundtruth/floor_1_2025-05-05_run_1.txt --gt-frame cam0
"""
import os, sys
if sys.platform == 'darwin':   # macOS: torch and pycolmap each bundle libomp; without this the 2nd aborts
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import (hloc_worker, map_kalibr, load_map, load_views_meta, params,
                                           remap_tables, stamps, work_dir)


def read_tum(path):
    a = np.loadtxt(path, comments='#')
    return a[:, 0], a[:, 1:4], a[:, 4:8]          # t, xyz, quat xyzw


def interp(tq, t, xyz, q):
    ok = (tq >= t[0]) & (tq <= t[-1])
    T = np.tile(np.eye(4), (len(tq), 1, 1))
    T[ok, :3, :3] = Slerp(t, Rotation.from_quat(q))(tq[ok]).as_matrix()
    for k in range(3):
        T[ok, k, 3] = np.interp(tq[ok], t, xyz[:, k])
    return T, ok


def umeyama(src, dst, scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cs, cd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(cd.T @ cs / len(src))
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    s = np.trace(np.diag(D) @ Sg) / cs.var(0).sum() if scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def pose(t, q):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q).as_matrix()
    T[:3, 3] = t
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--gt', required=True, help='reference trajectory, TUM')
    ap.add_argument('--gt-frame', choices=['cam0', 'imu'], default='cam0',
                    help='which body the reference poses describe (Hilti: cam0)')
    ap.add_argument('--query-every', type=int, default=2, help='use every Nth held-out instant')
    ap.add_argument('--query-sensors', nargs='+', default=None, help='default: the middle view of each lens')
    ap.add_argument('--skip-localize', action='store_true')
    args = ap.parse_args()
    m = load_map(args.map)
    p = params(m)
    work = work_dir(m)
    cams = map_kalibr(m, p['cams'])
    meta = load_views_meta(work)
    st = stamps(work)
    out = m.gt_eval
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. trajectory
    gt_t, gt_x, gt_q = read_tum(args.gt)
    est_t, est_x, est_q = read_tum(work / 'sfm' / ('trajectory_cam0.tum' if args.gt_frame == 'cam0'
                                                   else 'trajectory_imu.tum'))
    Tg, ok = interp(est_t, gt_t, gt_x, gt_q)
    A, B = est_x[ok], Tg[ok, :3, 3]
    s3, R3, t3 = umeyama(A, B, scale=True)
    _, R, t = umeyama(A, B, scale=False)
    e_se3 = np.linalg.norm((A @ R.T + t) - B, axis=1)
    e_sim3 = np.linalg.norm((s3 * A @ R3.T + t3) - B, axis=1)
    length = np.linalg.norm(np.diff(B, axis=0), axis=1).sum()
    traj = {'poses_compared': int(ok.sum()), 'path_length_m': float(length),
            'ate_se3_rmse_m': float(np.sqrt((e_se3 ** 2).mean())), 'ate_se3_max_m': float(e_se3.max()),
            'sim3_scale_correction': float(s3), 'scale_error_pct': float(100 * abs(s3 - 1)),
            'ate_sim3_rmse_m': float(np.sqrt((e_sim3 ** 2).mean()))}
    print('trajectory vs reference:', json.dumps(traj, indent=1))
    T_map_gt = np.eye(4)
    T_map_gt[:3, :3] = R.T
    T_map_gt[:3, 3] = -R.T @ t
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 7))
    plt.plot(B[:, 0], B[:, 1], 'k-', lw=1, label='reference')
    E = A @ R.T + t
    plt.plot(E[:, 0], E[:, 1], 'r-', lw=1, label=f'Insta360 map (ATE {traj["ate_se3_rmse_m"]:.2f} m)')
    plt.axis('equal')
    plt.legend()
    plt.title(f'{m.id} vs reference')
    plt.savefig(out / 'trajectory_vs_reference.png', dpi=100)

    # ---- 2. held-out queries
    half = p['sfm_step'] // 2
    if half % p['frame_step']:
        raise SystemExit('held-out frames need sfm_step/2 to be a multiple of frame_step')
    q_sensors = args.query_sensors or [f'{c}_v{len(p["yaws_deg"]) // 2}' for c in p['cams']]
    Q = m.queries
    if Q.exists():
        shutil.rmtree(Q)            # hloc silently reuses features for known names (README)
    (Q / 'images').mkdir(parents=True)
    T_c0_imu = cams[p['cams'][0]].T_cam_imu
    tables = {s: remap_tables(cams[s.split('_')[0]], meta['R_cam_view'][s], p) for s in q_sensors}
    frames = sorted(int(f.stem) for f in (work / 'frames' / p['cams'][0]).glob('*.jpg')
                    if int(f.stem) % p['sfm_step'] == half)[::args.query_every]
    kfs = json.loads(m.poses.read_text())['keyframes']
    kpos = np.array([k['t_world_cam'] for k in kfs])
    queries = []
    for idx in frames:
        Tq, okq = interp(np.array([st[idx]]), gt_t, gt_x, gt_q)
        if not okq[0]:
            continue
        T_g_body = Tq[0]
        T_g_imu = T_g_body @ T_c0_imu if args.gt_frame == 'cam0' else T_g_body
        for s in q_sensors:
            c = s.split('_')[0]
            src = work / 'frames' / c / f'{idx:06d}.jpg'
            if not src.exists():
                continue
            img = cv2.remap(cv2.imread(str(src)), *tables[s], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            name = f'q_{idx:06d}_{s}.jpg'
            cv2.imwrite(str(Q / 'images' / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            T_v = np.eye(4)
            T_v[:3, :3] = meta['R_cam_view'][s]
            T = T_map_gt @ T_g_imu @ np.linalg.inv(cams[c].T_cam_imu) @ T_v
            queries.append({'id': len(queries), 'image': f'images/{name}', 'timestamp': st[idx],
                            'gt_t_world_cam': T[:3, 3].tolist(),
                            'gt_q_world_cam': Rotation.from_matrix(T[:3, :3]).as_quat().tolist(),
                            'dist_to_nearest_kf': float(np.linalg.norm(kpos - T[:3, 3], axis=1).min())})
    (Q / 'gt_poses.json').write_text(json.dumps({
        'pinhole_intrinsics': meta['pinhole'], 'T_map_gt': T_map_gt.tolist(),
        'gt_source': f'{args.gt} ({args.gt_frame}), SE3-aligned to the map -- scoring only',
        'queries': queries}, indent=1))
    print(f'{len(queries)} held-out queries -> {Q}')
    result = {'trajectory': traj, 'n_queries': len(queries)}
    if not args.skip_localize:
        lst = Q / 'image_list.txt'
        lst.write_text('\n'.join(q['image'].split('/')[-1] for q in queries) + '\n')
        # localize.py looks for query features under the MAP's feature file name
        hloc_worker('extract', p['local_conf'], Q / 'images', Q, lst, Path(m.feats).stem)
        hloc_worker('extract', p['global_conf'], Q / 'images', Q, lst)
        hloc_worker('script', mapdb.ROOT / 'pipeline/localization/localize.py', '--map', m.id, '--queries', Q)
        res = {r['image']: r for r in json.loads((Q / 'localization_results.json').read_text())['results']}
        # error relative to the map: compare query-vs-nearest-keyframe in the map and in the reference
        kT = [pose(k['t_world_cam'], k['q_world_cam']) for k in kfs]
        kref = {}
        for k in kfs:
            Tk, okk = interp(np.array([k['timestamp']]), gt_t, gt_x, gt_q)
            if okk[0]:
                T_g_imu = Tk[0] @ T_c0_imu if args.gt_frame == 'cam0' else Tk[0]
                c = k['sensor'].split('_')[0]
                T_v = np.eye(4)
                T_v[:3, :3] = meta['R_cam_view'][k['sensor']]
                kref[k['id']] = T_map_gt @ T_g_imu @ np.linalg.inv(cams[c].T_cam_imu) @ T_v
        ids = np.array(list(kref))
        absd, reld, relr = [], [], []
        for q in queries:
            r = res[Path(q['image']).name]
            if not r.get('success'):
                continue
            Tl, Tg_ = pose(r['t_world_cam'], r['q_world_cam']), pose(q['gt_t_world_cam'], q['gt_q_world_cam'])
            i = ids[np.argmin(np.linalg.norm(kpos[ids] - Tg_[:3, 3], axis=1))]
            Am = np.linalg.inv(kT[i]) @ Tl
            Bm = np.linalg.inv(kref[i]) @ Tg_
            absd.append(r['pos_err_m'])
            reld.append(np.linalg.norm(Am[:3, 3] - Bm[:3, 3]))
            relr.append(np.degrees(Rotation.from_matrix(Am[:3, :3].T @ Bm[:3, :3]).magnitude()))
        absd, reld, relr = map(np.array, (absd, reld, relr))
        loc = {'localized': int(len(absd)), 'of': len(queries)}
        if len(absd):
            loc |= {'abs_median_m': float(np.median(absd)), 'abs_p90_m': float(np.percentile(absd, 90)),
                    'rel_median_m': float(np.median(reld)), 'rel_p90_m': float(np.percentile(reld, 90)),
                    'rel_rot_median_deg': float(np.median(relr)),
                    'rel_within_5cm_pct': float(100 * (reld < 0.05).mean()),
                    'rel_within_10cm_pct': float(100 * (reld < 0.10).mean())}
        result['localization'] = loc
        print('localization:', json.dumps(loc, indent=1))
    (out / 'insta360_eval.json').write_text(json.dumps(result, indent=1))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
