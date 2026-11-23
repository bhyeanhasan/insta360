#!/usr/bin/env python3
"""Insta360 step 3 -- camera poses + 3D points, metric and gravity-aligned, no LiDAR.

This is what FAST-LIO2 is in the LiDAR path. Stages (each is skipped when its
output already exists; --force redoes from the named stage on):

  features  SuperPoint (local_conf) + NetVLAD (global_conf) on every view;
            keypoints on the ignore-mask / outside the lens circle are dropped
  pairs     sequential: same view at lags seq_lags, + yaw-neighbour views at lag 1
  match     LightGlue
  sfm1      COLMAP incremental SfM with ONE RIG of all views of an instant:
            intrinsics and view<-IMU extrinsics are known (Kalibr) and held fixed
  scale1    metric scale + gravity from the IMU (see imu_scale())
  loops     loop-closure pairs: views close in space (from sfm1, now in metres),
            looking the same way, far apart in time; + NetVLAD retrieval pairs
  sfm2      SfM again with all pairs -- this is what removes the drift
  scale2    IMU scale + gravity again -> final

Out: output/work/<id>/sfm/final/ (metric COLMAP model, world = gravity-aligned,
     origin at the first frame's IMU), trajectory_imu.tum (IMU body pose, like
     FAST-LIO2's /Odometry), trajectory_cam0.tum, report.json.

    python pipeline/insta360/reconstruct.py --map <id>
    ... --force sfm2        # redo from sfm2 on
    ... --no-loops          # single pass (faster, drifts more)

GPU is used for features/matching when torch sees one; SfM is CPU (pycolmap).
"""
import os, sys
if sys.platform == 'darwin':   # macOS: torch and pycolmap each bundle libomp; without this the 2nd aborts
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pycolmap
from scipy.interpolate import make_smoothing_spline
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import (G, REF_SENSOR, hloc_worker, map_kalibr, load_map, load_views_meta,
                                           params, parse_view_name, sensor_T_view_imu, sensors,
                                           sensors_ref_first, stamps, tum_line, view_name, work_dir)

STAGES = ['features', 'pairs', 'match', 'sfm1', 'scale1', 'loops', 'sfm2', 'scale2']


# ----------------------------------------------------------------------------- features
def list_views(views, p):
    names = []
    for s in sensors(p):
        names += [f'{s}/{f.name}' for f in sorted((views / s).glob('*.jpg'))]
    if not names:
        raise SystemExit(f'no views in {views} -- run make_views.py first')
    return names


def extract(views, names, S, p):
    lst = S / 'image_list.txt'
    lst.write_text('\n'.join(names) + '\n')
    print(f'  {len(names)} views: {p["local_conf"]} keypoints, then {p["global_conf"]} descriptors '
          f'(the longest part on CPU)', flush=True)
    raw = hloc_worker('extract', p['local_conf'], views, S, lst)[-1]
    glob = hloc_worker('extract', p['global_conf'], views, S, lst)[-1]
    return Path(raw), Path(glob)


def mask_features(raw, views, names, out, p):
    """Drop keypoints on the view's ignore-mask, outside the lens circle, or on mask_hsv."""
    masks = {s: cv2.imread(str(views / 'masks' / f'{s}.png'), 0) > 0 for s in sensors(p)}
    kept = tot = 0
    with h5py.File(raw, 'r') as src, h5py.File(out, 'w') as dst:
        for n in names:
            s, _ = parse_view_name(n)
            kp = src[n]['keypoints'][:]
            img = cv2.imread(str(views / n))
            bad = masks[s] | (cv2.dilate((img.max(-1) < 3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            if p.get('mask_hsv'):
                *hr, smin, vmin = p['mask_hsv']
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                hit = np.zeros(hsv.shape[:2], bool)
                for h0, h1 in hr:
                    hit |= (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1)
                hit &= (hsv[..., 1] > smin) & (hsv[..., 2] > vmin)
                bad |= cv2.dilate(hit.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            u = np.clip(np.round(kp[:, 0]).astype(int), 0, img.shape[1] - 1)
            v = np.clip(np.round(kp[:, 1]).astype(int), 0, img.shape[0] - 1)
            keep = ~bad[v, u]
            g = dst.create_group(n)
            for k in src[n].keys():
                d = src[n][k][:]
                if k == 'descriptors':
                    d = d[:, keep]
                elif k in ('keypoints', 'scores'):
                    d = d[keep]
                g.create_dataset(k, data=d)
            kept += keep.sum()
            tot += len(keep)
    print(f'  masked features: kept {kept}/{tot} keypoints ({100 * kept / max(tot, 1):.1f}%)')


# ----------------------------------------------------------------------------- pairs
def azimuth_ring(cams, meta, p):
    """Views sorted by horizontal azimuth in the IMU frame -> neighbours in yaw."""
    up = np.array(meta['up_imu'])
    az = {}
    for s in sensors(p):
        z = np.linalg.inv(sensor_T_view_imu(cams, meta, s))[:3, :3] @ np.array([0, 0, 1.0])
        z = z - up * (z @ up)
        ref = np.cross(up, [1, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1, 0])
        az[s] = np.arctan2(np.cross(ref, z) @ up, ref @ z)
    return sorted(az, key=az.get)


def sequential_pairs(names, ring, p):
    by_idx = {}
    for n in names:
        s, i = parse_view_name(n)
        by_idx.setdefault(i, set()).add(s)
    idxs = sorted(by_idx)
    P = set()
    for a, i in enumerate(idxs):
        for lag in p['seq_lags']:
            if a + lag >= len(idxs):
                break
            j = idxs[a + lag]
            for s in by_idx[i] & by_idx[j]:
                P.add((view_name(s, i), view_name(s, j)))
            if lag == 1:
                for k, s in enumerate(ring):
                    for d in (-1, 1):
                        t = ring[(k + d) % len(ring)]
                        if s in by_idx[i] and t in by_idx[j]:
                            P.add((view_name(s, i), view_name(t, j)))
    return P


def write_pairs(path, P):
    path.write_text('\n'.join(f'{a} {b}' for a, b in sorted(P)) + '\n')


def read_pairs(path):
    return [tuple(l.split()) for l in path.read_text().splitlines() if l.strip()]


def match(pairs_path, feats, matches, p):
    n = sum(1 for _ in open(pairs_path))
    print(f'  matching {n} pairs with {p["match_conf"]}', flush=True)
    hloc_worker('match', p['match_conf'], pairs_path, feats, matches)


# ----------------------------------------------------------------------------- SfM
def run_sfm(out, names, pairs_path, feats, matches, views, cams, meta, p):
    from hloc.utils.io import get_matches
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    db_path = out / 'database.db'
    pin = meta['pinhole']
    T_ref = sensor_T_view_imu(cams, meta, REF_SENSOR)
    db = pycolmap.Database.open(db_path)
    cam_ids = {}
    for s in sensors_ref_first(p):
        c = pycolmap.Camera(model='PINHOLE', width=pin['width'], height=pin['height'],
                            params=[pin['fx'], pin['fy'], pin['cx'], pin['cy']])
        cam_ids[s] = db.write_camera(c)
    ids = {}
    with h5py.File(feats, 'r') as f:
        for n in sorted(names, key=lambda n: (sensors_ref_first(p).index(n.split('/')[0]), n)):
            iid = db.write_image(pycolmap.Image(name=n, camera_id=cam_ids[n.split('/')[0]]))
            ids[n] = iid
            db.write_keypoints(iid, f[n]['keypoints'][:].astype(np.float64) + 0.5)   # COLMAP pixel centres
    pairs = read_pairs(pairs_path)
    for a, b in pairs:
        mt, _ = get_matches(matches, a, b)
        db.write_matches(ids[a], ids[b], mt)
    db.close()
    rig_cams = []
    for s in sensors_ref_first(p):
        rc = pycolmap.RigConfigCamera(ref_sensor=(s == REF_SENSOR), image_prefix=f'{s}/')
        if s != REF_SENSOR:
            T = sensor_T_view_imu(cams, meta, s) @ np.linalg.inv(T_ref)       # cam_from_rig
            rc.cam_from_rig = pycolmap.Rigid3d(pycolmap.Rotation3d(T[:3, :3]), T[:3, 3])
        rig_cams.append(rc)
    db = pycolmap.Database.open(db_path)
    pycolmap.apply_rig_config([pycolmap.RigConfig(cameras=rig_cams)], db)
    print(f'  database: {db.num_images()} images, {db.num_frames()} rig frames, {len(pairs)} pairs')
    db.close()
    pycolmap.verify_matches(db_path, pairs_path, options=pycolmap.TwoViewGeometryOptions())
    o = pycolmap.IncrementalPipelineOptions()
    o.ba_refine_focal_length = False
    o.ba_refine_principal_point = False
    o.ba_refine_extra_params = False
    o.ba_refine_sensor_from_rig = False
    (out / 'models').mkdir()
    recs = pycolmap.incremental_mapping(db_path, views, out / 'models', options=o)
    if not recs:
        raise SystemExit('SfM reconstructed nothing -- check views (texture, motion blur) and matches')
    best = max(recs.values(), key=lambda r: r.num_reg_frames())
    n_frames = len({parse_view_name(n)[1] for n in names})
    print(f'  SfM: {len(recs)} model(s); largest has {best.num_reg_frames()}/{n_frames} rig frames, '
          f'{best.num_points3D()} points, reproj {best.compute_mean_reprojection_error():.2f} px')
    if len(recs) > 1:
        print(f'  !! the walk broke into {len(recs)} pieces; only the largest is kept. '
              f'Frames in the others are NOT in the map.')
    (out / 'model').mkdir()
    best.write(out / 'model')
    return best


def frame_poses(rec, cams, meta):
    """[(frame idx, T_world_imu)] from a rig model (rig frame == REF_SENSOR view)."""
    T_ref = sensor_T_view_imu(cams, meta, REF_SENSOR)
    out = []
    for fr in rec.frames.values():
        if not fr.has_pose:
            continue
        idx = parse_view_name(rec.images[next(iter(fr.image_ids)).id].name)[1]
        T = np.eye(4)
        T[:3] = fr.rig_from_world.matrix()
        out.append((idx, np.linalg.inv(np.linalg.inv(T_ref) @ T)))
    return sorted(out)


# ----------------------------------------------------------------------------- IMU scale
def imu_scale(rec, cams, meta, work, p):
    """Metric scale + gravity, linear least squares over 1 s windows [ta, tb]:
        sum R_wi(t) f(t) dt = s (v(tb) - v(ta)) - g dt + (sum R_wi dt) b_a
    v: derivative of a smoothing spline of the SfM IMU positions; R_wi(t): the SfM
    rotation at ta propagated with the gyro. Unknowns s, g (3), accel bias b_a (3).
    |g| = 9.81 is NOT imposed, so it is a free check of the whole chain."""
    st = stamps(work)
    dt_ci = cams[p['cams'][0]].dt
    poses = [(st[i] + dt_ci, T) for i, T in frame_poses(rec, cams, meta)]
    t = np.array([x[0] for x in poses])
    P = np.array([x[1][:3, 3] for x in poses])
    R = [x[1][:3, :3] for x in poses]
    imu = pd.read_csv(work / 'frames' / 'imu.csv').values
    ti, gyr, acc = imu[:, 0], imu[:, 1:4], imu[:, 4:7]
    spl = [make_smoothing_spline(t, P[:, k], lam=0.05) for k in range(3)]
    dspl = [s.derivative() for s in spl]
    vel = lambda x: np.array([d(x) for d in dspl])
    rows, rhs, WIN = [], [], 1.0
    for a in range(len(t) - 1):
        t0, t1 = t[a], t[a] + WIN
        inwin = t[(t >= t0) & (t <= t1)]
        if t1 > t[-1] or (len(inwin) > 1 and np.diff(inwin).max() > 1.5):
            continue
        msk = (ti >= t0) & (ti < t1)
        if msk.sum() < 50:
            continue
        Rc = R[a].copy()
        I, A = np.zeros(3), np.zeros((3, 3))
        for w_, f_, d_ in zip(gyr[msk], acc[msk], np.diff(np.append(ti[msk], t1))):
            I += Rc @ f_ * d_
            A += Rc * d_
            Rc = Rc @ Rotation.from_rotvec(w_ * d_).as_matrix()
        rows.append(np.hstack([(vel(t1) - vel(t0))[:, None], -np.eye(3) * WIN, A]))
        rhs.append(I)
    if len(rows) < 10:
        raise SystemExit(f'only {len(rows)} IMU windows -- recording too short or SfM too sparse')
    Am, bv = np.vstack(rows), np.hstack(rhs)
    x = np.linalg.lstsq(Am, bv, rcond=None)[0]
    r = Am @ x - bv
    keep = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r)) + 1e-9
    x = np.linalg.lstsq(Am[keep], bv[keep], rcond=None)[0]
    s, g, b = float(x[0]), x[1:4], x[4:7]
    up = -g / np.linalg.norm(g)
    R_align = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    res = {'scale': s, 'g_norm': float(np.linalg.norm(g)), 'g_sfm': g.tolist(), 'acc_bias': b.tolist(),
           'R_align': R_align.tolist(), 'windows': len(rows), 'windows_used': int(keep.sum() // 3)}
    print(f'  IMU: scale {s:.4f}, |g| {res["g_norm"]:.3f} m/s^2 (9.81 expected), '
          f'acc bias {np.round(b, 3)}, {len(rows)} windows')
    return res


def apply_metric(rec, al, cams, meta, out_dir, work, p):
    """Scale + gravity-align the model in place, origin at the first frame's IMU; write it + TUM files."""
    rec.transform(pycolmap.Sim3d(al['scale'], pycolmap.Rotation3d(np.array(al['R_align'])), np.zeros(3)))
    poses = frame_poses(rec, cams, meta)
    o = poses[0][1][:3, 3].copy()
    rec.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(np.eye(3)), -o))
    poses = frame_poses(rec, cams, meta)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rec.write(out_dir)
    st = stamps(work)
    c0 = cams[p['cams'][0]]
    with open(out_dir.parent / 'trajectory_imu.tum', 'w') as f, \
            open(out_dir.parent / 'trajectory_cam0.tum', 'w') as g:
        f.write('# TUM: timestamp tx ty tz qx qy qz qw -- IMU body pose, gravity-aligned, metres (Insta360 SfM)\n')
        g.write('# TUM: timestamp tx ty tz qx qy qz qw -- cam0 (lens) pose\n')
        for i, T in poses:
            f.write(tum_line(st[i], T) + '\n')
            g.write(tum_line(st[i], T @ np.linalg.inv(c0.T_cam_imu)) + '\n')
    return poses


# ----------------------------------------------------------------------------- loops
def loop_pairs(rec, names, existing, glob_feats, st, p):
    have = set(existing) | {(b, a) for a, b in existing}
    ims = [im for im in rec.images.values() if im.has_pose]
    C = np.array([im.projection_center() for im in ims])
    D = np.array([im.viewing_direction() for im in ims])
    T = np.array([st[parse_view_name(im.name)[1]] for im in ims])
    new = set()
    for i in range(len(ims)):
        d = np.linalg.norm(C - C[i], axis=1)
        cand = np.where((d < p['loop_radius_m']) & (D @ D[i] > p['loop_min_cos'])
                        & (np.abs(T - T[i]) > p['loop_min_dt_s']))[0]
        for j in cand[np.argsort(d[cand])][:p['loop_per_image']]:
            pr = tuple(sorted((ims[i].name, ims[j].name)))
            if pr not in have:
                new.add(pr)
    n_geo = len(new)
    if p['retrieval_topk'] > 0:
        with h5py.File(glob_feats, 'r') as g:
            Dg = np.stack([g[n]['global_descriptor'][:] for n in names]).astype(np.float32)
        Tg = np.array([st[parse_view_name(n)[1]] for n in names])
        S = Dg @ Dg.T
        for r in range(len(names)):
            s = S[r].copy()
            s[np.abs(Tg - Tg[r]) <= p['loop_min_dt_s']] = -np.inf
            for c in np.argsort(-s)[:p['retrieval_topk']]:
                pr = tuple(sorted((names[r], names[c])))
                if pr not in have:
                    new.add(pr)
    print(f'  loop pairs: {n_geo} from geometry, {len(new) - n_geo} more from retrieval')
    return new


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--force', choices=STAGES, default=None, help='redo from this stage on')
    ap.add_argument('--no-loops', action='store_true', help='stop after scale1 (no loop-closure pass)')
    ap.add_argument('--local-conf', default=None, help='hloc extractor conf (default superpoint_max)')
    ap.add_argument('--global-conf', default=None, help='hloc retrieval conf (default netvlad)')
    ap.add_argument('--accept-gravity', action='store_true',
                    help='continue even if the IMU fit gives |g| outside 9.81 +- gravity_tol')
    args = ap.parse_args()
    m = load_map(args.map)
    p = params(m, {'local_conf': args.local_conf, 'global_conf': args.global_conf})
    work = work_dir(m)
    views, S = work / 'views', work / 'sfm'
    S.mkdir(exist_ok=True)
    cams = map_kalibr(m, p['cams'])
    meta = load_views_meta(work)
    st = stamps(work)
    names = list_views(views, p)
    redo = set(STAGES[STAGES.index(args.force):]) if args.force else set()
    state_f = S / 'state.json'
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    state = {k: v for k, v in state.items() if k not in redo}

    def done(stage, **info):
        state[stage] = info or True
        state_f.write_text(json.dumps(state, indent=1))

    feats = S / 'feats-masked.h5'
    matches = S / 'matches.h5'
    if 'features' not in state:
        print('[features]')
        raw, glob = extract(views, names, S, p)
        mask_features(raw, views, names, feats, p)
        done('features', raw=raw.name, glob=glob.name)
    glob = S / Path(state['features']['glob']).name

    seq = S / 'pairs-seq.txt'
    if 'pairs' not in state:
        print('[pairs]')
        ring = azimuth_ring(cams, meta, p)
        P = sequential_pairs(names, ring, p)
        write_pairs(seq, P)
        print(f'  {len(P)} sequential pairs; yaw ring {ring}')
        done('pairs', n=len(P))
    if 'match' not in state:
        print('[match]')
        if 'features' in redo and matches.exists():
            matches.unlink()
        match(seq, feats, matches, p)
        done('match')
    if 'sfm1' not in state:
        print('[sfm1]')
        run_sfm(S / 'sfm1', names, seq, feats, matches, views, cams, meta, p)
        done('sfm1')
    if 'scale1' not in state:
        print('[scale1]')
        al = imu_scale(pycolmap.Reconstruction(S / 'sfm1' / 'model'), cams, meta, work, p)
        apply_metric(pycolmap.Reconstruction(S / 'sfm1' / 'model'), al, cams, meta, S / 'metric1', work, p)
        done('scale1', **al)
    final_src, al = 'metric1', state['scale1']
    if not args.no_loops:
        allp = S / 'pairs-all.txt'
        if 'loops' not in state:
            print('[loops]')
            new = loop_pairs(pycolmap.Reconstruction(S / 'metric1'), names, read_pairs(seq), glob, st, p)
            write_pairs(S / 'pairs-loop.txt', new)
            match(S / 'pairs-loop.txt', feats, matches, p)
            write_pairs(allp, set(read_pairs(seq)) | new)
            done('loops', n=len(new))
        if 'sfm2' not in state:
            print('[sfm2]')
            run_sfm(S / 'sfm2', names, allp, feats, matches, views, cams, meta, p)
            done('sfm2')
        if 'scale2' not in state:
            print('[scale2]')
            al = imu_scale(pycolmap.Reconstruction(S / 'sfm2' / 'model'), cams, meta, work, p)
            apply_metric(pycolmap.Reconstruction(S / 'sfm2' / 'model'), al, cams, meta, S / 'metric2', work, p)
            done('scale2', **al)
        final_src, al = 'metric2', state['scale2']

    # ---- gate + publish
    ok_g = abs(al['g_norm'] - G) <= p['gravity_tol']
    final = S / 'final'
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(S / final_src, final)
    rec = pycolmap.Reconstruction(final)
    n_frames = len({parse_view_name(n)[1] for n in names})
    report = {'model': final_src, 'registered_frames': rec.num_reg_frames(), 'frames': n_frames,
              'points3D': rec.num_points3D(), 'mean_reproj_px': rec.compute_mean_reprojection_error(),
              'imu': al, 'gravity_ok': ok_g}
    (S / 'report.json').write_text(json.dumps(report, indent=1))
    m.update_manifest(insta360={**m.manifest.get('insta360', {}), 'reconstruction': {
        k: report[k] for k in ('model', 'registered_frames', 'frames', 'points3D', 'mean_reproj_px')}
        | {'scale': al['scale'], 'g_norm': al['g_norm']}})
    print(f'\nfinal ({final_src}): {report["registered_frames"]}/{n_frames} frames, '
          f'{report["points3D"]} points, |g| {al["g_norm"]:.3f}')
    if report['registered_frames'] < 0.9 * n_frames:
        print('  !! fewer than 90% of frames registered -- parts of the walk are missing from the map')
    if not ok_g:
        msg = (f'IMU fit |g| = {al["g_norm"]:.2f}, not 9.81 +- {p["gravity_tol"]}: scale/gravity are '
               f'not trustworthy (bad calibration, IMU-camera time offset, or a broken SfM)')
        if not args.accept_gravity:
            raise SystemExit('!! ' + msg + ' -- rerun with --accept-gravity to continue anyway')
        print('  !! ' + msg)
    print(f'-> {final}\nnext: python pipeline/insta360/build_keyframes.py --map {m.id}')


if __name__ == '__main__':
    main()
