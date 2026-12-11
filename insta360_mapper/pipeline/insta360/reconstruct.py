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
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import (G, REF_SENSOR, hloc_worker, map_kalibr, load_map, load_views_meta,
                                           params, parse_view_name, sensor_T_view_imu, sensors,
                                           sensors_ref_first, stamps, tum_line, view_name, work_dir)

STAGES = ['features', 'pairs', 'match', 'sfm1', 'scale1', 'loops', 'sfm2', 'scale2', 'drift']
MAX_ACC_BIAS = 0.5          # m/s^2: a larger fitted accelerometer bias means timing/calibration/SfM trouble
DRIFT_SPREAD_PCT = 10.0     # correct scale drift when the halves of the walk disagree by more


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
            pm = views / 'people' / n.replace('.jpg', '.png')
            if pm.exists():                              # people, incl. the person holding the camera
                bad |= cv2.imread(str(pm), 0) > 0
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


def _posed(x):
    """pycolmap 4.x: Frame.has_pose is a method, Image.has_pose a property."""
    h = x.has_pose
    return h() if callable(h) else h


def frame_poses(rec, cams, meta):
    """[(frame idx, T_world_imu)] from a rig model (rig frame == REF_SENSOR view)."""
    T_ref = sensor_T_view_imu(cams, meta, REF_SENSOR)
    out = []
    for fr in rec.frames.values():
        if not _posed(fr):
            continue
        idx = parse_view_name(rec.images[next(iter(fr.image_ids)).id].name)[1]
        T = np.eye(4)
        T[:3] = fr.rig_from_world.matrix()
        out.append((idx, np.linalg.inv(np.linalg.inv(T_ref) @ T)))
    return sorted(out)


# ----------------------------------------------------------------------------- bad frames
def find_jumps(t, P, thresh=3.0, max_frac=0.1):
    """Indices (into t/P) of misregistered frames: a frame that sits far off the path
    interpolated through its kept neighbours, measured in local step lengths. Removed
    greedily, worst first, so a run of several bad frames is found too. Scale-free."""
    n = len(t); keep = np.ones(n, bool); bad = []
    g = np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))
    for _ in range(int(max_frac * n)):
        ks = np.where(keep)[0]
        steps = np.linalg.norm(np.diff(P[ks], axis=0), axis=1)
        best, bk = 0.0, None
        for j in range(1, len(ks) - 1):
            a, k, b = ks[j - 1], ks[j], ks[j + 1]
            # interpolate across up to 3 kept neighbours each side for robustness
            lo, hi = ks[max(0, j - 3)], ks[min(len(ks) - 1, j + 3)]
            ref = []
            for (u, v) in ((a, b), (lo, hi)):
                w = (t[k] - t[u]) / (t[v] - t[u])
                ref.append(np.linalg.norm(P[k] - (P[u] + w * (P[v] - P[u]))))
            dev = min(ref)
            loc = np.median(steps[max(0, j - 8):j + 8])
            sc = dev / max(loc, 0.2 * g)
            if sc > best:
                best, bk = sc, k
        if best <= thresh:
            break
        keep[bk] = False; bad.append(int(bk))
    return sorted(bad)


def drop_misregistered(rec, cams, meta, work):
    """Deregister rig frames that SfM placed far off the walked path (a few frames glued to a
    similar-looking place elsewhere). They would poison the IMU scale and put wrong keyframes
    in the map. Scale-free test on the trajectory alone; returns the removed frame indices."""
    st = stamps(work)
    poses = frame_poses(rec, cams, meta)
    t = np.array([st[i] for i, _ in poses])
    P = np.array([T[:3, 3] for _, T in poses])
    bad = [poses[k][0] for k in find_jumps(t, P)]
    if bad:
        by_idx = {}
        for fid in rec.reg_frame_ids():
            fr = rec.frame(fid)
            by_idx[parse_view_name(rec.images[next(iter(fr.image_ids)).id].name)[1]] = fid
        for i in bad:
            rec.deregister_frame(by_idx[i])
        print(f'  removed {len(bad)} misregistered frame(s) (off the walked path): '
              + ', '.join(f'{i} (t={st[i]:.1f}s)' for i in bad))
    return bad


def load_clean(path, cams, meta, work):
    rec = pycolmap.Reconstruction(path)
    return rec, drop_misregistered(rec, cams, meta, work)


# ----------------------------------------------------------------------------- IMU scale
def _preintegrate(R0, ti, gyr, acc, t0, t1):
    """IMU preintegration over [t0, t1] in the world frame, starting from rotation R0 (world <- imu):
    alpha = sum of R f over position, beta = over velocity, and their derivatives w.r.t. an
    accelerometer bias (A2, A1). Rotation is propagated with the gyro."""
    m = (ti >= t0) & (ti < t1)
    R = R0.copy()
    al, be = np.zeros(3), np.zeros(3)
    A2, A1 = np.zeros((3, 3)), np.zeros((3, 3))
    for w, f, dt in zip(gyr[m], acc[m], np.diff(np.append(ti[m], t1))):
        a = R @ f
        al += be * dt + 0.5 * a * dt * dt
        A2 += A1 * dt + 0.5 * R * dt * dt
        be += a * dt
        A1 += R * dt
        R = R @ Rotation.from_rotvec(w * dt).as_matrix()
    return al, be, A2, A1


def _scale_lsq(t, P, Rs, ti, gyr, acc, frames, g_fixed=None):
    """Joint linear least squares (VINS-Mono style visual-inertial initialization) over
    consecutive SfM frames k -> k+1, unknowns x = [s, (g(3)), b_a(3), v_0 .. v_{N-1}]:
        s (p_k+1 - p_k) - v_k dt - 1/2 g dt^2 + A2 b_a = alpha_k
        v_k+1 - v_k - g dt + A1 b_a = beta_k
    p: SfM IMU positions (unknown scale), rotations from SfM + gyro. With g_fixed (a vector in
    the SfM frame, |g| = 9.81) gravity is known and only s, b_a and velocities are solved: a
    camera carried upright cannot tell |g| from the vertical accelerometer bias, and leaving
    both free lets small tilts fit noise. Robust: Huber-weighted (IRLS) over intervals."""
    N = len(frames)
    ng = 0 if g_fixed is not None else 3
    nx = 1 + ng + 3 + 3 * N
    ib, iv = 1 + ng, 4 + ng
    Gv = np.zeros(3) if g_fixed is None else np.asarray(g_fixed, float)
    rows, rhs = [], []
    med = np.median(np.diff(t[frames]))
    for j in range(N - 1):
        k, k1 = frames[j], frames[j + 1]
        dt = t[k1] - t[k]
        if dt > 1.6 * med + 0.05:
            continue                                   # a gap: no constraint across it
        al, be, A2, A1 = _preintegrate(Rs[k], ti, gyr, acc, t[k], t[k1])
        r = np.zeros((3, nx))
        r[:, 0] = P[k1] - P[k]
        if ng:
            r[:, 1:4] = -0.5 * np.eye(3) * dt * dt
        r[:, ib:ib + 3] = A2
        r[:, iv + 3 * j:iv + 3 + 3 * j] = -np.eye(3) * dt
        rows.append(r)
        rhs.append(al + 0.5 * Gv * dt * dt)
        r = np.zeros((3, nx))
        if ng:
            r[:, 1:4] = -np.eye(3) * dt
        r[:, ib:ib + 3] = A1
        r[:, iv + 3 * j:iv + 3 + 3 * j] = -np.eye(3)
        r[:, iv + 3 + 3 * j:iv + 6 + 3 * j] = np.eye(3)
        rows.append(r)
        rhs.append(be + Gv * dt)
    if len(rows) < 20:
        raise SystemExit(f'only {len(rows) // 2} usable frame intervals for the IMU scale -- recording too short '
                         f'or the reconstruction too sparse')
    A, b = np.vstack(rows), np.hstack(rhs)
    w = np.ones(len(b) // 3)
    for _ in range(10):                                # Huber IRLS on per-interval residuals
        sw = np.repeat(np.sqrt(w), 3)
        x = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
        r = np.linalg.norm((A @ x - b).reshape(-1, 3), axis=1)
        c = 1.5 * np.median(r) + 1e-12
        w = np.where(r < c, 1.0, c / r)
    g = x[1:4] if ng else Gv
    return x[0], g, x[ib:ib + 3], len(rows) // 2


def _gravity_dir(t, Rs, ti, gyr, acc, frames):
    """Gravity direction in the SfM frame: the walk's mean specific force R f (net motion
    acceleration averages out over minutes); returns g = -9.81 * up."""
    S, T = np.zeros(3), 0.0
    for k, k1 in zip(frames[:-1], frames[1:]):
        _, be, _, _ = _preintegrate(Rs[k], ti, gyr, acc, t[k], t[k1])
        S += be
        T += t[k1] - t[k]
    up = S / np.linalg.norm(S)
    return -G * up


def imu_scale(rec, cams, meta, work, p):
    """Metric scale + gravity from the IMU: joint least squares of scale, accelerometer bias and
    every frame's velocity from IMU preintegration between consecutive SfM frames (the standard
    visual-inertial initialization), with gravity known (|g| = 9.81, direction from the mean
    accelerometer reading). A second fit with gravity free is reported as a check, and the two
    halves of the walk are solved separately; their disagreement is the scale uncertainty."""
    st = stamps(work)
    dt_ci = cams[p['cams'][0]].dt
    poses = [(st[i] + dt_ci, T) for i, T in frame_poses(rec, cams, meta)]
    t = np.array([x[0] for x in poses])
    P = np.array([x[1][:3, 3] for x in poses])
    Rs = [x[1][:3, :3] for x in poses]
    imu = pd.read_csv(work / 'frames' / 'imu.csv').values
    ti, gyr, acc = imu[:, 0], imu[:, 1:4], imu[:, 4:7]
    n = len(t)
    allf = list(range(n))
    g = _gravity_dir(t, Rs, ti, gyr, acc, allf)
    s, _, b, nint = _scale_lsq(t, P, Rs, ti, gyr, acc, allf, g_fixed=g)
    s_free, g_free, b_free, _ = _scale_lsq(t, P, Rs, ti, gyr, acc, allf)
    halves = []
    for sub in (range(0, n // 2 + 1), range(n // 2, n)):
        try:
            halves.append(float(_scale_lsq(t, P, Rs, ti, gyr, acc, list(sub), g_fixed=g)[0]))
        except SystemExit:
            pass
    spread = 100 * (max(halves) - min(halves)) / s if len(halves) == 2 else float('nan')
    parts = [float(s)] + halves
    for a in range(3):
        try:
            parts.append(float(_scale_lsq(t, P, Rs, ti, gyr, acc, list(range(a * n // 3, min(n, (a + 1) * n // 3 + 1))),
                                          g_fixed=g)[0]))
        except SystemExit:
            pass
    s_all = float(s)
    s = float(np.median(parts))         # robust: the whole walk, its halves and thirds each give one
    unc = 50 * (max(parts) - min(parts)) / s                             # +- half the full range, in %
    up = -g / np.linalg.norm(g)
    R_align = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    res = {'scale': float(s), 'scale_whole_walk': s_all, 'g_norm': float(np.linalg.norm(g)), 'g_sfm': g.tolist(), 'acc_bias': b.tolist(),
           'acc_bias_norm': float(np.linalg.norm(b)),
           'free_gravity_fit': {'scale': float(s_free), 'g_norm': float(np.linalg.norm(g_free)),
                                'acc_bias': b_free.tolist()},
           'R_align': R_align.tolist(), 'intervals': nint, 'scale_halves': halves,
           'scale_halves_spread_pct': float(spread), 'scale_parts': parts, 'scale_uncertainty_pct': float(unc),
           'method': 'joint preintegration (VINS-style), gravity known, Huber-robust'}
    print(f'  IMU: scale {s:.4f}, accelerometer bias {np.round(b, 3)} m/s^2, {nint} intervals; halves of the '
          f'walk differ by {spread:.1f}%  (check, gravity free: scale {s_free:.4f}, |g| '
          f'{np.linalg.norm(g_free):.2f})')
    print(f'  scale from the whole walk / halves / thirds: ' + ' '.join(f'{x:.3f}' for x in parts)
          + f'  -> using the median {s:.4f}, uncertainty about +-{unc:.0f}%')
    if unc > 5:
        print('  !! the IMU scale is not tightly determined on this walk (slow, steady walking gives the '
              'accelerometer little to measure). Check one known distance in the map, or pass '
              '--camera-height <metres> to set the scale from the camera height above the floor.')
    if spread > 10:
        print('  !! the two halves of the walk disagree on the scale by > 10%: distances in this map may be off '
              'by several %. More starts/stops and turns while recording make the scale better determined.')
    return res


def _scale_curve_lsq(t, P, Rs, ti, gyr, acc, knot_s=20.0, smooth=1.0):
    """Like _scale_lsq, but the scale is a piecewise-linear function of time (knots every
    knot_s seconds) instead of one number, so SfM scale DRIFT along the walk is measured.
    Still linear: s(t) = sum_j B_j(t) s_j. A small second-difference penalty keeps it smooth."""
    n = len(t)
    knots = np.linspace(t[0], t[-1], max(2, int(np.ceil((t[-1] - t[0]) / knot_s)) + 1))
    K = len(knots)

    def basis(x):
        b = np.zeros(K)
        j = int(np.clip(np.searchsorted(knots, x) - 1, 0, K - 2))
        u = (x - knots[j]) / (knots[j + 1] - knots[j])
        b[j], b[j + 1] = 1 - u, u
        return b
    nx = K + 6 + 3 * n
    rows, rhs = [], []
    med = np.median(np.diff(t))
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        if dt > 1.6 * med + 0.05:
            continue
        al, be, A2, A1 = _preintegrate(Rs[k], ti, gyr, acc, t[k], t[k + 1])
        B = basis(0.5 * (t[k] + t[k + 1]))
        r = np.zeros((3, nx))
        r[:, :K] = np.outer(P[k + 1] - P[k], B)
        r[:, K:K + 3] = -0.5 * np.eye(3) * dt * dt
        r[:, K + 3:K + 6] = A2
        r[:, K + 6 + 3 * k:K + 9 + 3 * k] = -np.eye(3) * dt
        rows.append(r)
        rhs.append(al)
        r = np.zeros((3, nx))
        r[:, K:K + 3] = -np.eye(3) * dt
        r[:, K + 3:K + 6] = A1
        r[:, K + 6 + 3 * k:K + 9 + 3 * k] = -np.eye(3)
        r[:, K + 9 + 3 * k:K + 12 + 3 * k] = np.eye(3)
        rows.append(r)
        rhs.append(be)
    A, b = np.vstack(rows), np.hstack(rhs)
    s0 = np.linalg.lstsq(A, b, rcond=None)[0][:K].mean()
    reg = np.zeros((K - 2, nx))
    for j in range(K - 2):
        reg[j, j:j + 3] = np.array([1, -2, 1]) * smooth * abs(s0) * 10
    x = np.linalg.lstsq(np.vstack([A, reg]), np.concatenate([b, np.zeros(K - 2)]), rcond=None)[0]
    return knots, x[:K], x[K:K + 3]


def correct_drift(rec, cams, meta, work, p):
    """Remove SfM scale drift using the IMU: measure scale as a function of time, rescale every
    step of the trajectory (and each 3D point around the frames that see it) by its local scale,
    then let a global bundle adjustment make the model consistent again. Afterwards a single
    global scale fits the whole walk."""
    st = stamps(work)
    dt_ci = cams[p['cams'][0]].dt
    T_ref = sensor_T_view_imu(cams, meta, REF_SENSOR)
    fr_by_idx = {}
    for fr in rec.frames.values():
        if _posed(fr):
            fr_by_idx[parse_view_name(rec.images[next(iter(fr.image_ids)).id].name)[1]] = fr
    poses = frame_poses(rec, cams, meta)
    idxs = [i for i, _ in poses]
    t = np.array([st[i] + dt_ci for i in idxs])
    P = np.array([T[:3, 3] for _, T in poses])
    Rs = [T[:3, :3] for _, T in poses]
    imu = pd.read_csv(work / 'frames' / 'imu.csv').values
    knots, sk, g = _scale_curve_lsq(t, P, Rs, imu[:, 0], imu[:, 1:4], imu[:, 4:7])
    sf = np.interp(t, knots, sk)
    print(f'  scale along the walk (IMU): ' + ' '.join(f'{x:.3f}' for x in sk)
          + f'  (max/min {sk.max() / sk.min():.2f})')
    if sk.min() <= 0 or sk.max() / sk.min() > 3:
        print('  !! the scale curve is not well determined by the IMU on this walk -- NOT correcting '
              'drift; keeping the single global scale')
        return None
    rel = sf / np.median(sf)                          # keep the overall size, fix only the shape
    newP = np.zeros_like(P)
    for k in range(1, len(P)):
        newP[k] = newP[k - 1] + 0.5 * (rel[k] + rel[k - 1]) * (P[k] - P[k - 1])
    newP += P[0]
    pos_of = {i: k for k, i in enumerate(idxs)}
    for k, i in enumerate(idxs):
        T_wi = np.eye(4)
        T_wi[:3, :3] = Rs[k]
        T_wi[:3, 3] = newP[k]
        T_rw = T_ref @ np.linalg.inv(T_wi)
        fr_by_idx[i].rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(T_rw[:3, :3]), T_rw[:3, 3])
    img_frame = {}
    for i, fr in fr_by_idx.items():
        for d in fr.image_ids:
            img_frame[d.id] = pos_of[i]
    for pid, pt in rec.points3D.items():
        ks = [img_frame[el.image_id] for el in pt.track.elements if el.image_id in img_frame]
        if not ks:
            continue
        X = pt.xyz
        pt.xyz = np.mean([newP[k] + rel[k] * (X - P[k]) for k in ks], axis=0)
    # Bundle adjustment WITH position priors at the corrected positions: images alone barely
    # see slow scale drift, so a plain BA would pull the model back into its drifted shape.
    # The priors (soft, sigma = 2 % of the median frame spacing) hold the IMU-corrected
    # trajectory while reprojection makes everything locally consistent again.
    step = float(np.median(np.linalg.norm(np.diff(newP, axis=0), axis=1)))
    sigma = 0.02 * step
    priors = []
    for k, i in enumerate(idxs):
        fr = fr_by_idx[i]
        for d in fr.image_ids:
            im = rec.images[d.id]
            if im.name.startswith(REF_SENSOR + '/'):
                T_wi = np.eye(4)
                T_wi[:3, :3] = Rs[k]
                T_wi[:3, 3] = newP[k]
                c = (T_wi @ np.linalg.inv(T_ref))[:3, 3]
                priors.append(pycolmap.PosePrior(corr_data_id=im.data_id, position=c,
                                                 position_covariance=np.eye(3) * sigma ** 2,
                                                 coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN))
    o = pycolmap.BundleAdjustmentOptions()
    o.refine_focal_length = False
    o.refine_principal_point = False
    o.refine_extra_params = False
    o.refine_sensor_from_rig = False
    cfg = pycolmap.BundleAdjustmentConfig()
    for iid in rec.reg_image_ids():
        cfg.add_image(iid)
    po = pycolmap.PosePriorBundleAdjustmentOptions()
    ba = pycolmap.create_pose_prior_bundle_adjuster(o, po, cfg, priors, rec)
    summ = ba.solve()
    for pid in list(rec.points3D):                       # drop points the warp broke beyond repair
        if rec.points3D[pid].error > 4.0:
            rec.delete_point3D(pid)
    print(f'  drift corrected with {len(priors)} position priors; reprojection '
          f'{rec.compute_mean_reprojection_error():.2f} px, {rec.num_points3D()} points')
    return {'knots_s': (knots - t[0]).tolist(), 'scale_curve': sk.tolist(),
            'max_over_min': float(sk.max() / sk.min())}


def camera_height(rec, cams, meta):
    """Height of the camera above the floor, in model units: the floor is the densest
    horizontal layer of 3D points below the walked path (model must be gravity-aligned)."""
    poses = frame_poses(rec, cams, meta)
    zc = float(np.median([T[2, 3] for _, T in poses]))
    z = np.array([pt.xyz[2] for pt in rec.points3D.values()])
    z = z[z < zc]
    if len(z) < 1000:
        return None
    span = zc - np.percentile(z, 1)
    h, e = np.histogram(z, bins=np.linspace(zc - 1.5 * span, zc, 301))
    i = int(np.argmax(h))
    if h[i] < 0.01 * len(z):
        return None
    return zc - 0.5 * (e[i] + e[i + 1])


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
    ap.add_argument('--no-drift', action='store_true',
                    help='do not correct SfM scale drift even when the halves of the walk disagree')
    ap.add_argument('--camera-height', type=float, default=None,
                    help='set the metric scale from the camera height above the floor (metres) instead '
                         'of the IMU, e.g. when the IMU scale is reported as uncertain')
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
    if isinstance(state.get('scale2'), dict) and 'removed_frames' not in state['scale2']:
        state.pop('scale2', None)        # older run: redo the scale with the improved estimator
        state.pop('drift', None)
    if isinstance(state.get('scale1'), dict) and 'removed_frames' not in state['scale1'] and 'loops' not in state:
        state.pop('scale1', None)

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
        rec, bad = load_clean(S / 'sfm1' / 'model', cams, meta, work)
        al = imu_scale(rec, cams, meta, work, p)
        apply_metric(rec, al, cams, meta, S / 'metric1', work, p)
        done('scale1', **al, removed_frames=bad)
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
            rec, bad = load_clean(S / 'sfm2' / 'model', cams, meta, work)
            al = imu_scale(rec, cams, meta, work, p)
            apply_metric(rec, al, cams, meta, S / 'metric2', work, p)
            done('scale2', **al, removed_frames=bad)
        final_src, al = 'metric2', state['scale2']
    last = 'sfm2' if not args.no_loops else 'sfm1'
    if al.get('scale_halves_spread_pct', 0) > DRIFT_SPREAD_PCT and not args.no_drift:
        if 'drift' not in state:
            print(f'[drift]  (halves of the walk disagree by {al["scale_halves_spread_pct"]:.1f}%)')
            rec, bad = load_clean(S / last / 'model', cams, meta, work)
            info = correct_drift(rec, cams, meta, work, p)
            if info is None:
                done('drift', skipped=True)
            else:
                (S / 'drift' / 'model').mkdir(parents=True, exist_ok=True)
                rec.write(S / 'drift' / 'model')
                al2 = imu_scale(pycolmap.Reconstruction(S / 'drift' / 'model'), cams, meta, work, p)
                apply_metric(pycolmap.Reconstruction(S / 'drift' / 'model'), al2, cams, meta, S / 'metric_drift',
                             work, p)
                done('drift', **al2, drift=info, removed_frames=bad)
        if not state['drift'].get('skipped'):
            final_src, al = 'metric_drift', state['drift']

    # ---- gate + publish
    if 'acc_bias_norm' in al:          # gravity known: a sane fit needs a small accelerometer bias
        ok_g = al['acc_bias_norm'] <= MAX_ACC_BIAS
    else:
        ok_g = abs(al['g_norm'] - G) <= p['gravity_tol']
    final = S / 'final'
    if final.exists():
        shutil.rmtree(final)
    final.mkdir(parents=True)
    for f in (S / final_src).iterdir():         # contents only (no permission copy: some disks refuse chmod)
        shutil.copyfile(f, final / f.name)
    rec = pycolmap.Reconstruction(final)
    al = dict(al)
    h = camera_height(rec, cams, meta)
    f = 1.0
    if args.camera_height:
        if h is None:
            raise SystemExit('--camera-height: could not find the floor in the point cloud')
        f = args.camera_height / h
        print(f'  scale from the camera height: camera {h:.3f} m above the floor by the IMU scale -> '
              f'{args.camera_height:.3f} m given; rescaling by {f:.4f}')
    # (re)write final + the TUM trajectories so they always match this run's scale
    apply_metric(rec, {'scale': f, 'R_align': np.eye(3).tolist()}, cams, meta, final, work, p)
    rec = pycolmap.Reconstruction(final)
    if args.camera_height:
        al.update(scale=al['scale'] * f, scale_source='camera height', camera_height_m=args.camera_height)
        h = args.camera_height
    elif h is not None:
        al['camera_height_m'] = float(h)
        print(f'  camera {h:.2f} m above the floor (sanity check of the scale: handheld is usually 1.2-1.8 m)')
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
        msg = (f'IMU fit: accelerometer bias {al.get("acc_bias_norm", float("nan")):.2f} m/s^2 / |g| '
               f'{al["g_norm"]:.2f}: scale/gravity are not trustworthy (bad calibration, IMU-camera time '
               f'offset, or a broken SfM)')
        if not args.accept_gravity:
            raise SystemExit('!! ' + msg + ' -- rerun with --accept-gravity to continue anyway')
        print('  !! ' + msg)
    print(f'-> {final}\nnext: python pipeline/insta360/build_keyframes.py --map {m.id}')


if __name__ == '__main__':
    main()
