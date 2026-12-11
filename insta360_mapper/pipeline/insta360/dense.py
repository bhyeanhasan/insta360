#!/usr/bin/env python3
"""Insta360 step 4b (GPU) -- dense point cloud by multi-view stereo on the final SfM.

The sparse SfM cloud only has points where SuperPoint found a keypoint. This step
computes a depth map for every view (COLMAP PatchMatch stereo, NVIDIA GPU) from the
SAME camera poses, and uses them twice:

 1. Dense lift (what makes localization LiDAR-like): the LiDAR pipeline gives 3D to a
    keypoint by reading the LiDAR depth under it (~90% of keypoints); the SfM alone
    only triangulates ~40%. Here every keypoint without an SfM point reads its depth
    from the view's depth map, so most keypoints get 3D. Same lifted-points.h5 schema
    (kp_idx, xyz, depth, px_offset, reproj_err); SfM points are kept where they exist.
    Checked first: on keypoints that have both, depth map vs SfM must agree.
 2. Dense cloud: the depth maps are fused into one coloured cloud and cleaned.

  output/work/<id>/dense/            COLMAP dense workspace (images, depth maps, fused.ply)
  output/maps/<id>/keyframes/lifted-points.h5  SfM + depth-map 3D per keypoint (same schema)
  output/maps/<id>/cloud/dense_points.pcd     the cleaned dense cloud
  output/maps/<id>/cloud/all_raw_points.pcd   replaced by the dense cloud (the sparse one
                                              stays in cloud/sparse_points.pcd), so the
                                              next steps (downsampling, top-down image,
                                              export) use it. --keep-sparse-cloud: don't.

Cleaning:
  - fusion only inside the walked area (bounding box of the path + --max-range)
  - people, the lens edges and the static mask are excluded from fusion (same masks
    as the SfM features)
  - points farther than --max-range metres from every camera position are dropped
    (glass / windows / far outliers)
  - voxel grid of --voxel metres, then statistical outlier removal

Needs CUDA, one of:
  pycolmap built with CUDA   pip uninstall -y pycolmap && pip install pycolmap-cuda12
  COLMAP binary with CUDA    --colmap /path/to/colmap   (or a docker wrapper, see README)

The depth maps are kept: a re-run with the same SfM only redoes lift, fusion and cleaning
(--redo-mvs recomputes them; a changed SfM, e.g. --camera-height, does so automatically).

    python pipeline/insta360/dense.py --map <id>
"""
import os, sys
if sys.platform == 'darwin':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

from insta360.insta_common import kf_name, load_map, params, parse_view_name, work_dir
from insta360.build_keyframes import write_pcd


# ----------------------------------------------------------------------------- backend
def cli_has_cuda(colmap):
    try:
        out = subprocess.run(shlex.split(colmap) + ['-h'], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    txt = out.stdout + out.stderr
    return 'with CUDA' in txt and 'without CUDA' not in txt


def pick_backend(colmap):
    if colmap:
        if not cli_has_cuda(colmap):
            raise SystemExit(f'{colmap!r} is not a COLMAP built with CUDA ("colmap -h" must say "with CUDA")')
        return 'cli'
    if getattr(pycolmap, 'has_cuda', False):
        return 'pycolmap'
    if shutil.which('colmap') and cli_has_cuda('colmap'):
        return 'cli'
    raise SystemExit('dense stereo needs an NVIDIA GPU with CUDA and either\n'
                     '  pycolmap with CUDA:  pip uninstall -y pycolmap && pip install pycolmap-cuda12\n'
                     '  or a COLMAP binary with CUDA, passed as --colmap <path or docker command>\n'
                     f'(installed pycolmap {pycolmap.__version__} has_cuda={getattr(pycolmap, "has_cuda", False)})')


def run_cli(colmap, *args):
    cmd = shlex.split(colmap) + [str(a) for a in args]
    print('  $ ' + ' '.join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        raise SystemExit(f'COLMAP failed (exit {r.returncode}): {args[0]}')


# ----------------------------------------------------------------------------- inputs
def camera_centers(rec):
    C = []
    for im in rec.images.values():
        if im.has_pose:
            T = np.eye(4)
            T[:3] = im.cam_from_world().matrix()
            C.append(-T[:3, :3].T @ T[:3, 3])
    return np.array(C)


def fusion_masks(views, names, out_dir, p):
    """COLMAP fusion masks (<image name>.png, 0 = ignore): the same pixels the SfM ignores --
    the view's static mask, outside the lens circle, people, and --mask-hsv colours."""
    statics = {}
    n_people = 0
    for n in names:
        s, _ = parse_view_name(n)
        if s not in statics:
            statics[s] = cv2.imread(str(views / 'masks' / f'{s}.png'), 0) > 0
        img = cv2.imread(str(views / n))
        bad = statics[s] | (cv2.dilate((img.max(-1) < 3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        pm = views / 'people' / n.replace('.jpg', '.png')
        if pm.exists():
            pmask = cv2.imread(str(pm), 0) > 0
            n_people += int(pmask.any())
            bad |= pmask
        if p.get('mask_hsv'):
            *hr, smin, vmin = p['mask_hsv']
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hit = np.zeros(hsv.shape[:2], bool)
            for h0, h1 in hr:
                hit |= (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1)
            hit &= (hsv[..., 1] > smin) & (hsv[..., 2] > vmin)
            bad |= cv2.dilate(hit.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        f = out_dir / f'{n}.png'
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), np.where(bad, 0, 255).astype(np.uint8))
    print(f'  fusion masks: {len(names)} views ({n_people} with people)')


def write_stereo_configs(dsp, D, n_src, min_points, max_range):
    """patch-match.cfg / fusion.cfg with explicit lists. COLMAP takes each view's depth search
    range from the sparse points that view sees, and aborts the whole run on a view that sees
    none (plain wall, floor, everything masked). Such views are left out (no depth map), and
    every view's sources are chosen among the kept views only -- the geometric pass needs the
    sources' depth maps. Sources: most shared sparse points, other capture instants only (the 6
    views of one instant share the camera centre: no baseline)."""
    ims = {i: im for i, im in dsp.images.items() if im.has_pose}
    npts, centre, inst = {}, {}, {}
    depths = []
    for i, im in ims.items():
        T = np.eye(4)
        T[:3] = im.cam_from_world().matrix()
        ok = 0
        for p2 in im.points2D:
            if p2.has_point3D():
                X = dsp.points3D[p2.point3D_id].xyz
                z = (T[:3, :3] @ X + T[:3, 3])[2]
                if z > 0:
                    ok += 1
                    depths.append(z)
        npts[i] = ok
        centre[i] = -T[:3, :3].T @ T[:3, 3]
        inst[i] = parse_view_name(im.name)[1]
    keep = sorted((i for i in ims if npts[i] >= min_points), key=lambda i: ims[i].name)
    kset = set(keep)
    pa, pb = [], []
    for pt in dsp.points3D.values():
        ids = sorted({e.image_id for e in pt.track.elements} & kset)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pa.append(ids[a])
                pb.append(ids[b])
    pairs, cnt = np.unique(np.stack([pa, pb], 1), axis=0, return_counts=True) if pa else (np.zeros((0, 2), int), [])
    nb = {i: [] for i in keep}
    for (a, b), c in zip(pairs, cnt):
        if inst[a] == inst[b] or np.linalg.norm(centre[a] - centre[b]) < 0.05:
            continue
        nb[a].append((c, b))
        nb[b].append((c, a))
    refs = []
    with open(D / 'stereo' / 'patch-match.cfg', 'w') as f:
        for i in keep:
            src = [ims[j].name for c, j in sorted(nb[i], reverse=True)[:n_src]]
            if src:
                refs.append(ims[i].name)
                f.write(ims[i].name + '\n' + ', '.join(src) + '\n')
    (D / 'stereo' / 'fusion.cfg').write_text(''.join(n + '\n' for n in refs))
    # one depth search range for all views. COLMAP otherwise takes it per view from that view's
    # sparse points and aborts the whole run on a view where that comes out empty.
    d = np.asarray(depths)
    dmin = float(max(0.05, 0.75 * np.percentile(d, 1)))
    dmax = float(min(1.25 * np.percentile(d, 98), 2 * max_range))   # far points (windows) are cut later anyway
    print(f'  depth maps for {len(refs)}/{len(ims)} views; {len(ims) - len(refs)} left out (fewer than '
          f'{min_points} sparse points or no source view); depth range {dmin:.2f}-{dmax:.1f} m')
    return refs, dmin, dmax


def read_ply(path):
    """Binary little-endian PLY vertices (as COLMAP writes them) -> xyz float64, rgb uint8."""
    types = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'uchar': 'u1', 'uint8': 'u1',
             'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'short': 'i2', 'ushort': 'u2', 'char': 'i1'}
    with open(path, 'rb') as f:
        props, n, fmt = [], 0, None
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            if line.startswith('format'):
                fmt = line.split()[1]
            elif line.startswith('element vertex'):
                n = int(line.split()[2])
            elif line.startswith('property') and n and 'list' not in line:
                _, t, name = line.split()
                props.append((name, '<' + types[t]))
            elif line == 'end_header':
                break
        if n == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        if fmt != 'binary_little_endian':
            raise SystemExit(f'{path}: expected a binary little-endian PLY, got {fmt}')
        v = np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=props, count=n)
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    rgb = np.stack([v['red'], v['green'], v['blue']], 1).astype(np.uint8) if 'red' in v.dtype.names \
        else np.full((n, 3), 200, np.uint8)
    return xyz, rgb


def read_colmap_array(path):
    """COLMAP depth/normal map (.bin): 'w&h&c&' then float32, column-major -> (h, w[, c])."""
    with open(path, 'rb') as f:
        head = b''
        while head.count(b'&') < 3:
            head += f.read(1)
        w, h, c = (int(x) for x in head.split(b'&')[:3])
        a = np.fromfile(f, np.float32)
    return a.reshape((w, h, c), order='F').transpose(1, 0, 2).squeeze()


def fingerprint(model_dir, intrinsics=True):
    """What the depth maps depend on: every posed view's name, pose and intrinsics, rounded
    (0.1 mm, 1e-6 rad) so that re-writing the same SfM (reconstruct.py does on every run)
    does not count as a change, while a re-scale (--camera-height) or a new SfM does."""
    rec = pycolmap.Reconstruction(model_dir)
    h = hashlib.md5()
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        M = im.cam_from_world().matrix()
        cam = rec.cameras[im.camera_id]
        h.update(im.name.encode())
        h.update((np.round(M[:, :3], 6) + 0.0).tobytes() + (np.round(M[:, 3], 4) + 0.0).tobytes())
        if intrinsics:
            h.update((np.round(np.asarray(cam.params, float), 3) + 0.0).tobytes() + f'{cam.width}x{cam.height}'.encode())
    return h.hexdigest()


def sample_depth(dm, u, v, rel_tol):
    """Depth at keypoints (u, v in depth-map pixels): the centre pixel, accepted only when it
    is valid and at least 6 of its 3x3 neighbours agree within rel_tol (rejects keypoints on
    a depth edge, where foreground/background are ambiguous). 0 = no depth."""
    H, W = dm.shape
    ui = np.clip(np.round(u).astype(int), 1, W - 2)
    vi = np.clip(np.round(v).astype(int), 1, H - 2)
    d = dm[vi, ui]
    agree = np.zeros(len(d), int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            n = dm[vi + dy, ui + dx]
            agree += (n > 0) & (np.abs(n - d) <= rel_tol * d)
    ok = (d > 0) & (agree >= 6) & (u >= 0) & (v >= 0) & (u <= W - 1) & (v <= H - 1)
    return np.where(ok, d, 0.0)


def dense_lift(m, rec, dsp, D, base, max_range, rel_tol, check_tol, force):
    """Give 3D to keypoints without an SfM point from the views' geometric depth maps.
    Writes m.lifted (same schema). Returns a stats dict, or None if the check failed."""
    feats = h5py.File(m.feats, 'r')
    src = h5py.File(base, 'r')
    cams_d = {im.name: dsp.cameras[im.camera_id] for im in dsp.images.values()}
    rows, check = {}, []
    n_kp = n_sfm = n_dense = n_nodm = 0
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        s, idx = parse_view_name(im.name)
        fn = kf_name(s, idx)
        if fn not in feats or fn not in src:
            continue
        kp = feats[fn]['keypoints'][:]
        b = {k: src[fn][k][:] for k in src[fn].keys()}
        n_kp += len(kp)
        n_sfm += len(b['kp_idx'])
        dmf = D / 'stereo' / 'depth_maps' / f'{im.name}.geometric.bin'
        cam = cams_d.get(im.name)
        if not dmf.exists() or cam is None:
            rows[fn] = b
            n_nodm += 1
            continue
        dm = read_colmap_array(dmf)
        H, W = dm.shape
        c0 = rec.cameras[im.camera_id]
        sx, sy = W / c0.width, H / c0.height                     # view px -> depth-map px
        u, v = (kp[:, 0] + 0.5) * sx - 0.5, (kp[:, 1] + 0.5) * sy - 0.5
        d = sample_depth(dm, u, v, rel_tol)
        if len(b['kp_idx']):                                      # check against the SfM
            ds = d[b['kp_idx']]
            k = ds > 0
            check.append(np.abs(ds[k] - b['depth'][k]) / b['depth'][k])
        fx, fy, cx, cy = cam.focal_length_x, cam.focal_length_y, cam.principal_point_x, cam.principal_point_y
        new = np.ones(len(kp), bool)
        new[b['kp_idx']] = False
        new &= (d > 0) & (d <= max_range)
        j = np.where(new)[0]
        pc = np.stack([(u[j] - cx) / fx * d[j], (v[j] - cy) / fy * d[j], d[j]], 1)
        T = im.cam_from_world().matrix()
        xyz = (pc - T[:3, 3]) @ T[:3, :3]                       # R^T (p - t)
        ids = np.concatenate([b['kp_idx'], j.astype(b['kp_idx'].dtype)])
        o = np.argsort(ids, kind='stable')
        rows[fn] = {'kp_idx': ids[o],
                    'xyz': np.concatenate([b['xyz'], xyz.astype(np.float32)])[o],
                    'depth': np.concatenate([b['depth'], d[j].astype(np.float32)])[o],
                    'px_offset': np.concatenate([b['px_offset'], np.zeros(len(j), np.float32)])[o],
                    'reproj_err': np.concatenate([b['reproj_err'], np.zeros(len(j), np.float32)])[o]}
        n_dense += len(j)
    feats.close()
    src.close()
    chk = np.concatenate(check) if check else np.zeros(0)
    med = float(np.median(chk)) if len(chk) else float('nan')
    within = float((chk <= 0.02).mean()) if len(chk) else 0.0
    st = {'keypoints': n_kp, 'sfm_lifted': n_sfm, 'dense_lifted': n_dense, 'views_without_depth_map': n_nodm,
          'check_pairs': int(len(chk)), 'check_median_rel_err': med, 'check_within_2pct': within}
    print(f'  check on {len(chk):,} keypoints with both SfM and depth-map 3D: median depth difference '
          f'{100 * med:.2f}%, {100 * within:.0f}% within 2%')
    if not len(chk) or not med <= check_tol:
        msg = (f'  !! depth maps disagree with the SfM (median {100 * med:.2f}% > {100 * check_tol:g}%) -- '
               'NOT using them for 3D; lifted-points.h5 stays SfM-only')
        if not force:
            print(msg)
            return None
        print(msg.replace('NOT using them', 'using them anyway (--force-lift)'))
    tmp = m.lifted.with_suffix('.tmp.h5')
    with h5py.File(tmp, 'w') as dst:
        for fn, r in rows.items():
            g = dst.create_group(fn)
            g.create_dataset('kp_idx', data=r['kp_idx'].astype(np.int32))
            for k in ('xyz', 'depth', 'px_offset', 'reproj_err'):
                g.create_dataset(k, data=r[k].astype(np.float32))
    os.replace(tmp, m.lifted)
    tot = n_sfm + n_dense
    print(f'  lifted {tot:,}/{n_kp:,} keypoints ({100 * tot / max(n_kp, 1):.1f}%): {n_sfm:,} SfM + '
          f'{n_dense:,} from depth maps (was {100 * n_sfm / max(n_kp, 1):.1f}%)  -> {m.lifted}')
    if n_nodm:
        print(f'  ({n_nodm} views had no depth map: kept their SfM 3D only)')
    return st


# ----------------------------------------------------------------------------- cleaning
def voxel_down(xyz, rgb, size):
    if size <= 0:
        return xyz, rgb
    key = np.floor(xyz / size).astype(np.int64)
    key -= key.min(0)
    k = (key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]) * (key[:, 2].max() + 1) + key[:, 2]
    _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, xyz)
    col = np.zeros((len(cnt), 3))
    np.add.at(col, inv, rgb.astype(np.float64))
    return out / cnt[:, None], (col / cnt[:, None]).round().astype(np.uint8)


def outlier_filter(xyz, k=16, n_std=2.5):
    """Statistical outlier removal (as Open3D/PCL): mean distance to the k nearest
    neighbours must be within mean + n_std * std over the cloud."""
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    md = d[:, 1:].mean(1)
    return md <= md.mean() + n_std * md.std()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', required=True)
    ap.add_argument('--colmap', default=None,
                    help='COLMAP binary with CUDA, or a command such as "docker run --gpus all -v $PWD:$PWD '
                         '-w $PWD colmap/colmap colmap" (default: pycolmap with CUDA, else "colmap" on PATH)')
    ap.add_argument('--max-image-size', type=int, default=1280, help='views are 1280x1024; smaller = faster, sparser')
    ap.add_argument('--src-images', type=int, default=20, help='source views per depth map')
    ap.add_argument('--min-sparse', type=int, default=20,
                    help='views seeing fewer sparse SfM points get no depth map (COLMAP needs them for '
                         'the depth range)')
    ap.add_argument('--gpu', default='-1', help='GPU index(es), e.g. 0 or 0,1 (-1 = all)')
    ap.add_argument('--cache-gb', type=float, default=16, help='RAM for depth maps during fusion')
    ap.add_argument('--min-views', type=int, default=3, help='a fused point must be seen in this many views')
    ap.add_argument('--max-range', type=float, default=15.0,
                    help='drop points farther than this (m) from every camera position')
    ap.add_argument('--voxel', type=float, default=0.01, help='voxel grid of the final cloud (m); 0 = keep all')
    ap.add_argument('--keep-sparse-cloud', action='store_true',
                    help='write cloud/dense_points.pcd only; leave the map cloud (all_raw_points.pcd) sparse')
    ap.add_argument('--redo-mvs', action='store_true', help='recompute the depth maps')
    ap.add_argument('--no-lift', action='store_true',
                    help='do not add depth-map 3D to keypoints (lifted-points.h5 stays SfM-only)')
    ap.add_argument('--lift-edge-tol', type=float, default=0.015,
                    help='a keypoint\'s 3x3 depth neighbourhood must agree within this fraction')
    ap.add_argument('--lift-check-tol', type=float, default=0.03,
                    help='max median depth-map vs SfM difference to accept the depth maps for lifting')
    ap.add_argument('--force-lift', action='store_true', help='lift even if the check fails')
    args = ap.parse_args()

    m = load_map(args.map)
    p = params(m, {})
    work = work_dir(m)
    final = work / 'sfm' / 'final'
    views = work / 'views'
    if not final.exists():
        raise SystemExit(f'no {final} -- run reconstruct.py first')
    D = work / 'dense'
    fused = D / 'fused.ply'
    t0 = time.time()
    rec = pycolmap.Reconstruction(final)
    C = camera_centers(rec)
    names = sorted(im.name for im in rec.images.values() if im.has_pose)
    lo, hi = C.min(0) - args.max_range, C.max(0) + args.max_range

    fp, done_mvs = fingerprint(final), D / 'depth_maps.done'
    # the workspace matches this SfM if its (undistorted) model has the same views and poses
    same = (D / 'sparse' / 'images.bin').exists() and \
        fingerprint(D / 'sparse', intrinsics=False) == fingerprint(final, intrinsics=False)
    if args.redo_mvs or not (same and done_mvs.exists()):
        backend = pick_backend(args.colmap)
        if same and not args.redo_mvs:
            print(f'[stereo] resuming in {D}: views that already have depth maps are skipped')
        else:
            if D.exists():
                print('  the SfM changed since the depth maps were made (or --redo-mvs): recomputing')
                shutil.rmtree(D)
            print(f'[undistort] {len(names)} views -> {D}  (backend: {backend})')
            D.mkdir(parents=True)
            # pycolmap reads the rig model the SfM wrote; the views are already pinhole, so this
            # only lays out the COLMAP dense workspace (images/, sparse/, stereo/)
            uopt = pycolmap.UndistortCameraOptions()
            uopt.max_image_size = args.max_image_size
            pycolmap.undistort_images(D, final, views, output_type='COLMAP',
                                      num_patch_match_src_images=args.src_images, undistort_options=uopt)
        if not (D / 'masks').exists() or sum(1 for _ in (D / 'masks').rglob('*.png')) < len(names):
            fusion_masks(views, names, D / 'masks', p)
        refs, dmin, dmax = write_stereo_configs(pycolmap.Reconstruction(D / 'sparse'), D, args.src_images,
                                                args.min_sparse, args.max_range)
        if not refs:
            raise SystemExit('no view has enough sparse points for a depth map')

        print(f'[stereo] PatchMatch depth maps, photometric + geometric (the long part)', flush=True)
        ts = time.time()
        if backend == 'pycolmap':
            o = pycolmap.PatchMatchOptions()
            o.max_image_size = args.max_image_size
            o.gpu_index = args.gpu
            o.geom_consistency = True
            o.filter = True
            o.depth_min, o.depth_max = dmin, dmax
            pycolmap.patch_match_stereo(D, workspace_format='COLMAP', options=o)
        else:
            run_cli(args.colmap or 'colmap', 'patch_match_stereo', '--workspace_path', D,
                    '--workspace_format', 'COLMAP', '--PatchMatchStereo.max_image_size', args.max_image_size,
                    '--PatchMatchStereo.gpu_index', args.gpu, '--PatchMatchStereo.geom_consistency', 'true',
                    '--PatchMatchStereo.filter', 'true', '--PatchMatchStereo.depth_min', f'{dmin:.4f}',
                    '--PatchMatchStereo.depth_max', f'{dmax:.4f}')
        n_dm = sum((D / 'stereo' / 'depth_maps' / f'{r}.geometric.bin').exists() for r in refs)
        if n_dm == 0:
            raise SystemExit('PatchMatch produced no geometric depth maps -- see the log above')
        print(f'  {n_dm}/{len(refs)} depth maps in {(time.time() - ts) / 60:.1f} min')
        done_mvs.touch()
        if fused.exists():
            fused.unlink()
    else:
        print(f'[stereo] depth maps already done for this SfM ({D}); --redo-mvs to recompute')

    if not fused.exists():
        backend = pick_backend(args.colmap)
        print('[fusion]', flush=True)
        ts = time.time()
        if backend == 'pycolmap':
            fo = pycolmap.StereoFusionOptions()
            fo.mask_path = str(D / 'masks')
            fo.max_image_size = args.max_image_size
            fo.min_num_pixels = args.min_views
            fo.use_cache = True
            fo.cache_size = args.cache_gb
            fo.bounding_box = (lo.astype(np.float32), hi.astype(np.float32))
            (D / 'fused_model').mkdir(exist_ok=True)
            dense = pycolmap.stereo_fusion(D / 'fused_model', D, workspace_format='COLMAP',
                                           input_type='geometric', options=fo)
            dense.export_PLY(str(fused))
        else:
            box = ','.join(f'{v:.3f}' for v in [*lo, *hi])
            run_cli(args.colmap or 'colmap', 'stereo_fusion', '--workspace_path', D, '--workspace_format', 'COLMAP',
                    '--input_type', 'geometric', '--output_path', fused,
                    '--StereoFusion.mask_path', D / 'masks', '--StereoFusion.max_image_size', args.max_image_size,
                    '--StereoFusion.min_num_pixels', args.min_views, '--StereoFusion.use_cache', 'true',
                    '--StereoFusion.cache_size', args.cache_gb, '--StereoFusion.bounding_box', box)
        print(f'  fused in {(time.time() - ts) / 60:.1f} min')
    else:
        print(f'[fusion] already done ({fused})')

    # ---- dense lift (3D for keypoints the SfM did not triangulate)
    lift = None
    base = work / 'sfm' / 'lifted-sfm.h5'           # build_keyframes' SfM-only lift
    if not base.exists() and m.lifted.exists():
        shutil.copyfile(m.lifted, base)                 # keyframes from before this branch
    if args.no_lift:
        if base.exists():
            shutil.copyfile(base, m.lifted)
        print('[lift] skipped (--no-lift): lifted-points.h5 is SfM-only')
    elif not base.exists() or not m.feats.exists():
        print('[lift] skipped: run build_keyframes.py first')
    else:
        print('[lift] 3D for keypoints from the depth maps', flush=True)
        lift = dense_lift(m, rec, pycolmap.Reconstruction(D / 'sparse'), D, base, args.max_range,
                          args.lift_edge_tol, args.lift_check_tol, args.force_lift)
        if lift is None:
            shutil.copyfile(base, m.lifted)

    # ---- clean
    xyz, rgb = read_ply(fused)
    n0 = len(xyz)
    if n0 == 0:
        fused.unlink()
        raise SystemExit('stereo fusion produced no points -- see the [fusion] log above (missing depth or '
                         'normal maps?); fix and re-run, or --no-dense')
    print(f'[clean] fused cloud: {n0:,} points')
    near = cKDTree(C).query(xyz, k=1, workers=-1)[0] <= args.max_range
    xyz, rgb = xyz[near], rgb[near]
    print(f'  within {args.max_range:g} m of the walked path: {len(xyz):,}')
    xyz, rgb = voxel_down(xyz, rgb, args.voxel)
    print(f'  voxel grid {args.voxel * 100:g} cm: {len(xyz):,}')
    ok = outlier_filter(xyz)
    xyz, rgb = xyz[ok], rgb[ok]
    print(f'  outlier removal: {len(xyz):,} points kept')

    cloud = m.cloud_raw.parent
    cloud.mkdir(parents=True, exist_ok=True)
    out = cloud / 'dense_points.pcd'
    write_pcd(out, xyz.astype(np.float32), rgb)
    print(f'-> {out}  ({out.stat().st_size / 1e6:.0f} MB)')
    if not args.keep_sparse_cloud:
        sparse = cloud / 'sparse_points.pcd'
        if not sparse.exists() and m.cloud_raw.exists():   # older build_keyframes: all_raw is still sparse
            shutil.copyfile(m.cloud_raw, sparse)
        shutil.copyfile(out, m.cloud_raw)
        print(f'-> {m.cloud_raw} is now the dense cloud (sparse kept in {sparse.name})')
    info = {'lift': lift, 'fused_points': int(n0), 'points': int(len(xyz)), 'max_range_m': args.max_range,
            'voxel_m': args.voxel, 'min_views': args.min_views, 'map_cloud': not args.keep_sparse_cloud}
    (work / 'dense_report.json').write_text(json.dumps(info, indent=1))
    print(f'dense cloud done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
