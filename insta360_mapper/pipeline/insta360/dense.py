#!/usr/bin/env python3
"""Insta360 step 4b (GPU) -- dense point cloud by multi-view stereo on the final SfM.

The sparse SfM cloud only has points where SuperPoint found a keypoint. This step
computes a depth map for every view (COLMAP PatchMatch stereo, NVIDIA GPU) from the
SAME camera poses, fuses them into one dense coloured cloud, and cleans it. The
localization data (keyframes, features, lifted-points.h5) is not touched: only the
map's point cloud gets denser.

  output/work/<id>/dense/            COLMAP dense workspace (images, depth maps, fused.ply)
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

The depth maps are kept: a re-run only redoes fusion + cleaning (--redo-mvs to recompute).

    python pipeline/insta360/dense.py --map <id>
"""
import os, sys
if sys.platform == 'darwin':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

from insta360.insta_common import load_map, params, parse_view_name, work_dir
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
        if fmt != 'binary_little_endian':
            raise SystemExit(f'{path}: expected a binary little-endian PLY, got {fmt}')
        v = np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=props, count=n)
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    rgb = np.stack([v['red'], v['green'], v['blue']], 1).astype(np.uint8) if 'red' in v.dtype.names \
        else np.full((n, 3), 200, np.uint8)
    return xyz, rgb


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
    ap.add_argument('--gpu', default='-1', help='GPU index(es), e.g. 0 or 0,1 (-1 = all)')
    ap.add_argument('--cache-gb', type=float, default=16, help='RAM for depth maps during fusion')
    ap.add_argument('--min-views', type=int, default=3, help='a fused point must be seen in this many views')
    ap.add_argument('--max-range', type=float, default=15.0,
                    help='drop points farther than this (m) from every camera position')
    ap.add_argument('--voxel', type=float, default=0.01, help='voxel grid of the final cloud (m); 0 = keep all')
    ap.add_argument('--keep-sparse-cloud', action='store_true',
                    help='write cloud/dense_points.pcd only; leave the map cloud (all_raw_points.pcd) sparse')
    ap.add_argument('--redo-mvs', action='store_true', help='recompute the depth maps')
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

    stale = not fused.exists() or fused.stat().st_mtime < (final / 'images.bin').stat().st_mtime
    if args.redo_mvs or stale:
        backend = pick_backend(args.colmap)
        print(f'[undistort] {len(names)} views -> {D}  (backend: {backend})')
        if D.exists():
            shutil.rmtree(D)
        D.mkdir(parents=True)
        # pycolmap reads the rig model the SfM wrote; the views are already pinhole, so this
        # only lays out the COLMAP dense workspace (images/, sparse/, stereo/ + patch-match.cfg)
        uopt = pycolmap.UndistortCameraOptions()
        uopt.max_image_size = args.max_image_size
        pycolmap.undistort_images(D, final, views, output_type='COLMAP',
                                  num_patch_match_src_images=args.src_images, undistort_options=uopt)
        fusion_masks(views, names, D / 'masks', p)

        print(f'[stereo] PatchMatch depth maps, photometric + geometric (the long part)', flush=True)
        ts = time.time()
        if backend == 'pycolmap':
            o = pycolmap.PatchMatchOptions()
            o.max_image_size = args.max_image_size
            o.gpu_index = args.gpu
            o.geom_consistency = True
            o.filter = True
            pycolmap.patch_match_stereo(D, workspace_format='COLMAP', options=o)
        else:
            run_cli(args.colmap or 'colmap', 'patch_match_stereo', '--workspace_path', D,
                    '--workspace_format', 'COLMAP', '--PatchMatchStereo.max_image_size', args.max_image_size,
                    '--PatchMatchStereo.gpu_index', args.gpu, '--PatchMatchStereo.geom_consistency', 'true',
                    '--PatchMatchStereo.filter', 'true')
        print(f'  depth maps done in {(time.time() - ts) / 60:.1f} min')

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
        print(f'[stereo] depth maps + fusion already done ({fused}); --redo-mvs to recompute')

    # ---- clean
    xyz, rgb = read_ply(fused)
    n0 = len(xyz)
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
            shutil.copy2(m.cloud_raw, sparse)
        shutil.copy2(out, m.cloud_raw)
        print(f'-> {m.cloud_raw} is now the dense cloud (sparse kept in {sparse.name})')
    info = {'fused_points': int(n0), 'points': int(len(xyz)), 'max_range_m': args.max_range,
            'voxel_m': args.voxel, 'min_views': args.min_views, 'map_cloud': not args.keep_sparse_cloud}
    (work / 'dense_report.json').write_text(json.dumps(info, indent=1))
    print(f'dense cloud done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
