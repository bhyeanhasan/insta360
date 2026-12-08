#!/usr/bin/env python3
"""Insta360 recording -> VPS map, one command, no LiDAR.

    input/<id>/                     YOU PUT: one recording (+ its calibration)
        *.insv                      a raw Insta360 recording (straight off the camera's card)
          or rosbag/ (metadata.yaml + .db3/.mcap)  or  *.bag
        *.yaml                      Kalibr camchain-imucam (cam0, cam1, T_cam_imu):
                                    REQUIRED for a bag, OPTIONAL for .insv (automatic otherwise)
        *.tum  (optional)           reference trajectory -> the map is scored against it

    python build_map.py --id <id>

    output/maps/<id>/               YOU GET: the map (same format as LiDAR-HLoc maps;
                                    copy this folder into LiDAR-HLoc-main/maps/)
    output/work/<id>/               intermediate files, logs/, eval/  (deletable)

Re-running the same command resumes: finished steps are skipped. --redo <step>
forces a step and everything after it; --until <step> stops after one.
"""
import argparse
import json
import shlex
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT, MAPS, WORK = ROOT / 'input', ROOT / 'output' / 'maps', ROOT / 'output' / 'work'
PY = sys.executable
ENV = dict(os.environ, PYTHONUNBUFFERED='1')     # show each step's output live
if sys.platform == 'darwin':   # macOS: torch + pycolmap both bundle libomp (OMP Error #15)
    ENV.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
STEPS = ['create', 'extract', 'views', 'reconstruct', 'keyframes', 'dense', 'cloud', 'coverage', 'package', 'export', 'eval']


def is_kalibr(p):
    try:
        t = p.read_text(errors='ignore')
    except OSError:
        return False
    return 'cam0' in t and 'cam1' in t and 'T_cam_imu' in t


def scan_input(d):
    """-> (bag, calibration, ground truth or None) from one input folder."""
    if not d.is_dir():
        raise SystemExit(f'no input folder {d} -- create it and put the recording + calibration in it')
    insv = [p for p in d.rglob('*') if p.suffix.lower() == '.insv']
    bags = [p.parent for p in d.rglob('metadata.yaml')] + list(d.rglob('*.bag')) + insv
    if len(bags) != 1:
        hint = (' -- this looks like a dual-file .insv recording (one file per lens), which is not '
                'supported yet' if len(insv) == 2 else '')
        raise SystemExit(f'{d}: expected exactly one recording (a .insv file, a ROS2 bag folder with '
                         f'metadata.yaml, or a .bag), found {len(bags)}: {[str(b.relative_to(ROOT)) for b in bags]}{hint}')
    cal = [p for p in d.rglob('*.yaml') if p.name != 'metadata.yaml' and is_kalibr(p)]
    if len(cal) > 1 or (len(cal) == 0 and not insv):
        raise SystemExit(f'{d}: expected exactly one Kalibr calibration yaml (cam0 + cam1 with T_cam_imu)'
                         f'{"" if not insv else " or none"}, found {len(cal)}: {[str(c.relative_to(ROOT)) for c in cal]}')
    gt = list(d.rglob('*.tum'))
    if len(gt) > 1:
        raise SystemExit(f'{d}: more than one *.tum reference trajectory: {gt}')
    return bags[0], (cal[0] if cal else None), (gt[0] if gt else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--id', required=True, help='name: reads input/<id>/, writes output/maps/<id>/')
    ap.add_argument('--label', default=None, help='human-readable map name (default: the id)')
    ap.add_argument('--cam-topics', nargs='+', default=None, help='default /cam0/image_raw/compressed /cam1/...')
    ap.add_argument('--imu-topic', default=None, help='default /imu/data_raw')
    ap.add_argument('--t-start', type=float, default=None, help='use only part of the recording (s)')
    ap.add_argument('--t-end', type=float, default=None)
    ap.add_argument('--sfm-step', type=int, default=None, help='keyframe every Nth camera frame (default 20)')
    ap.add_argument('--mask-hsv', default=None, help='colour to ignore, e.g. \'[[0,8],[170,180],110,50]\' = red')
    ap.add_argument('--local-conf', default=None, help='hloc features (default superpoint_max)')
    ap.add_argument('--camera-height', type=float, default=None,
                    help='metres: set the map scale from the camera height above the floor instead of the IMU')
    ap.add_argument('--no-loops', action='store_true')
    ap.add_argument('--no-dense', action='store_true',
                    help='skip the dense cloud (multi-view stereo, needs an NVIDIA GPU); keep the sparse SfM cloud')
    ap.add_argument('--colmap', default=None,
                    help='dense: COLMAP binary with CUDA or a docker command (default: pycolmap-cuda12)')
    ap.add_argument('--dense-args', default='',
                    help='extra options for pipeline/insta360/dense.py, e.g. "--max-range 20 --voxel 0.02"')
    ap.add_argument('--gt-frame', default='cam0', choices=['cam0', 'imu'],
                    help='what the optional *.tum reference describes (Hilti: cam0)')
    ap.add_argument('--redo', choices=STEPS, default=None, help='force this step and all after it')
    ap.add_argument('--until', choices=STEPS, default=None, help='stop after this step')
    args = ap.parse_args()

    mid = args.id
    inp, map_dir, work = INPUT / mid, MAPS / mid, WORK / mid
    logs = work / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    bag, calib, gt = scan_input(inp)
    print(f'input      : {inp.relative_to(ROOT)}/\n  recording  : {bag.relative_to(ROOT)}\n'
          f'  calibration: {calib.relative_to(ROOT) if calib else "automatic (from the .insv + the recording)"}\n'
          f'  reference  : {gt.relative_to(ROOT) if gt else "none (no scoring)"}')
    print(f'output     : {map_dir.relative_to(ROOT)}/   (work: {work.relative_to(ROOT)}/)')
    redo = set(STEPS[STEPS.index(args.redo):]) if args.redo else set()
    t_all = time.time()

    def run(step, script, *a, skip_if=None):
        if args.until and STEPS.index(step) > STEPS.index(args.until):
            return
        if step not in redo and skip_if is not None and skip_if():
            print(f'==> {step}: already done, skipping')
            return
        cmd = [PY, str(ROOT / 'pipeline' / script), *[str(x) for x in a]]
        print(f'==> [{time.strftime("%H:%M:%S")}] {step}')
        t0 = time.time()
        with open(logs / f'{step}.log', 'w') as log:
            p = subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                log.write(line)
                if '\r' not in line and 'it/s]' not in line and 's/it]' not in line and 'Warning' not in line:
                    sys.stdout.write('    ' + line)
            p.wait()
        if p.returncode:
            raise SystemExit(f'!!! {step} failed (exit {p.returncode}) -- see {(logs / (step + ".log")).relative_to(ROOT)}. '
                             f'Fix it and re-run the same command; finished steps are skipped.')
        print(f'    done in {time.time() - t0:.0f} s')

    m_arg = ['--map', mid]
    if not (map_dir / 'map.json').exists():
        extra = (['--cam-topics', *args.cam_topics] if args.cam_topics else []) \
            + (['--imu-topic', args.imu_topic] if args.imu_topic else [])
        run('create', 'insta360/new_insta_map.py', '--id', mid, '--bag', bag,
            *(['--calibration', calib] if calib else []), '--label', args.label or mid, *extra)
    elif 'create' in redo:
        raise SystemExit(f'--redo create would replace {map_dir.relative_to(ROOT)}; delete it yourself first')
    ex = m_arg + (['--t-start', args.t_start] if args.t_start is not None else []) \
        + (['--t-end', args.t_end] if args.t_end is not None else [])
    extractor = 'insta360/extract_insv.py' if bag.suffix.lower() == '.insv' else 'insta360/extract_frames.py'
    if bag.suffix.lower() == '.insv' and (args.cam_topics or args.imu_topic):
        print('    (--cam-topics/--imu-topic are ignored for .insv)')
    # done = frames + IMU written AND a calibration in the map (for .insv it is written last)
    run('extract', extractor, *ex, skip_if=lambda: (work / 'frames' / 'imu.csv').exists()
        and (map_dir / 'calibration_kalibr.yaml').exists())
    va = m_arg + (['--sfm-step', args.sfm_step] if args.sfm_step else []) \
        + (['--mask-hsv', args.mask_hsv] if args.mask_hsv else [])
    run('views', 'insta360/make_views.py', *va, skip_if=lambda: (work / 'views' / 'views_meta.json').exists())
    ra = m_arg + (['--local-conf', args.local_conf] if args.local_conf else []) \
        + (['--no-loops'] if args.no_loops else []) + (['--force', 'features'] if 'reconstruct' in redo else []) \
        + (['--camera-height', str(args.camera_height)] if args.camera_height else [])
    run('reconstruct', 'insta360/reconstruct.py', *ra)        # resumes stage by stage internally
    lifted, report = map_dir / 'keyframes' / 'lifted-points.h5', work / 'sfm' / 'report.json'
    run('keyframes', 'insta360/build_keyframes.py', *m_arg,
        skip_if=lambda: lifted.exists() and lifted.stat().st_mtime > report.stat().st_mtime)
    if not args.no_dense:
        da = m_arg + (['--colmap', args.colmap] if args.colmap else []) + shlex.split(args.dense_args)
        run('dense', 'insta360/dense.py', *da)        # depth maps are cached; re-runs only re-fuse/clean
    td, raw = map_dir / 'cloud' / 'topdown_xy.npy', map_dir / 'cloud' / 'all_raw_points.pcd'
    run('cloud', 'mapping/new_map.py', '--id', mid, '--restage',
        skip_if=lambda: td.exists() and td.stat().st_mtime > raw.stat().st_mtime)
    run('coverage', 'mapping/keyframe_coverage_qc.py', *m_arg)
    run('package', 'mapping/package_database.py', *m_arg)
    run('export', 'server/export_map.py', *m_arg)
    if gt:
        run('eval', 'insta360/eval_against_gt.py', *m_arg, '--gt', gt, '--gt-frame', args.gt_frame)

    if args.until and args.until != 'eval':
        print(f'\n==> stopped after {args.until!r} as asked; re-run without --until to continue')
        return
    man = json.loads((map_dir / 'map.json').read_text())
    rec = (man.get('insta360') or {}).get('reconstruction', {})
    size = sum(f.stat().st_size for f in map_dir.rglob('*') if f.is_file()) / 1e6
    print(f'\n==> map {mid!r} ready in {(time.time() - t_all) / 60:.1f} min')
    print(f'    {map_dir.relative_to(ROOT)}/  ({size:.0f} MB)  <- copy this folder into LiDAR-HLoc-main/maps/')
    if rec:
        print(f'    {rec.get("registered_frames")}/{rec.get("frames")} frames, {rec.get("points3D")} 3D points, '
              f'IMU |g| {rec.get("g_norm", 0):.3f} m/s^2')
    ev = work / 'eval' / 'insta360_eval.json'
    if gt and ev.exists():
        e = json.loads(ev.read_text())
        t, l = e['trajectory'], e.get('localization', {})
        print(f'    vs reference: ATE {t["ate_se3_rmse_m"]:.2f} m, scale error {t["scale_error_pct"]:.1f}%'
              + (f'; localized {l["localized"]}/{l["of"]} held-out frames, error vs map median '
                 f'{100 * l["rel_median_m"]:.1f} cm (absolute {l["abs_median_m"]:.2f} m)' if 'rel_median_m' in l else ''))
    print(f'    {work.relative_to(ROOT)}/ holds intermediates + logs; delete it when you are happy with the map')


if __name__ == '__main__':
    main()
