#!/usr/bin/env python3
"""Insta360 step 2 -- cut upright pinhole views out of the two fisheye lenses.

For every extracted frame with idx % sfm_step == 0, each lens gives one view per
yaw in yaws_deg (default -60/0/+60 -> 6 views per instant), rendered as a
1280x1024, 90 deg HFOV pinhole -- the same optical space as the LiDAR map's
keyframes and as a phone query. "Up" comes from the IMU (mean accelerometer
direction over the walk), so views stay upright however the camera is mounted:
SuperPoint/LightGlue are not rotation invariant.

Also writes one ignore-mask per view (255 = ignore): pixels that hardly change
over the whole walk are the mount, the helmet or the operator, and features on
them would move with the camera. Optional --mask-hsv masks a colour too (e.g.
high-vis clothing). Black outside the lens circle is masked in reconstruct.py.

People: every view is run through a person-segmentation model (PP-HumanSeg,
models/, onnxruntime) and the result is saved as views/people/<sensor>/<idx>.png.
This catches the person HOLDING the camera (handheld 360 recordings) and anyone
walking past; reconstruct.py drops keypoints on them, so they never reach the map.
--no-people-mask turns it off.

Out: output/work/<id>/views/<sensor>/<idx>.jpg, views/masks/<sensor>.png,
     views/views_meta.json (R_cam_view per sensor, pinhole, up vector)

    python pipeline/insta360/make_views.py --map <id>
    ... --sfm-step 15 --yaws -60 0 60
"""
import os, sys
if sys.platform == 'darwin':   # macOS: torch and pycolmap each bundle libomp; without this the 2nd aborts
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import (map_kalibr, load_map, params, pinhole_K,
                                           remap_tables, sensors, view_rotations, work_dir)


class PeopleSegmenter:
    """PP-HumanSeg (OpenCV model zoo, Apache-2.0) via onnxruntime -> uint8 mask, 255 = person."""
    MODEL = Path(__file__).resolve().parents[2] / 'models' / 'human_segmentation_pphumanseg_2023mar.onnx'

    def __init__(self, dilate_px=21):
        try:
            import onnxruntime as ort
        except ImportError:
            raise SystemExit('people masking needs onnxruntime: pip install onnxruntime '
                             '(or run with --no-people-mask)')
        if not self.MODEL.exists():
            raise SystemExit(f'missing {self.MODEL} (or run with --no-people-mask)')
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        self.s = ort.InferenceSession(str(self.MODEL), o, providers=['CPUExecutionProvider'])
        self.name = self.s.get_inputs()[0].name
        self.k = np.ones((dilate_px, dilate_px), np.uint8)

    def __call__(self, bgr):
        x = cv2.cvtColor(cv2.resize(bgr, (192, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = ((x.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        out = self.s.run(None, {self.name: x})[0][0]
        prob = cv2.resize(out.transpose(1, 2, 0), (bgr.shape[1], bgr.shape[0]))
        m = (prob.argmax(-1) > 0).astype(np.uint8) * 255
        return cv2.dilate(m, self.k) if m.any() else m


def static_mask(frames, size, thresh):
    fs = frames[::max(1, len(frames) // 100)]
    small = np.stack([cv2.resize(cv2.imread(str(f)), (size[0] // 4, size[1] // 4)).astype(np.float32)
                      for f in fs])
    m = (small.std(0).mean(-1) < thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    return cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) * 255, len(fs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--sfm-step', type=int, default=None, help='views every Nth frame (default 20 = 1.5 Hz)')
    ap.add_argument('--yaws', type=float, nargs='+', default=None, help='view yaws per lens, deg')
    ap.add_argument('--hfov', type=float, default=None, help='view HFOV deg (default 90)')
    ap.add_argument('--mask-hsv', type=json.loads, default=None,
                    help='colour to ignore, JSON [[h0,h1],...,smin,vmin], e.g. \'[[0,8],[170,180],110,50]\' for red')
    ap.add_argument('--no-people-mask', action='store_true', help='do not mask people')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    m = load_map(args.map)
    p = params(m, {'sfm_step': args.sfm_step, 'yaws_deg': args.yaws,
                   'view_hfov_deg': args.hfov, 'mask_hsv': args.mask_hsv})
    if p['sfm_step'] % p['frame_step']:
        raise SystemExit(f"sfm_step {p['sfm_step']} must be a multiple of frame_step {p['frame_step']}")
    work = work_dir(m)
    fr, out = work / 'frames', work / 'views'
    (out / 'masks').mkdir(parents=True, exist_ok=True)
    cams = map_kalibr(m, p['cams'])

    imu = pd.read_csv(fr / 'imu.csv').values
    a = imu[:, 4:7] / np.linalg.norm(imu[:, 4:7], axis=1, keepdims=True)
    up_imu = a.mean(0)
    up_imu /= np.linalg.norm(up_imu)
    tilt = np.degrees(np.arccos(np.clip(a @ up_imu, -1, 1)))
    print(f'up (IMU frame) {np.round(up_imu, 3)}; tilt from it: median {np.median(tilt):.1f} deg, '
          f'p95 {np.percentile(tilt, 95):.1f} deg')

    f, w, h = pinhole_K(p)
    meta = {'yaws_deg': p['yaws_deg'], 'up_imu': up_imu.tolist(), 'R_cam_view': {},
            'pinhole': {'model': 'PINHOLE', 'width': w, 'height': h, 'fx': f, 'fy': f,
                        'cx': w / 2, 'cy': h / 2}, 'sfm_step': p['sfm_step']}
    tables, masks = {}, {}
    for c, cam in cams.items():
        frames = sorted((fr / c).glob('*.jpg'))
        if not frames:
            raise SystemExit(f'no frames in {fr / c} -- run extract_frames.py first')
        smask, n = static_mask(frames, cam.size, p['static_mask_std'])
        Rs = view_rotations(cam.T_cam_imu[:3, :3] @ up_imu, p['yaws_deg'])
        for k, R in enumerate(Rs):
            s = f'{c}_v{k}'
            meta['R_cam_view'][s] = R.tolist()
            mu, mv = remap_tables(cam, R, p)
            tables[s] = (mu, mv)
            vm = cv2.remap(smask, mu, mv, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            vm[mu < 0] = 255
            masks[s] = vm
            cv2.imwrite(str(out / 'masks' / f'{s}.png'), vm)
            print(f'  {s}: yaw {p["yaws_deg"][k]:+.0f} deg, ignore {100 * (vm > 0).mean():.1f}% of the view')
    (out / 'views_meta.json').write_text(json.dumps(meta, indent=1))

    jobs = []
    for c in cams:
        for fpath in sorted((fr / c).glob('*.jpg')):
            idx = int(fpath.stem)
            if idx % p['sfm_step'] == 0:
                jobs.append((c, idx, fpath))
    for s in sensors(p):
        (out / s).mkdir(exist_ok=True)
    seg = None
    if not args.no_people_mask:
        seg = PeopleSegmenter()
        for s in sensors(p):
            (out / 'people' / s).mkdir(parents=True, exist_ok=True)

    def render(job):
        c, idx, fpath = job
        img = cv2.imread(str(fpath))
        for k in range(len(p['yaws_deg'])):
            s = f'{c}_v{k}'
            mu, mv = tables[s]
            v = cv2.remap(img, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            cv2.imwrite(str(out / s / f'{idx:06d}.jpg'), v, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if seg is not None:
                m = seg(v)
                people_px[0] += int(m.any())
                cv2.imwrite(str(out / 'people' / s / f'{idx:06d}.png'), m)

    people_px = [0]
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(render, jobs))
    if seg is not None:
        print(f'people masked in {people_px[0]} of {len(jobs) * len(p["yaws_deg"])} views')
    n_inst = len({j[1] for j in jobs})
    print(f'\n{n_inst} instants x {len(sensors(p))} views -> {out}')
    print(f'next: python pipeline/insta360/reconstruct.py --map {m.id}')


if __name__ == '__main__':
    main()
