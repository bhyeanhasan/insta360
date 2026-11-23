#!/usr/bin/env python3
"""Insta360 step 1 -- dump the lens images and the IMU out of the bag.

Writes output/work/<id>/frames/:
    cam0/000000.jpg ...   every frame_step-th frame of each lens (the JPEG bytes
    cam1/000000.jpg ...   as recorded -- no re-encode)
    cam0_stamps.csv       idx, header_t, bag_t   for EVERY frame (not just kept ones)
    cam1_stamps.csv
    imu.csv               t, wx, wy, wz, ax, ay, az   (rad/s, m/s^2), all samples

A frame idx names one rig instant: cam1 images are filed under the idx of the
cam0 frame nearest in time, and the pairing error is reported (the Insta360
exposes both lenses together, so it should be ~0).

    python pipeline/insta360/extract_frames.py --map <id>
    ... --t-start 0 --t-end 60      # only seconds [0, 60) of the recording (smoke test)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import load_map, params, work_dir


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--frame-step', type=int, default=None, help='keep every Nth frame (default 10 = 3 Hz)')
    ap.add_argument('--t-start', type=float, default=None, help='seconds from the first image')
    ap.add_argument('--t-end', type=float, default=None, help='seconds from the first image')
    args = ap.parse_args()
    m = load_map(args.map)
    p = params(m, {'frame_step': args.frame_step})
    out = work_dir(m) / 'frames'
    out.mkdir(parents=True, exist_ok=True)

    from rosbags.highlevel import AnyReader
    bag = Path(m.manifest['source_bags'])
    if not bag.is_absolute():
        bag = mapdb.ROOT / bag
    topics = dict(zip(p['cam_topics'], p['cams']))
    ref = p['cams'][0]
    cam_rows = {c: [] for c in p['cams']}
    imu_rows = []
    with AnyReader([bag]) as reader:
        have = {c.topic for c in reader.connections}
        missing = [t for t in [*topics, p['imu_topic']] if t not in have]
        if missing:
            raise SystemExit(f'topics {missing} not in {bag}; it has {sorted(have)}')
        conns = [c for c in reader.connections if c.topic in topics]
        # pass 1: the stamp of every image + all IMU samples
        for conn, bag_t, raw in reader.messages(connections=conns):
            cam = topics[conn.topic]
            t = stamp(reader.deserialize(raw, conn.msgtype))
            cam_rows[cam].append((len(cam_rows[cam]), t, bag_t * 1e-9))
        imu_conn = [c for c in reader.connections if c.topic == p['imu_topic']]
        for conn, bag_t, raw in reader.messages(connections=imu_conn):
            msg = reader.deserialize(raw, conn.msgtype)
            w, a = msg.angular_velocity, msg.linear_acceleration
            imu_rows.append((stamp(msg), w.x, w.y, w.z, a.x, a.y, a.z))

        ref_t = np.array([r[1] for r in cam_rows[ref]])
        t0 = ref_t.min()
        lo = t0 + (args.t_start or 0.0)
        hi = t0 + args.t_end if args.t_end is not None else np.inf
        rig_idx, keep = {}, {}
        for cam in p['cams']:
            ts = np.array([r[1] for r in cam_rows[cam]])
            # file every image under the idx of the nearest reference-lens frame
            j = np.clip(np.searchsorted(ref_t, ts), 1, len(ref_t) - 1)
            j = np.where(np.abs(ref_t[j - 1] - ts) < np.abs(ref_t[j] - ts), j - 1, j)
            rig_idx[cam] = j
            keep[cam] = (j % p['frame_step'] == 0) & (ts >= lo) & (ts < hi)
            err = np.abs(ref_t[j] - ts)
            print(f'{cam}: {len(ts)} frames, {keep[cam].sum()} to keep; pairing to {ref}: '
                  f'median {np.median(err)*1e3:.2f} ms, max {err.max()*1e3:.2f} ms')
            if np.median(err) > 0.005:
                print(f'  !! {cam} is not frame-synchronous with {ref} -- the rig model '
                      f'assumes both lenses expose together')
            (out / cam).mkdir(exist_ok=True)
            with open(out / f'{cam}_stamps.csv', 'w') as f:
                w_ = csv.writer(f)
                w_.writerow(['idx', 'header_t', 'bag_t', 'own_idx'])
                for (k, t, bt), ridx in zip(cam_rows[cam], j):
                    w_.writerow([int(ridx), f'{t:.9f}', f'{bt:.9f}', k])
        # pass 2: write the kept images (JPEG bytes as recorded, no re-encode)
        counters = {c: 0 for c in p['cams']}
        for conn, _, raw in reader.messages(connections=conns):
            cam = topics[conn.topic]
            k = counters[cam]
            counters[cam] += 1
            if keep[cam][k]:
                msg = reader.deserialize(raw, conn.msgtype)
                (out / cam / f'{int(rig_idx[cam][k]):06d}.jpg').write_bytes(bytes(msg.data))
    n_kept = {c: int(keep[c].sum()) for c in p['cams']}

    imu = np.array(imu_rows)
    imu = imu[np.argsort(imu[:, 0])]
    with open(out / 'imu.csv', 'w') as f:
        w_ = csv.writer(f)
        w_.writerow(['t', 'wx', 'wy', 'wz', 'ax', 'ay', 'az'])
        w_.writerows([[f'{r[0]:.9f}', *r[1:]] for r in imu])
    dt = np.diff(imu[:, 0])
    g = np.linalg.norm(imu[:, 4:7], axis=1)
    print(f'imu: {len(imu)} samples, {1/np.median(dt):.0f} Hz, max gap {dt.max()*1e3:.1f} ms, '
          f'|a| median {np.median(g):.2f} m/s^2')
    if abs(np.median(g) - 9.81) > 0.5:
        print('  !! median |accel| is far from 9.81 -- check the IMU units (m/s^2 expected)')
    if imu[0, 0] > lo or imu[-1, 0] < min(hi, ref_t[-1]):
        print('  !! the IMU does not cover the whole image span')
    m.update_manifest(insta360={**m.manifest.get('insta360', {}),
                                'n_frames': len(cam_rows[ref]), 'frames_kept': n_kept})
    print(f'\n-> {out}\nnext: python pipeline/insta360/make_views.py --map {m.id}')


if __name__ == '__main__':
    main()
