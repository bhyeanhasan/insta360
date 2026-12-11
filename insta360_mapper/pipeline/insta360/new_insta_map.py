#!/usr/bin/env python3
"""Insta360 step 0 -- create a map from an Insta360 recording (no LiDAR).

The Insta360 counterpart of mapping/new_map.py: makes maps/<id>/ + map.json,
records the recording, the Kalibr calibration and the stage parameters
(map.json["insta360"]), and copies the calibration into the map so the map
owns it. Every later stage takes only --map.

    python pipeline/insta360/new_insta_map.py --id site_floor1 \\
        --bag /data/site/floor1/run_1/rosbag \\
        --calibration /data/insta360_calib/kalibr_imucam_chain.yaml \\
        --label "Site, floor 1" --set-default

--bag: a ROS2 bag directory (metadata.yaml + .db3/.mcap) or a ROS1 .bag. Read
with the pure-Python `rosbags` reader, like the LiDAR path -- no ROS needed.

The calibration is per CAMERA (not per place): calibrate each Insta360 once with
Kalibr (kalibr_calibrate_cameras + kalibr_calibrate_imu_camera) and reuse it.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import DEFAULTS, load_kalibr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--id', required=True, help='map id (becomes maps/<id>/)')
    ap.add_argument('--label', default=None)
    ap.add_argument('--bag', required=True, help='ROS2 bag dir, ROS1 .bag, or an Insta360 .insv file')
    ap.add_argument('--calibration', default=None,
                    help='Kalibr camchain-imucam yaml (cam0, cam1 with T_cam_imu). Required for a bag; '
                         'optional for .insv (default: automatic, from the file + the recording)')
    ap.add_argument('--cam-topics', nargs='+', default=None, help=f"default {DEFAULTS['cam_topics']}")
    ap.add_argument('--imu-topic', default=None, help=f"default {DEFAULTS['imu_topic']}")
    ap.add_argument('--set-default', action='store_true', help='write maps/DEFAULT')
    args = ap.parse_args()

    bag = Path(args.bag).resolve()
    kind = 'insv' if bag.suffix.lower() == '.insv' else 'rosbag'
    if kind == 'rosbag' and not args.calibration:
        raise SystemExit('a ROS bag needs --calibration (a Kalibr yaml)')
    calib = Path(args.calibration).resolve() if args.calibration else None
    rel = lambda x: str(x.relative_to(mapdb.ROOT)) if x.is_relative_to(mapdb.ROOT) else str(x)
    if not bag.exists():
        raise SystemExit(f'no bag at {bag}')
    if calib:
        cams = load_kalibr(calib)                   # fail now, not three stages in
        for c, cam in cams.items():
            print(f'{c}: {cam.model}/{cam.dist} {cam.size[0]}x{cam.size[1]}  dt_cam_imu {cam.dt*1e3:.2f} ms')
    else:
        print('calibration: automatic (factory lens values in the .insv + IMU rotation measured in extract)')

    ins = {}
    if args.cam_topics:
        ins['cam_topics'] = args.cam_topics
    if args.imu_topic:
        ins['imu_topic'] = args.imu_topic
    m = mapdb.create(
        args.id,
        label=args.label or args.id,
        sensor='insta360',
        world_frame=f'{args.id} Insta360 world (rig SfM + IMU metric scale, gravity-aligned), metres, single floor',
        slam='Insta360 only: rig SfM (hloc + pycolmap) with IMU scale/gravity -- insta360_mapper (pipeline/insta360)',
        source_bags=rel(bag),
        source_kind=kind,
        calibration=rel(calib) if calib else 'auto',
        insta360=ins,
    )
    if calib:
        shutil.copyfile(calib, m.root / 'calibration_kalibr.yaml')   # the map owns its calibration
    print(f'created {m.root}/' + ('  (calibration copied to calibration_kalibr.yaml)' if calib else ''))
    if args.set_default:
        print(f'default map -> {mapdb.set_default(m.id)}')
    nxt = 'extract_insv.py' if kind == 'insv' else 'extract_frames.py'
    print(f'\nnext: python pipeline/insta360/{nxt} --map {m.id}')


if __name__ == '__main__':
    main()
