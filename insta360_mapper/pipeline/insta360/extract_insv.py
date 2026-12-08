#!/usr/bin/env python3
"""Insta360 step 1 (for a raw .insv recording) -- frames, IMU and calibration.

An .insv from a current Insta360 (X3/X4/X5...) is an MP4 with one video stream
per lens plus a binary trailer holding the IMU (gyro + accelerometer, ~1 kHz),
the per-frame timestamps and Insta360's factory lens calibration. This reads it
all (telemetry-parser + ffmpeg, no Insta360 software) and writes exactly what
extract_frames.py writes for a ROS bag, plus the calibration, so every later
stage runs unchanged:

  output/work/<id>/frames/cam0/<idx>.jpg   reference lens, every frame_step-th frame
  output/work/<id>/frames/cam1/<idx>.jpg   back lens
  output/work/<id>/frames/cam{0,1}_stamps.csv, imu.csv     (seconds, rad/s, m/s^2)
  output/maps/<id>/calibration_kalibr.yaml (unless the input folder had a Kalibr yaml)
  output/work/<id>/calibration_report.json

Calibration, when none is given ("auto"):
  * lens intrinsics: Insta360's factory values from the file (Mei/omni model,
    xi = 2, radtan k1 k2 k3 p1 p2), rescaled to the video resolution;
  * lens-to-lens pose: the factory rig values from the file;
  * IMU -> reference-lens rotation and time offset: MEASURED from this recording
    (hand-eye): the rotation between consecutive frames from the images (SIFT +
    essential matrix) is matched to the gyro's rotation over the same interval.
    The back lens is measured too, only as a check against the factory rig.

Time-lapse recordings work as they are: the file stores the real capture time
of every frame, and the steps are chosen from the real frame rate (3 Hz kept,
1.5 Hz for the map), not the playback rate.

    python pipeline/insta360/extract_insv.py --map <id>
    ... --t-start 0 --t-end 40      # only part of the recording
"""
import os, sys
if sys.platform == 'darwin':   # macOS: torch and pycolmap each bundle libomp; without this the 2nd aborts
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import csv
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from insta360.insta_common import FisheyeCamera, find_ffmpeg, load_map, params, work_dir

KEEP_HZ, MAP_HZ = 3.0, 1.5          # frames kept / frames used for the map, in REAL time
MAX_RAY_DEG = 100.0                 # Insta360 lens limit (factory fov_limit 1.745 rad)


# ----------------------------------------------------------------------------- reading the trailer
def mp4_video_frame_counts(path):
    """Frame (sample) count of every video track, read from the MP4 header (stsz boxes):
    exact, no decoding, no ffprobe needed."""
    import struct
    counts = []

    def boxes(f, start, end):
        pos = start
        while pos + 8 <= end:
            f.seek(pos)
            size, typ = struct.unpack('>I4s', f.read(8))
            hdr = 8
            if size == 1:
                size = struct.unpack('>Q', f.read(8))[0]
                hdr = 16
            elif size == 0:
                size = end - pos
            if size < hdr:
                return
            yield typ.decode('latin1'), pos + hdr, pos + size
            pos += size

    with open(path, 'rb') as f:
        f.seek(0, 2)
        end = f.tell()
        for typ, a, b in boxes(f, 0, end):
            if typ != 'moov':
                continue
            for t2, a2, b2 in boxes(f, a, b):
                if t2 != 'trak':
                    continue
                is_video, n = False, None
                for t3, a3, b3 in boxes(f, a2, b2):
                    if t3 != 'mdia':
                        continue
                    for t4, a4, b4 in boxes(f, a3, b3):
                        if t4 == 'hdlr':
                            f.seek(a4 + 8)
                            is_video = f.read(4) == b'vide'
                        if t4 == 'minf':
                            for t5, a5, b5 in boxes(f, a4, b4):
                                if t5 == 'stbl':
                                    for t6, a6, b6 in boxes(f, a5, b5):
                                        if t6 in ('stsz', 'stz2'):
                                            f.seek(a6 + 8)
                                            n = struct.unpack('>I', f.read(4))[0]
                if is_video and n:
                    counts.append(n)
    return counts


def read_insv(path):
    """-> camera model, metadata, telemetry, per-frame times (s, 0 = first frame), IMU array.
    Frame times: time-lapse files carry an explicit per-frame 'Timestamps' list; normal video
    files do not, and there the sensor's exposure log (one entry per captured frame, same
    clock as the IMU) gives them."""
    import telemetry_parser
    tp = telemetry_parser.Parser(str(path))
    tel = tp.telemetry()[0]
    md = tel['Default']['Metadata']
    imu = tp.normalized_imu()                                       # ms relative to the first frame
    imu = np.array([[s['timestamp_ms'] / 1000.0, *np.radians(s['gyro']), *s['accl']] for s in imu
                    if s.get('gyro') is not None and s.get('accl') is not None])
    n = min(mp4_video_frame_counts(path) or [0])
    if 'Timestamps' in tel['Default']:
        ts = np.asarray(tel['Default']['Timestamps'], float)          # ms, camera clock
        st = (ts - ts[0]) / 1000.0
    else:
        ex = np.array([e['t'] for e in (tel.get('Exposure') or {}).get('Data', [])], float)
        fps = float(md.get('frame_rate') or 30) * 1000 / 1001 if md.get('frame_rate') in (30, 60, 24, 120) \
            else float(md.get('frame_rate') or 30)
        if len(ex) and n:
            dt = np.median(np.diff(ex))
            ex = ex[ex >= -0.5 * dt]
            if len(ex) >= n and abs(ex[0]) < 0.5 * dt:
                st = ex[:n] - ex[0]
            else:
                print(f'  (exposure log does not cover the video: {len(ex)} entries for {n} frames; '
                      f'using the nominal frame rate)')
                st = np.arange(n) / fps
        else:
            st = np.arange(n) / fps
    if n and len(st) > n:
        st = st[:n]
    if not len(st):
        raise SystemExit('could not determine the frame times of this .insv')
    return tp.model or md.get('camera_type'), md, tel, st, imu


def factory_lenses(md, tel, video_wh):
    """Per lens: intrinsics in VIDEO pixels (Mei/omni + radtan), its video track, and the
    factory pose of each lens in the reference lens's frame."""
    o = md.get('offset_v3')
    rig = tel['Lens']['Rig']['projection']['kind']['Rig']['cameras']
    pictures = tel['Lens']['Rig']['pictures']
    crop = md.get('window_crop_info') or {}
    src = crop.get('src_width') or 0
    dst = crop.get('dst_width') or src
    if not o or o[0] != 2 or len(rig) != 2:
        raise SystemExit('this .insv has no two-lens factory calibration (offset_v3) -- '
                         'calibrate the camera with Kalibr and put the yaml in the input folder')
    per = (len(o) - 2) // 2                      # [count, lens1(19), lens2(19), checksum]
    lenses = []
    for j in range(2):
        L = o[1 + j * per: 1 + (j + 1) * per]
        xi, fx, fy, cx, cy = L[0:5]
        k1, k2, k3, p1, p2 = L[11:16]
        full_w, full_h = L[16], L[17]           # side-by-side layout, one lens per full_h square
        cx -= j * full_h
        cx -= (src - dst) / 2 if src else 0
        cy -= (src - dst) / 2 if src else 0
        s = video_wh / dst if dst else 1.0
        cam = rig[j]
        track = pictures[cam['picture']['input']]['VideoTrack']
        q = cam['rotation']
        lenses.append({
            'track': int(track),
            'intrinsics': [float(xi), fx * s, fy * s, cx * s, cy * s],
            'distortion': [float(k1), float(k2), float(p1), float(p2), float(k3)],   # OpenCV order
            'R_lens_ref': Rotation.from_quat([q['x'], q['y'], q['z'], q['w']]).as_matrix(),
            't_lens_in_ref': np.asarray(cam['translation'], float),
            'image_circle_px': float(cam['image_circle']['radius']) * s,
        })
    return lenses


# ----------------------------------------------------------------------------- frames
def decode(ffmpeg, insv, stream, keep_idx, out_dir, tmp):
    """Decode the kept frames of one video stream to <out_dir>/<idx>.jpg (original frame index).
    Skipped when all of them are already there (a re-run after a later step failed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / f'{i:06d}.jpg').exists() for i in keep_idx):
        print(f'  stream {stream}: {len(keep_idx)} frames already decoded', flush=True)
        return
    shutil.rmtree(tmp, ignore_errors=True)
    if tmp.exists():                                   # could not remove a leftover: use a fresh one
        tmp = tmp.with_name(f'{tmp.name}_{os.getpid()}')
    tmp.mkdir(parents=True)
    lo, hi = min(keep_idx), max(keep_idx)
    step = keep_idx[1] - keep_idx[0] if len(keep_idx) > 1 else 1
    sel = f"between(n\\,{lo}\\,{hi})*not(mod(n-{lo}\\,{step}))"
    def run(sync_opt):
        return subprocess.run([ffmpeg, '-v', 'error', '-y', '-i', str(insv), '-map', f'0:v:{stream}',
                               '-vf', f"select='{sel}'", *sync_opt, '-q:v', '2',
                               '-start_number', '0', str(tmp / '%06d.jpg')], capture_output=True, text=True)
    r = run(['-fps_mode', 'passthrough'])
    if r.returncode and 'fps_mode' in (r.stderr or ''):          # ffmpeg < 5.1
        r = run(['-vsync', '0'])
    if r.returncode:
        raise SystemExit(f'ffmpeg failed on stream {stream}:\n{r.stderr[-2000:]}')
    got = sorted(tmp.glob('*.jpg'))
    if len(got) != len(keep_idx):
        raise SystemExit(f'ffmpeg gave {len(got)} frames for stream {stream}, expected {len(keep_idx)}')
    for f, idx in zip(got, keep_idx):
        f.replace(out_dir / f'{idx:06d}.jpg')
    try:
        tmp.rmdir()
    except OSError:
        pass


# ----------------------------------------------------------------------------- hand-eye
def pinhole_maps(cam, R_cam_view=np.eye(3), w=640, h=512, f=320.0):
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones((h, w))], -1) @ R_cam_view.T
    mu, mv, ok = cam.project(rays, MAX_RAY_DEG)
    mu[~ok] = -1
    mv[~ok] = -1
    return mu.astype(np.float32), mv.astype(np.float32), np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def image_rotations(frames, cam, idxs):
    """[(idx_a, idx_b, R_b_a)] between consecutive kept frames, from the images."""
    mu, mv, K = pinhole_maps(cam)
    bf = cv2.BFMatcher()

    def feats(i):
        sift = cv2.SIFT_create(3000)
        im = cv2.imread(str(frames / f'{i:06d}.jpg'), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        s = im.shape[1] / cam.size[0]
        im = cv2.remap(im, mu * s, mv * s, cv2.INTER_LINEAR)
        return sift.detectAndCompute(im, None)

    with ThreadPoolExecutor(4) as ex:
        F = list(ex.map(feats, idxs))
    out = []
    for a in range(len(idxs) - 1):
        (k0, d0), (k1, d1) = F[a], F[a + 1]
        if d0 is None or d1 is None or len(d0) < 50 or len(d1) < 50:
            continue
        ms = [m for m, n in bf.knnMatch(d0, d1, k=2) if m.distance < 0.75 * n.distance]
        if len(ms) < 40:
            continue
        p0 = np.float32([k0[m.queryIdx].pt for m in ms])
        p1 = np.float32([k1[m.trainIdx].pt for m in ms])
        if np.median(np.linalg.norm(p1 - p0, axis=1)) < 1.0:
            continue                      # camera standing still: no rotation to measure
        try:                              # OpenCV 5 asserts on degenerate point sets
            E, inl = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3):
                continue
            n, Rr, _, _ = cv2.recoverPose(E, p0, p1, K, mask=inl)
        except cv2.error:
            continue
        if n > 30:
            out.append((idxs[a], idxs[a + 1], Rr))
    return out


def gyro_rotation(ti, gyr, t0, t1):
    m = (ti >= t0) & (ti < t1)
    Rc = np.eye(3)
    for w, dt in zip(gyr[m], np.diff(np.append(ti[m], t1))):
        Rc = Rc @ Rotation.from_rotvec(w * dt).as_matrix()
    return Rc


def hand_eye(rels, st, imu, delays_ms):
    """R_cam_imu and the time offset (t_imu = t_cam + dt) that best map gyro rotations onto
    image rotations; robust (re-fit on the pairs within 3x the median residual)."""
    ti, gyr = imu[:, 0], imu[:, 1:4]
    best = None
    for d in delays_ms:
        a, b = [], []
        for i0, i1, Rr in rels:
            vc = Rotation.from_matrix(Rr.T).as_rotvec()
            if np.linalg.norm(vc) < np.radians(3):
                continue
            a.append(vc)
            b.append(Rotation.from_matrix(gyro_rotation(ti, gyr, st[i0] + d / 1000, st[i1] + d / 1000)).as_rotvec())
        if len(a) < 10:
            continue
        a, b = np.array(a), np.array(b)
        Rr, _ = Rotation.align_vectors(a, b)
        res = np.degrees(np.linalg.norm(a - Rr.apply(b), axis=1))
        keep = res < 3 * np.median(res) + 0.1
        Rr, _ = Rotation.align_vectors(a[keep], b[keep])
        res = np.degrees(np.linalg.norm(a[keep] - Rr.apply(b[keep]), axis=1))
        cand = (float(np.median(res)), d, Rr.as_matrix(), int(keep.sum()))
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        raise SystemExit('hand-eye: too few rotating frame pairs -- the walk needs some turning')
    return {'median_residual_deg': best[0], 'dt_ms': best[1], 'R_cam_imu': best[2], 'pairs': best[3]}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--t-start', type=float, default=None, help='seconds of real time from the first frame')
    ap.add_argument('--t-end', type=float, default=None)
    args = ap.parse_args()
    m = load_map(args.map)
    insv = Path(m.manifest['source_bags'])
    if not insv.is_absolute():
        insv = mapdb.ROOT / insv
    work = work_dir(m)
    fr = work / 'frames'
    fr.mkdir(parents=True, exist_ok=True)

    model, md, tel, st_all, imu = read_insv(insv)
    vw = int((md.get('dimension') or {}).get('x') or 0) or int(tel['Lens']['Data']['calib_dimension']['w'])
    n = len(st_all)
    fps = 1 / np.median(np.diff(st_all))
    tl = md.get('timelapse_interval') or 0
    print(f'{model}: {n} frames, {vw}x{vw} per lens, real frame rate {fps:.2f} Hz'
          + (f' (time-lapse, one frame per {tl} ms)' if tl else '') + f', walk {st_all[-1]:.1f} s')
    print(f'IMU: {len(imu)} samples, {1 / np.median(np.diff(imu[:, 0])):.0f} Hz, '
          f'|accel| median {np.median(np.linalg.norm(imu[:, 4:7], axis=1)):.2f} m/s^2')

    # steps from the REAL rate, unless the user set them
    ins = dict(m.manifest.get('insta360') or {})
    fs = ins.get('frame_step') or max(1, int(round(fps / KEEP_HZ)))
    ss = ins.get('sfm_step') or fs * max(1, int(round(KEEP_HZ / MAP_HZ)))
    p = params(m, {'frame_step': fs, 'sfm_step': ss, 'max_ray_deg': MAX_RAY_DEG})
    lo = args.t_start or 0.0
    hi = args.t_end if args.t_end is not None else np.inf
    keep = [i for i in range(0, n, fs) if lo <= st_all[i] < hi]
    print(f'keeping every {fs} frame(s): {len(keep)} instants ({fps / fs:.1f} Hz); map uses every {ss}')

    # ---- calibration: given (Kalibr) or auto (factory intrinsics + measured IMU rotation)
    lenses = factory_lenses(md, tel, vw)        # [reference lens, back lens]
    calib_out = m.root / 'calibration_kalibr.yaml'
    given = m.manifest.get('calibration') not in (None, '', 'auto')

    # ---- frames: cam0 = reference lens, cam1 = back lens
    ffmpeg = find_ffmpeg()
    print(f'decoding both lenses (cam0 = video stream {lenses[0]["track"]}, cam1 = stream {lenses[1]["track"]}) '
          f'with {ffmpeg} ...', flush=True)
    with ThreadPoolExecutor(2) as ex:             # one ffmpeg per lens, in parallel
        list(ex.map(lambda kL: decode(ffmpeg, insv, kL[1]['track'], keep, fr / f'cam{kL[0]}',
                                      work / f'_tmp_cam{kL[0]}'), enumerate(lenses)))
    for k in range(2):
        with open(fr / f'cam{k}_stamps.csv', 'w') as f:
            w_ = csv.writer(f)
            w_.writerow(['idx', 'header_t', 'bag_t', 'own_idx'])
            for i in range(n):
                w_.writerow([i, f'{st_all[i]:.6f}', f'{st_all[i]:.6f}', i])
    with open(fr / 'imu.csv', 'w') as f:
        w_ = csv.writer(f)
        w_.writerow(['t', 'wx', 'wy', 'wz', 'ax', 'ay', 'az'])
        w_.writerows([[f'{r[0]:.6f}', *r[1:]] for r in imu])

    report = {'camera': model, 'frames': n, 'real_fps': fps, 'timelapse_ms': tl, 'kept': len(keep),
              'frame_step': fs, 'sfm_step': ss}
    if given:
        print(f'calibration: using the given Kalibr file ({m.manifest["calibration"]})')
    else:
        print('calibration: factory lens intrinsics from the file; measuring IMU -> lens rotation ...', flush=True)
        cams = []
        for L in lenses:
            cams.append(FisheyeCamera({'camera_model': 'omni', 'distortion_model': 'radtan',
                                       'intrinsics': L['intrinsics'], 'distortion_coeffs': L['distortion'],
                                       'resolution': [vw, vw], 'T_cam_imu': np.eye(4).tolist()}))
        he = []
        for k in range(2):
            rels = image_rotations(fr / f'cam{k}', cams[k], keep)
            he.append(hand_eye(rels, st_all, imu, range(-100, 101, 5)))
            print(f'  cam{k}: {he[k]["pairs"]} frame pairs, median residual {he[k]["median_residual_deg"]:.2f} deg, '
                  f'clock offset {he[k]["dt_ms"]} ms')
        R0 = he[0]['R_cam_imu']
        # back lens: factory lens-to-lens pose on top of the measured reference rotation
        R_10 = lenses[1]['R_lens_ref']
        c1 = lenses[1]['t_lens_in_ref']
        T0 = np.eye(4)
        T0[:3, :3] = R0
        T1 = np.eye(4)
        T1[:3, :3] = R_10 @ R0
        T1[:3, 3] = -R_10 @ c1
        check = np.degrees(Rotation.from_matrix(he[1]['R_cam_imu'] @ T1[:3, :3].T).magnitude())
        print(f'  back lens: measured vs factory rig differ by {check:.2f} deg')
        report |= {'hand_eye': [{k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in h.items()} for h in he],
                   'backlens_measured_vs_factory_deg': float(check)}
        if he[0]['median_residual_deg'] > 2.0:
            raise SystemExit('!! IMU -> lens rotation is unreliable (residual > 2 deg): too little turning, '
                             'or broken IMU data. Calibrate with Kalibr and put the yaml in the input folder.')
        if check > 5.0:
            print('  !! back lens disagrees with the factory rig by > 5 deg -- check the result')
        dt = he[0]['dt_ms'] / 1000.0
        doc = {}
        for k, (L, T) in enumerate(zip(lenses, (T0, T1))):
            doc[f'cam{k}'] = {
                'T_cam_imu': [[float(x) for x in row] for row in T],
                'cam_overlaps': [1 - k],
                'camera_model': 'omni',
                'intrinsics': [float(x) for x in L['intrinsics']],
                'distortion_model': 'radtan',
                'distortion_coeffs': [float(x) for x in L['distortion']],
                'resolution': [vw, vw],
                'rostopic': f'insv video stream {L["track"]}',
                'timeshift_cam_imu': float(dt),
            }
        hdr = (f'# Auto-calibration for {model} from {insv.name}\n'
               f'#  intrinsics + lens-to-lens pose: Insta360 factory values stored in the file\n'
               f'#  IMU -> lens rotation + time offset: measured from this recording (hand-eye, '
               f'median residual {he[0]["median_residual_deg"]:.2f} deg)\n'
               f'#  omni = Mei/unified model, intrinsics [xi, fx, fy, cx, cy]; radtan [k1, k2, p1, p2, k3]\n')
        calib_out.write_text(hdr + yaml.safe_dump(doc, sort_keys=False))
        print(f'  -> {calib_out}')
    (work / 'calibration_report.json').write_text(json.dumps(report, indent=1, default=float))
    m.update_manifest(insta360={**m.manifest.get('insta360', {}), 'camera': model,
                                'n_frames': n, 'real_fps': fps, 'frames_kept': {'cam0': len(keep), 'cam1': len(keep)}})
    print(f'\n-> {fr}\nnext: python pipeline/insta360/make_views.py --map {m.id}')


if __name__ == '__main__':
    main()
