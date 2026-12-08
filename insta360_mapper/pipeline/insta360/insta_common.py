"""Shared pieces of the Insta360 mapping path: calibration, camera models, view
geometry, the per-map work directory and the stage parameters kept in map.json.

This project turns an Insta360 recording into a VPS map with the same layout and
schema as LiDAR-HLoc's maps/<id>/ (it replaces that repo's Phase 0 + Phase 1 +
lift_keypoints). Copy maps/<id>/ into LiDAR-HLoc/maps/ and its localizers, nav
and server read it unchanged.

Frames used throughout
----------------------
  imu   : the camera's IMU (Kalibr imu0). Body frame of the map trajectory.
  cam0/1: the two fisheye lenses (Kalibr camN). p_cam = T_cam_imu @ p_imu.
  view  : a virtual upright pinhole cut from one lens: z forward, x right,
          y down (gravity). R_cam_view maps view rays into the lens frame.
  rig   : COLMAP's rig frame == the reference view (REF_SENSOR).
  world : gravity-aligned (z up), metres, origin at the first SfM frame's IMU.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb

# ----------------------------------------------------------------------------- defaults
# Every stage reads its parameters from map.json["insta360"] (written by
# new_insta_map.py), so a flag only needs passing to CHANGE something. A flag
# that is passed is written back, so the next stage and a re-run agree.
DEFAULTS = {
    'cams': ['cam0', 'cam1'],                      # Kalibr camera blocks
    'cam_topics': ['/cam0/image_raw/compressed', '/cam1/image_raw/compressed'],
    'imu_topic': '/imu/data_raw',
    'frame_step': 10,          # extract_frames: keep every Nth camera frame
    'sfm_step': 20,            # make_views/reconstruct: SfM + keyframe rate (multiple of frame_step)
    'yaws_deg': [-60, 0, 60],  # views per lens, around the lens axis, horizontal
    'view_width': 1280, 'view_height': 1024, 'view_hfov_deg': 90.0,   # == office keyframes
    'max_ray_deg': 101.0,      # rays further off the lens axis are left black
    'static_mask_std': 12.0,   # pixels steadier than this over the walk = mount / helmet
    'mask_hsv': None,          # optional colour mask, e.g. [[0,8],[170,180],110,50] (H ranges, S min, V min)
    'local_conf': 'superpoint_max',
    'global_conf': 'netvlad',
    'match_conf': 'superpoint+lightglue',
    'seq_lags': [1, 2, 3],     # sequential pairs: same view, these frame lags
    'loop_radius_m': 3.0,      # loop pairs: views closer than this ...
    'loop_min_dt_s': 8.0,      # ... captured at least this far apart ...
    'loop_min_cos': 0.6,       # ... looking roughly the same way
    'loop_per_image': 4,
    'retrieval_topk': 3,       # NetVLAD loop pairs per view (0 = off)
    'min_track_len': 3,        # lifted 3D: a point must be seen in >= this many views
    'max_reproj_px': 2.0,      # ... with mean reprojection error below this
    'gravity_tol': 0.3,        # |g| from the IMU fit must be 9.81 +- this, else fail
}
REF_SENSOR = 'cam0_v1'
G = 9.81


def params(m, overrides=None):
    """DEFAULTS <- map.json["insta360"] <- non-None overrides. Overrides are saved."""
    p = dict(DEFAULTS)
    p.update(m.manifest.get('insta360') or {})
    changed = {k: v for k, v in (overrides or {}).items() if v is not None}
    if changed:
        p.update(changed)
        m.update_manifest(insta360={**(m.manifest.get('insta360') or {}), **changed})
    return p


def sensors(p):
    return [f'{c}_v{k}' for c in p['cams'] for k in range(len(p['yaws_deg']))]


def sensors_ref_first(p):
    s = sensors(p)
    return [REF_SENSOR] + [x for x in s if x != REF_SENSOR]


# ----------------------------------------------------------------------------- work dir
def work_dir(m):
    """Intermediate files for one map: output/work/<id>/ (frames, views, sfm, logs,
    eval). Kept out of output/maps/<id>/ so the map stays the shippable asset."""
    d = mapdb.WORK_ROOT / m.id
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_map(map_id):
    m = mapdb.load(map_id)
    if m.manifest.get('sensor') != 'insta360':
        raise SystemExit(f'map {m.id!r} was not created by new_insta_map.py '
                         f'(map.json has no sensor=insta360)')
    return m


# ----------------------------------------------------------------------------- calibration
def map_kalibr(m, cams=('cam0', 'cam1')):
    """The map's own copy of the calibration (new_insta_map.py copies it in), so a
    map stays buildable after it moves machines; falls back to the recorded path."""
    own = m.root / 'calibration_kalibr.yaml'
    if own.exists():
        return load_kalibr(own, cams)
    c = Path(m.manifest['calibration'])
    return load_kalibr(c if c.is_absolute() else mapdb.ROOT / c, cams)


def load_kalibr(path, cams=('cam0', 'cam1')):
    """Kalibr camchain(-imucam) yaml -> {cam: FisheyeCamera}. Tolerates the
    '%YAML:1.0' header and commented alternative blocks (as in the Hilti files)."""
    txt = '\n'.join(l for l in Path(path).read_text().splitlines() if not l.lstrip().startswith('%'))
    c = yaml.safe_load(txt)
    out = {}
    for cam in cams:
        if cam not in c:
            raise SystemExit(f'{path}: no {cam!r} block')
        if 'T_cam_imu' not in c[cam]:
            raise SystemExit(f'{path}: {cam} has no T_cam_imu -- need an IMU-camera '
                             f'(kalibr_calibrate_imu_camera) result, not a camera-only one')
        out[cam] = FisheyeCamera(c[cam])
    return out


class FisheyeCamera:
    """Kalibr camera: pinhole+equidistant (Kannala-Brandt), pinhole+radtan, EUCM, or
    omni (Mei / unified, Insta360's own lens model: intrinsics [xi, fx, fy, cx, cy]) with
    radtan distortion [k1, k2, p1, p2] or [k1, k2, p1, p2, k3].
    Projection is valid beyond 90 deg for the fisheye models (Insta360 lenses ~200 deg)."""

    def __init__(self, b):
        self.model = b['camera_model']
        self.dist = b.get('distortion_model', 'none')
        self.intr = [float(x) for x in b['intrinsics']]
        self.D = np.array(b.get('distortion_coeffs') or [], float)
        self.size = tuple(int(x) for x in b['resolution'])          # (w, h)
        self.T_cam_imu = np.array(b['T_cam_imu'], float)
        self.dt = float(b.get('timeshift_cam_imu', 0.0))           # t_imu = t_cam + dt
        ok = (self.model == 'pinhole' and self.dist in ('equidistant', 'radtan', 'none')) \
            or self.model == 'eucm' or (self.model == 'omni' and self.dist in ('radtan', 'none'))
        if not ok:
            raise SystemExit(f'unsupported Kalibr camera {self.model}/{self.dist} '
                             f'(supported: pinhole-equi, pinhole-radtan, eucm, omni-radtan)')

    def to_dict(self):
        return {'camera_model': self.model, 'distortion_model': self.dist,
                'intrinsics': self.intr, 'distortion_coeffs': self.D.tolist(),
                'resolution': list(self.size), 'timeshift_cam_imu': self.dt}

    def project(self, rays, max_ray_deg=180.0):
        """rays (...,3) in the lens frame -> u, v, valid."""
        x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
        n = np.linalg.norm(rays, axis=-1)
        off_axis = np.degrees(np.arccos(np.clip(z / n, -1, 1)))
        if self.model == 'omni':
            xi, fx, fy, cx, cy = self.intr
            den = z + xi * n
            valid = den > 1e-9
            den = np.where(valid, den, 1.0)
            xs, ys = x / den, y / den
            u, v = _radtan(xs, ys, self.D)
            u, v = fx * u + cx, fy * v + cy
        elif self.model == 'eucm':
            a, b, fx, fy, cx, cy = self.intr
            d = np.sqrt(b * (x * x + y * y) + z * z)
            den = a * d + (1 - a) * z
            valid = den > 1e-9
            den = np.where(valid, den, 1.0)
            u, v = fx * x / den + cx, fy * y / den + cy
        else:
            fx, fy, cx, cy = self.intr
            if self.dist == 'equidistant':
                rho = np.sqrt(x * x + y * y) + 1e-12
                th = np.arctan2(rho, z)
                k1, k2, k3, k4 = self.D
                t2 = th * th
                r = th * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
                u, v = fx * r * x / rho + cx, fy * r * y / rho + cy
                valid = np.ones_like(z, bool)
            else:
                valid = z > 1e-6
                zz = np.where(valid, z, 1.0)
                xn, yn = x / zz, y / zz
                if self.dist == 'radtan':
                    xn, yn = _radtan(xn, yn, self.D)
                u, v = fx * xn + cx, fy * yn + cy
        w, h = self.size
        valid &= (off_axis <= max_ray_deg) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        return u, v, valid


def _radtan(x, y, D):
    """OpenCV/Kalibr radial-tangential distortion, coefficients [k1, k2, p1, p2(, k3)]."""
    if len(D) == 0:
        return x, y
    k1, k2, p1, p2 = D[:4]
    k3 = D[4] if len(D) > 4 else 0.0
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    return (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def find_ffmpeg():
    """System ffmpeg if there is one, else the one bundled with imageio-ffmpeg (pip)."""
    import shutil
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit('no ffmpeg: pip install imageio-ffmpeg (or install ffmpeg)')


# ----------------------------------------------------------------------------- views
def pinhole_K(p):
    w, h = p['view_width'], p['view_height']
    f = (w / 2) / np.tan(np.radians(p['view_hfov_deg']) / 2)
    return f, w, h


def view_rotations(up_cam, yaws_deg):
    """R_cam_view (view -> lens) for upright horizontal views around the lens axis."""
    up = up_cam / np.linalg.norm(up_cam)
    fwd = np.array([0, 0, 1.0]) - up * up[2]
    if np.linalg.norm(fwd) < 0.2:
        raise SystemExit('a lens axis is within ~12 deg of vertical -- upright views '
                         'around it are undefined; mount the camera with the lenses horizontal')
    fwd /= np.linalg.norm(fwd)
    right0 = np.cross(-up, fwd)
    Rs = []
    for yaw in yaws_deg:
        a = np.radians(yaw)
        z = np.cos(a) * fwd + np.sin(a) * right0
        y = -up
        Rs.append(np.stack([np.cross(y, z), y, z], 1))
    return Rs


def remap_tables(cam, R_cam_view, p):
    f, w, h = pinhole_K(p)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones((h, w))], -1) @ R_cam_view.T
    mu, mv, ok = cam.project(rays, p['max_ray_deg'])
    mu[~ok] = -1
    mv[~ok] = -1
    return mu.astype(np.float32), mv.astype(np.float32)


def T_view_imu(cam, R_cam_view):
    """4x4 p_view = T @ p_imu."""
    T = np.eye(4)
    T[:3, :3] = R_cam_view.T @ cam.T_cam_imu[:3, :3]
    T[:3, 3] = R_cam_view.T @ cam.T_cam_imu[:3, 3]
    return T


def load_views_meta(work):
    f = work / 'views' / 'views_meta.json'
    if not f.exists():
        raise SystemExit(f'no {f} -- run make_views.py first')
    meta = json.loads(f.read_text())
    meta['R_cam_view'] = {k: np.array(v) for k, v in meta['R_cam_view'].items()}
    return meta


def sensor_T_view_imu(cams, meta, sensor):
    return T_view_imu(cams[sensor.split('_')[0]], meta['R_cam_view'][sensor])


# ----------------------------------------------------------------------------- misc
def stamps(work, cam='cam0'):
    """frame idx -> header time (s) for one lens."""
    import csv
    with open(work / 'frames' / f'{cam}_stamps.csv') as f:
        return {int(r['idx']): float(r['header_t']) for r in csv.DictReader(f)}


def view_name(sensor, idx):
    return f'{sensor}/{idx:06d}.jpg'


def parse_view_name(name):
    s, f = name.split('/')
    return s, int(f[:-4])


def kf_name(sensor, idx):
    """Flat keyframe file name in maps/<id>/keyframes/images (package_database keys by it)."""
    return f'kf_{idx:06d}_{sensor}.jpg'


def tum_line(t, T):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return f'{t:.9f} ' + ' '.join(f'{v:.6f}' for v in (*T[:3, 3], *q))


# ----------------------------------------------------------------------------- torch worker
WORKER = Path(__file__).resolve().parent / 'hloc_worker.py'


def hloc_worker(*args):
    """Run hloc's torch side (features/matching) in its own process WITHOUT pycolmap:
    torch and pycolmap each bundle libomp, and on macOS two copies in one process
    crash (OMP Error #15 / pthread_mutex_init). See hloc_worker.py."""
    import os
    import subprocess
    env = dict(os.environ)
    if sys.platform == 'darwin':
        env.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    p = subprocess.Popen([sys.executable, '-u', str(WORKER), *[str(a) for a in args]], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = []
    for line in p.stdout:                       # stream, so long steps show progress
        line = line.rstrip('\n')
        if line.startswith('OUTPUT '):
            out.append(line[7:])
        else:
            print('   ', line, flush=True)
    p.wait()
    if p.returncode:
        raise SystemExit(f'hloc worker failed ({" ".join(map(str, args[:2]))}), exit {p.returncode}')
    return out
