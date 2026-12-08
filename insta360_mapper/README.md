# insta360_mapper — Insta360 recording in, VPS map out (no LiDAR)

```
insta360_mapper/
├── input/<id>/          ← YOU PUT: the recording (.insv, or a ROS bag + its calibration)
├── output/
│   ├── maps/<id>/       ← YOU GET: the map, same format as LiDAR-HLoc maps
│   └── work/<id>/          intermediate files, logs/, eval/  (deletable)
├── build_map.py            the one command
└── pipeline/               the code
```

## Quick start

```bash
# once
conda env create -f environment.yml && conda activate insta360_mapper
./setup_env.sh                       # requirements.txt + hloc + LightGlue
# (or in any Python 3.10 env: pip install -r requirements.txt && ./setup_env.sh)
# (LiDAR-HLoc's vps_all env works too: conda activate vps_all; pip install rosbags)

# per place -- straight from the camera (.insv):
mkdir -p input/site_floor1
cp /path/to/VID_xxx.insv  input/site_floor1/
python build_map.py --id site_floor1

# ...or from a ROS bag (needs the camera's Kalibr calibration):
cp -r /path/to/recording/rosbag        input/site_floor1/
cp    /path/to/my_camera_kalibr.yaml   input/site_floor1/
```

Then copy `output/maps/site_floor1/` into `LiDAR-HLoc-main/maps/`. The
localizers, nav and the server use it unchanged.

**Input folder rules** (`input/README.md`): exactly one recording (a `.insv`,
or a ROS bag), a Kalibr yaml (required for a bag, optional for `.insv`), and
optionally one `*.tum` reference trajectory. If a reference is there, the map is scored against it,
written to `output/work/<id>/eval/`. It is never used to build the map.

**`.insv` (raw Insta360).** The file carries everything: both lens videos, the
IMU (gyro + accelerometer, 1 kHz), the real capture time of every frame (so
time-lapse recordings work) and Insta360's factory lens calibration. Without a
yaml the calibration is automatic: factory lens intrinsics and lens-to-lens pose
from the file, and the IMU-to-lens rotation and clock offset measured from the
recording (image rotations matched to gyro rotations). The log reports how well
it fits (`median residual` should be under ~1°). Needs some turning during the
walk. Tested with an Insta360 X5 (single .insv with both lenses); older
dual-file recordings (`_00_`/`_10_`) are not supported yet.

**For a ROS bag, the calibration is per camera, not per place.** Calibrate each Insta360 once
with Kalibr (`kalibr_calibrate_cameras`, then `kalibr_calibrate_imu_camera`) and
copy the same yaml into every input folder recorded with that camera. Supported
models: pinhole+equidistant, pinhole+radtan, eucm.

**The map** (`output/maps/<id>/`):

```
map.json                  manifest (sensor=insta360, feature confs, parameters, results)
calibration_kalibr.yaml   the calibration it was built with
cloud/                    trajectory.txt (TUM, IMU body, gravity-aligned, metres), all_raw_points.pcd,
                          all_downsampled_points.pcd, topdown_xy.npy, trajectory.png
keyframes/                images/, poses.json, feats-*.h5, global-feats-netvlad.h5, lifted-points.h5, coverage_qc.png
export/                   map.png + map_meta.json (phone app)
nav/                      empty: mark POIs in LiDAR-HLoc (nav/mark_points.py)
vps_map.h5                the packaged database
```

Re-running the same command **resumes**: finished steps are skipped.
`--redo <step>` forces a step and everything after it; `--until <step>` stops
after one (e.g. read the bag on one machine and finish on a GPU box).

## Dense point cloud (this branch: `dense-cloud`, needs an NVIDIA GPU)

On `master` the map's 3D comes only from SfM triangulation: about 40% of keypoints get a
3D point (the LiDAR pipeline lifts ~90% by reading LiDAR depth under each keypoint), and the
cloud has points only where SuperPoint found keypoints. On this branch an extra step,
`dense`, runs after `keyframes`:

1. **Depth maps:** COLMAP PatchMatch stereo computes a depth map for every view from the
   same camera poses (GPU).
2. **Dense lift (localization):** every keypoint without an SfM point reads its depth from
   its view's depth map, as the LiDAR lift reads LiDAR depth. Keypoints on a depth edge are
   skipped. SfM points are kept where they exist. Before using them, the depth maps are
   checked against the SfM on the keypoints that have both; if the median difference is
   over 3%, the lift is not applied and `lifted-points.h5` stays SfM-only. Expect roughly
   75–90% of keypoints lifted instead of ~40%, so more 2D–3D matches per query.
3. **Fusion:** the depth maps are fused into one coloured cloud. People, the lens edges and
   the static mask are left out, using the same masks as the SfM features.
4. **Cleaning:** points farther than 15 m from every camera position are dropped (glass,
   windows, stray points). Then a 1 cm voxel grid, then statistical outlier removal.

**The map format is unchanged.** Same files, same names, same schemas:

- `keyframes/lifted-points.h5` keeps `kp_idx, xyz, depth, px_offset, reproj_err` per keyframe,
  just with more keypoints in it.
- `cloud/all_raw_points.pcd` is the dense cloud (x y z rgb, as before). The downsampled cloud,
  `topdown_xy.npy`, `vps_map.h5` and `export/` are built from these as usual.

Two extra files are left beside them: `cloud/dense_points.pcd` (the same dense cloud) and
`cloud/sparse_points.pcd` (the SfM cloud). Your hloc system needs no change.

The sparse cloud is also cleaned on this branch: `build_keyframes.py` drops SfM points
farther than 15 m from the path (`--cloud-max-range`). That affects the cloud only, not the
lifted 3D points.

**Setup on the GPU machine** (Linux, NVIDIA driver, CUDA 12):

```bash
git clone https://github.com/bhyeanhasan/insta360.git && cd insta360
git checkout dense-cloud && cd insta360_mapper
python3.12 -m venv .venv && source .venv/bin/activate
./setup_env.sh          # on Linux with nvidia-smi it installs pycolmap-cuda12 (GPU stereo)
                        # last line must say: pycolmap cuda (dense cloud): True
```

**Run:**

```bash
python build_map.py --id office_new                 # full pipeline incl. dense (SuperPoint etc. also use the GPU)
python build_map.py --id office_new --no-dense      # as on master
python build_map.py --id office_new --dense-args "--max-range 20 --voxel 0.02"
```

To reuse a map already built elsewhere (skips the 4-hour reconstruction), copy
`input/<id>/` (the recording must be there), `output/maps/<id>/` and `output/work/<id>/`
from that machine. The run then only re-checks the reconstruction, rebuilds the keyframes
(about a minute) and goes on to `dense`. The depth maps are cached in `output/work/<id>/dense/`, so re-runs only redo
lift, fusion and cleaning (`--dense-args --redo-mvs` recomputes them; a changed SfM, e.g.
`--camera-height`, recomputes them automatically).

Using a COLMAP binary instead of pycolmap-cuda12 (it must be built with CUDA, version 3.12 or newer):
`--colmap /path/to/colmap`, or Docker:
`--colmap "docker run --gpus all -v $PWD:$PWD -w $PWD colmap/colmap:latest colmap"`.

| `dense.py` option | default | |
|---|---|---|
| `--max-image-size` | 1280 | depth map resolution (the views are 1280×1024) |
| `--src-images` | 20 | source views per depth map |
| `--min-views` | 3 | a fused point must be seen by this many views |
| `--max-range` | 15 | m from the nearest camera position |
| `--voxel` | 0.01 | m; 0 keeps every fused point |
| `--cache-gb` | 16 | RAM for depth maps during fusion |
| `--gpu` | -1 | GPU index(es), -1 = all |
| `--keep-sparse-cloud` | off | write `dense_points.pcd` only; the map cloud stays sparse |
| `--no-lift` | off | do not add depth-map 3D to keypoints (`lifted-points.h5` as on master) |
| `--lift-edge-tol` | 0.015 | a keypoint's 3×3 depth neighbourhood must agree within 1.5% |
| `--lift-check-tol` | 0.03 | depth maps vs SfM: max median difference to accept the lift |

**Rough cost** for 275 instants (1,650 views): depth maps 1–2 h on one recent GPU, fusion
10–30 min on the CPU, 10–20 GB of disk in `output/work/<id>/dense/`. `vps_map.h5` roughly
doubles in size (more lifted keypoints). To get more
points *from the same SfM*, also try `--sfm-step 10` (twice as many instants; about twice
the time everywhere).

## Options

| option | default | when |
|---|---|---|
| `--label "Site, floor 1"` | the id | human-readable name in the app |
| `--t-start S --t-end S` | whole recording | quick test on a slice |
| `--sfm-step N` | 20 (1.5 Hz at 30 fps) | 15 for slow/twisty walks, 30 for long fast corridors |
| `--mask-hsv '[[0,8],[170,180],110,50]'` | off | a red jacket/helmet keeps appearing in view |
| `--local-conf superpoint_aachen` | superpoint_max | ~2.5× faster on CPU, slightly weaker |
| `--no-loops` | loops on | quick look only: drifts ~2.5× more |
| `--cam-topics A B --imu-topic C` | `/cam0/image_raw/compressed /cam1/... /imu/data_raw` | other topic names (ROS bags only) |
| `--gt-frame cam0\|imu` | cam0 | what the optional `*.tum` describes |

## Steps (`pipeline/insta360/`, details in its README)

| step | | |
|---|---|---|
| create | `new_insta_map.py` | `output/maps/<id>/` + manifest, calibration copied in |
| extract | `extract_insv.py` / `extract_frames.py` | lens JPEGs + IMU (+ automatic calibration for .insv) from the recording |
| views | `make_views.py` | 2 lenses × 3 upright 90° pinhole views (1280×1024), ignore-masks |
| reconstruct | `reconstruct.py` | SuperPoint + NetVLAD, then LightGlue, rig SfM (pycolmap), **IMU metric scale + gravity**, loop-closure pairs, SfM again, IMU again |
| keyframes | `build_keyframes.py` | keyframes, poses.json, features, triangulated `lifted-points.h5`, cloud |
| dense (GPU; `--no-dense` skips) | `dense.py` | PatchMatch depth maps + fusion + cleaning → `cloud/dense_points.pcd`, becomes the map cloud |
| cloud · coverage · package · export | `pipeline/mapping/`, `pipeline/server/` | copies of LiDAR-HLoc's own `new_map.py --restage`, `keyframe_coverage_qc.py`, `package_database.py`, `export_map.py`, so the output is exactly the format that repo expects |
| eval (if a `*.tum` is in the input) | `eval_against_gt.py` | ATE, scale error, held-out frames localized with LiDAR-HLoc's `localize.py` |

## People in view

Handheld 360 recordings always contain the person holding the camera, and often
passers-by. `make_views.py` runs a person-segmentation model (PP-HumanSeg,
`models/`, Apache-2.0, via onnxruntime) on every view; keypoints on people are
dropped before matching, so people never become part of the map.
`--no-people-mask` (passed through `make_views.py`) turns it off.

## Checks to read in the output

- **`IMU |g|`**: the scale fit does not force gravity to 9.81, so getting
  ≈9.81 back confirms calibration, timing and reconstruction. Off by more than
  0.3 m/s², the run stops.
- **`N/M frames`**: under 90 %, or "broke into K pieces", means part of the walk
  is not in the map. Re-record that part, or lower `--sfm-step`.
- **`lifted X%`**: under 15 % and localization will be weak.

## Recording a place

Mount the camera high with the lenses horizontal. Hold still ~5 s at the
start, walk at normal pace, turn slowly, **close loops** (come back through
places you've been), walk corridors both ways, and keep it lit.

## Runtime

GPU: features and matching take minutes; the two SfM passes are CPU, ~25 min
each for a 2-minute walk. CPU-only: add ~1–2 h for features + NetVLAD.

## Keeping in sync with LiDAR-HLoc

`pipeline/mapdb.py` (output paths adapted to `output/`),
`pipeline/mapping/{new_map,keyframe_coverage_qc,package_database}.py`,
`pipeline/server/export_map.py`, `pipeline/nav/{build_nav_graph,levels,route_steps}.py`
and `pipeline/localization/localize.py` are **copies** from LiDAR-HLoc-main
(taken 2026-11-23). If that repo changes the map format, copy them again.
