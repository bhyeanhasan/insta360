# pipeline/insta360/ — the Insta360 mapping stages (details)

Run everything with `build_map.py` at the project root; this page is the detail
behind it. The stages replace LiDAR-HLoc's `docker/` (FAST-LIO2) + `mapping/`
front-end and write `maps/<id>/` in exactly that repo's layout and schema.

```
Insta360 bag (2 fisheye + IMU) + Kalibr calibration
  │
  ├─ new_insta_map.py     maps/<id>/ + map.json (sensor=insta360), calibration copied in
  ├─ extract_frames.py    lens JPEGs + IMU out of the bag (rosbags, no ROS)
  ├─ make_views.py        6 upright 90° pinhole views per instant (2 lenses × 3 yaws), masks
  ├─ reconstruct.py       ← replaces FAST-LIO2
  │     SuperPoint+NetVLAD → LightGlue → rig SfM (pycolmap) → IMU scale+gravity
  │     → loop-closure pairs → SfM again → IMU scale+gravity → final
  ├─ build_keyframes.py   ← replaces extract_keyframes + phase2 + lift_keypoints
  │     keyframes/images, poses.json, feats, NetVLAD, lifted-points.h5 (triangulated 3D),
  │     cloud/trajectory.txt, cloud/all_raw_points.pcd
  │
  └─ LiDAR-HLoc's own scripts, unchanged
        (copies in pipeline/mapping, pipeline/server)
        new_map.py --restage · keyframe_coverage_qc.py · package_database.py · export_map.py
```

One command does all of it (resumable; finished stages are skipped on re-run):

```bash
python build_map.py --id <MAP_ID>      # reads input/<MAP_ID>/, writes output/maps/<MAP_ID>/
```

## What the map is, and how it differs from a LiDAR map

| | LiDAR map | Insta360 map |
|---|---|---|
| poses | FAST-LIO2 | rig SfM + IMU scale/gravity, loop-closed |
| keyframes | 1 fisheye → 1 pinhole, every 0.5 m / 10° | 2 fisheyes → 6 pinholes, every `sfm_step` frames (~0.8 m at walking speed) |
| keyframe 3D | LiDAR depth under each keypoint (~90 % of keypoints) | triangulated SfM points (~40 %), track ≥ 3, error ≤ 2 px; `dense-cloud` branch: + depth-map depth under the other keypoints (`dense.py`) |
| cloud | dense LiDAR | sparse SfM points (map.png is grainier); `dense-cloud` branch: dense multi-view stereo |
| world frame | gravity-aligned, metres | gravity-aligned, metres (scale from the IMU) |

`poses.json` keeps every key the LiDAR version has (`t/q_world_cam`,
`t/q_world_odom` = IMU body pose, `pinhole_intrinsics`, …) and adds `sensor`
and `frame_idx` per keyframe. Keyframe names are `kf_<idx>_<sensor>.jpg`.

Measured on Hilti floor_1 2025-05-05 run_1 (165 m, 136 s), scored against the
LiDAR reference only afterwards:

- scale error 0.5 %, trajectory ATE 0.33 m RMSE (0.82 m without the loop pass)
- 196/196 held-out frames localized by `localize.py`; error **relative to the
  map** median 1.7 cm / 0.21°; absolute median 0.24 m (= the map's own drift)

## Inputs

**The bag.** ROS2 (`.db3`/`.mcap` dir) or ROS1 `.bag` with the two lens topics
(`CompressedImage`) and the IMU (`Imu`). Defaults are the Hilti names
(`/cam0/image_raw/compressed`, `/cam1/...`, `/imu/data_raw`); pass
`--cam-topics` / `--imu-topic` to `new_insta_map.py` for others. The lenses must
be frame-synchronous (Insta360 is); `extract_frames.py` checks.

**The calibration — once per camera, not per place.** A Kalibr
`camchain-imucam` yaml with `cam0`, `cam1`, each with intrinsics and
`T_cam_imu` (`kalibr_calibrate_cameras` then `kalibr_calibrate_imu_camera`).
Supported models: `pinhole`+`equidistant` (recommended), `pinhole`+`radtan`,
`eucm`. The map keeps its own copy (`maps/<id>/calibration_kalibr.yaml`).
**Never reuse one camera's calibration for another unit.**

## Stages and the flags worth knowing

Every stage takes `--map <id>`. Parameters live in `map.json["insta360"]`
(defaults in `insta_common.DEFAULTS`); a flag you pass is written back so the
later stages and re-runs agree.

| script | flag | default | why change it |
|---|---|---|---|
| `extract_frames.py` | `--frame-step` | 10 (3 Hz) | |
| | `--t-start/--t-end` | whole bag | smoke test on a slice |
| `make_views.py` | `--sfm-step` | 20 (1.5 Hz) | 15 for slow, twisty walks; 30 for fast long corridors |
| | `--yaws` | -60 0 60 | |
| | `--mask-hsv` | off | `'[[0,8],[170,180],110,50]'` masks red (high-vis jacket/helmet in view) |
| `reconstruct.py` | `--local-conf` | superpoint_max | `superpoint_aachen` is ~2.5× faster on CPU |
| | `--force <stage>` | | redo from `features/pairs/match/sfm1/scale1/loops/sfm2/scale2` |
| | `--no-loops` | | quick look; drifts ~2.5× more |
| | `--accept-gravity` | | continue although the IMU check failed (don't, for a real map) |
| `build_keyframes.py` | `--min-track-len`, `--max-reproj-px` | 3, 2.0 | |
| `eval_against_gt.py` | `--gt`, `--gt-frame cam0\|imu` | | only when a reference trajectory exists |

Intermediate output goes to `output/work/<id>/` (frames, views, sfm, logs, eval),
outside the map. Delete it once the map is good; the map does not need it.

## The checks that matter (read the logs)

- **`|g|` in `reconstruct.py`** — the IMU fit does NOT impose gravity's
  magnitude, so recovering 9.81 is a free end-to-end check of calibration,
  IMU-camera time offset and SfM. Outside 9.81 ± 0.3 the run stops.
- **registered frames** — "largest has N/M rig frames". Under 90 % or "broke
  into K pieces" means part of the walk is NOT in the map (dark stretch,
  blank walls, too fast). Re-record that part, or lower `--sfm-step`.
- **lifted %** in `build_keyframes.py` — under 15 % localization will be weak.
- `keyframe_coverage_qc.py` — gaps in the walk.

## How to record a place

1. Calibrate the camera once (above). Mount it high (pole / helmet) with the
   lenses horizontal; the operator should be below the views as much as possible.
2. Hold still ~5 s at the start.
3. Walk at normal speed, turn slowly. **Close loops**: come back through
   places you've been — that is what the loop pass uses to remove drift.
4. Walk corridors both ways if users will face both ways.
5. Good light; avoid long stretches facing a blank wall.

## Runtime

GPU machine: features + matching are minutes; the two SfM passes are
CPU (pycolmap) — ~25 min each for a 2-minute walk, scaling roughly with walk
length × loop count. CPU-only it works but features/NetVLAD take ~1–2 h.

