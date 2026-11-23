#!/usr/bin/env python3
"""Export a georeferenced top-down map for the phone app.

The app needs a picture to draw on plus a way to turn world metres into image
pixels. The map's cloud/topdown.png CANNOT be used for that -- it is a matplotlib
figure with axes, a colorbar and padding, so the data area is not the whole
image. This writes a BORDERLESS render whose pixels map linearly to the world:

    px = (x - x_min) / metres_per_pixel
    py = (y_max - y) / metres_per_pixel        # y flips: world y-up, image y-down

Output (maps/<id>/export/):
    map.png        borderless top-down, transparent background
    map_L<i>.png   MULTI-FLOOR maps only: one per floor (see below)
    map_meta.json  extent + pixel size + m/px + POIs + the walkable path, plus
                   `manual_paths` -- the hand-drawn links from mark_paths.py, kept
                   separate so `walkable_path` still means "where the rig walked" --
                   and `levels` / `stairs` (below); each POI and drawn path says
                   its `level`

FLOORS. map.png draws the whole cloud from above, and on a multi-floor map that
stacks every floor into one picture -- USA_LARGE_MAP's Lower corridors run
straight through its Ground floor rooms. So each floor also gets its own image,
map_L<i>.png, drawn from that floor's slice of the cloud (walls and furniture,
nav/levels.floor_backdrops). Every image shares ONE extent and size, so the
px<->world transform above is the same for all of them: switching floors swaps
the picture and nothing else. map.png stays as it was for clients that do not
read `levels`.

    "levels": [{"index": 0, "name": "Lower level", "z_median": -6.5,
                "image": "map_L0.png",            # map.png on a one-floor map
                "walkable_segments": [[[x,y], ...], ...]}, ...]   # lowest first
    "stairs": [{"from_level": 1, "to_level": 0, "points": [[x,y,z], ...]}]

`walkable_segments` is that floor's walk as polylines (it leaves and re-enters a
floor at the stairs, so it is not one line); `walkable_path` stays the whole walk.

SITES (pipeline/stitch/) have one walk PER MEMBER map. `walkable_paths` lists
them as separate polylines, one per walk -- draw that. `walkable_path` keeps its
type for old clients and is those walks concatenated, so between one member's
last point and the next member's first it draws a line nobody walked. On a plain
map `walkable_paths` is just [walkable_path].
`level` on a POI is null only on a multi-floor map whose POIs were never stamped
(nav/levels.py --pois --write). A one-floor map exports exactly as before, plus a
one-entry `levels` and an empty `stairs`.

The extent is cropped to the walked area (+ MARGIN_M) rather than the full cloud,
which drops far-away outlier points and keeps the image small and relevant.

    cd /home/rukon/Desktop/vidilabs/seekrP2P/lidar_data_visualize/hloc_v3
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/server/export_map.py --map <id>
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/server/export_map.py --all   # every map
"""
# ============================== CONFIG ======================================
METRES_PER_PIXEL = 0.05    # 5 cm/px; raise to 0.08-0.10 for a smaller file
MARGIN_M = 12.0            # padding around the walked area
POINT_SIZE = 0.5
POINT_COLOR = '#888888'    # mid grey: legible on both light and dark app themes
PATH_SPACING_M = 0.5       # walkable-path polyline resampling
# ===========================================================================

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from nav.build_nav_graph import resample, load_manual_paths
from nav.levels import Floors, floor_backdrops


def compute_extent(traj_xyz, mpp, margin):
    """World extent snapped so it is an exact whole number of pixels."""
    x_min = float(traj_xyz[:, 0].min()) - margin
    y_min = float(traj_xyz[:, 1].min()) - margin
    x_max = float(traj_xyz[:, 0].max()) + margin
    y_max = float(traj_xyz[:, 1].max()) + margin
    width_px = int(round((x_max - x_min) / mpp))
    height_px = int(round((y_max - y_min) / mpp))
    # re-derive max from the pixel count so px<->world has no rounding drift
    x_max = x_min + width_px * mpp
    y_max = y_min + height_px * mpp
    return (x_min, y_min, x_max, y_max), width_px, height_px


def world_to_pixel(x, y, meta):
    """The exact transform the app must implement (kept here to self-test it)."""
    return ((x - meta['x_min']) / meta['metres_per_pixel'],
            (meta['y_max'] - y) / meta['metres_per_pixel'])


def render(cloud_xy, extent, width_px, height_px, out_png):
    x_min, y_min, x_max, y_max = extent
    keep = ((cloud_xy[:, 0] >= x_min) & (cloud_xy[:, 0] <= x_max) &
            (cloud_xy[:, 1] >= y_min) & (cloud_xy[:, 1] <= y_max))
    pts = cloud_xy[keep]

    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])          # axes fills the figure exactly
    ax.set_axis_off()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)                 # y_max at the TOP -> matches the py flip
    ax.scatter(pts[:, 0], pts[:, 1], s=POINT_SIZE, c=POINT_COLOR, linewidths=0)
    fig.savefig(out_png, dpi=dpi, transparent=True, pad_inches=0)
    plt.close(fig)
    return len(pts)


def _path_level(floors, pts):
    """The floor a drawn path is on: the floor most of its points sit on."""
    lv = np.atleast_1d(floors.level_of(np.asarray(pts, float)))
    lv = lv[lv >= 0]
    return int(np.bincount(lv).argmax()) if len(lv) else None


def export(m):
    """Write one map's export/{map.png,map_meta.json}. Returns the meta dict."""
    out = m.export_dir
    out.mkdir(parents=True, exist_ok=True)

    cloud_xy = np.load(m.topdown_xy)
    walks = m.walks()                     # one per member on a site
    traj_xyz = np.vstack(walks)
    pois = json.loads(Path(m.pois).read_text())['points'] if Path(m.pois).exists() else []
    facilities = set(m.facilities)
    floors = Floors(walks, m.levels)

    extent, width_px, height_px = compute_extent(traj_xyz, METRES_PER_PIXEL, MARGIN_M)
    x_min, y_min, x_max, y_max = extent
    n_pts = render(cloud_xy, extent, width_px, height_px, out / 'map.png')

    # one image per floor, same extent and size -> the same px<->world transform
    levels = []
    backdrops = floor_backdrops(m, floors) if floors.multi else {}
    for lv in (floors.levels or [{'index': 0, 'z_median': float(np.median(traj_xyz[:, 2]))}]):
        i = lv['index']
        image = 'map.png'
        if floors.multi:
            image = f'map_L{i}.png'
            n = render(np.load(backdrops[i]), extent, width_px, height_px, out / image)
            print(f'floor    : {floors.label(i)} -> {image} ({n} cloud points)')
        levels.append({
            'index': i, 'name': m.level_name(i), 'z_median': lv['z_median'],
            'image': image,
            'walkable_segments': [[[round(float(x), 2), round(float(y), 2)] for x, y in seg[:, :2]]
                                  for seg in floors.segments(i, spacing=PATH_SPACING_M)],
        })
    stairs = [{'from_level': st['from_level'], 'to_level': st['to_level'],
               'points': [[round(float(v), 2) for v in q] for q in st['points']]}
              for st in floors.stairs()]

    paths = [resample(w, PATH_SPACING_M) for w in walks]
    path = np.vstack(paths)
    # the hand-drawn links stay a SEPARATE field: walkable_path keeps meaning
    # "where the rig actually walked", which is what the app already draws
    drawn = load_manual_paths(m.manual_paths)
    meta = {
        'map_id': m.id,
        'label': m.label,
        'updated': datetime.now().isoformat(timespec='seconds'),
        'world_frame': m.world_frame,
        'image': 'map.png',
        'width_px': width_px, 'height_px': height_px,
        'metres_per_pixel': METRES_PER_PIXEL,
        'x_min': round(x_min, 4), 'y_min': round(y_min, 4),
        'x_max': round(x_max, 4), 'y_max': round(y_max, 4),
        'transform_note': 'px=(x-x_min)/mpp ; py=(y_max-y)/mpp  (world y-up, image y-down)',
        # `kind` matches the websocket POI objects, so the app tags a pin the same
        # way whether it came from here or from get_pois/get_facilities. Repeated
        # names are kept as repeated entries -- a facility is marked once per
        # actual toilet, and the app draws all of them.
        'pois': [{'name': p['name'], 'x': p['x'], 'y': p['y'], 'z': p['z'],
                  'kind': 'facility' if p['name'] in facilities else 'destination',
                  'level': m.poi_level(p), 'level_name': m.level_name(m.poi_level(p))}
                 for p in pois],
        'levels': levels,
        'stairs': stairs,
        'walkable_path': [[round(float(x), 2), round(float(y), 2)] for x, y in path[:, :2]],
        'walkable_paths': [[[round(float(x), 2), round(float(y), 2)] for x, y in w[:, :2]]
                           for w in paths],
        'manual_paths': [{'name': name,
                          'level': _path_level(floors, pts),
                          'points': [[round(float(x), 2), round(float(y), 2)]
                                     for x, y in pts[:, :2]]}
                         for name, pts in drawn],
    }
    (out / 'map_meta.json').write_text(json.dumps(meta, indent=1))

    png_kb = (out / 'map.png').stat().st_size / 1024
    json_kb = (out / 'map_meta.json').stat().st_size / 1024
    print(f'map      : {m.id} ({m.label})')
    print(f'extent   : x [{x_min:.1f}, {x_max:.1f}]  y [{y_min:.1f}, {y_max:.1f}] m')
    print(f'image    : {width_px} x {height_px} px @ {METRES_PER_PIXEL} m/px '
          f'({n_pts} cloud points drawn)')
    print(f'path     : {len(path)} points   POIs: {len(pois)}   '
          f'hand-drawn links: {len(drawn)}')
    print(f'-> {out}/map.png       ({png_kb:.0f} KB)')
    print(f'-> {out}/map_meta.json ({json_kb:.0f} KB)')

    # self-test the transform: every POI must land inside the image
    for p in meta['pois']:
        px, py = world_to_pixel(p['x'], p['y'], meta)
        inside = 0 <= px <= width_px and 0 <= py <= height_px
        print(f"  {p['name']:10s} world({p['x']:7.1f},{p['y']:6.1f}) -> px({px:7.1f},{py:6.1f})"
              f"  {'ok' if inside else 'OUT OF BOUNDS'}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--all', action='store_true',
                    help='export every map under maps/ (what the server needs '
                         'before it can serve them all)')
    args = ap.parse_args()

    maps = mapdb.list_maps() if args.all else [mapdb.load(args.map)]
    if not maps:
        raise SystemExit(f'no maps under {mapdb.MAPS_ROOT}/')
    for i, m in enumerate(maps):
        if i:
            print()
        if not m.topdown_xy.exists():
            print(f'skip {m.id}: no {m.topdown_xy} -- stage the cloud first '
                  f'(new_map.py --restage)')
            continue
        export(m)


if __name__ == '__main__':
    main()
