#!/usr/bin/env python3
"""Which floors (levels) the mapping walk visited, from the trajectory alone.

A map used to be "single floor" by declaration: every manifest said so, and the
nav graph and the POI tools read z as "the floor height here". USA_LARGE_MAP is
two levels 6.9 m apart joined by one switchback stair, and nothing noticed --
the graph linked the floors straight through the slab and routed through it.

Why not just cluster z: the SLAM z DRIFTS. airport_v2 is one floor with 12 m of
z across it, and airport_5_9 sinks 18 m over 300 m of walking and climbs back --
a z histogram calls both multi-storey. Measured on every map we have:

    same floor, two passes over one spot : |dz| <= 1.3 m   (drift)
    two floors (USA_LARGE_MAP)           : |dz| >= 6.2 m
    most z change in any 10 m of walking : <= 1.3 m single-floor, 4.1 m on the stairs

So a level change is found by its SHAPE, not its height: a steep run (stairs,
escalator, lift -- far steeper than drift or any walkable ramp) that nets at
least MIN_STOREY_DZ_M. Cut the walk at those runs, connect what is left by xy
proximity (only across less than a storey of dz), and each large connected piece
is one level. A steep run that nets less than a storey (a few steps inside one
floor) is bridged back instead of splitting the floor.

Levels are numbered from the LOWEST (0) upward. That is an index into this map's
walk, not a building floor name. The names a user hears ("Ground floor") live in
map.json's "levels" list and are matched back by height -- see match_names.

`Floors` is the same split for the tools that turn a 2-D click into a 3-D point
(mark_points.py, mark_paths.py): a click only fixes x,y, and z used to come from
the nearest walked sample in xy -- on two stacked floors, a coin toss. With a
floor selected, z comes from THAT floor's walk.

    cd /home/rukon/Desktop/vidilabs/seekrP2P/lidar_data_visualize/hloc_v3
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/nav/levels.py --map <id>
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/nav/levels.py --map <id> --pois
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/nav/levels.py --map <id> --pois --write
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/nav/levels.py --map <id> --set 'staircase=Ground floor'

--pois reports the floor every POI and drawn path is on, and flags the ones in
xy reach of two floors' walks -- their z was read off the walk by xy before the
tools knew about floors, so check them. --write stores the floor as "level" in
pois.json / manual_paths.json. --set NAME=FLOOR (NAME#k for the k-th of several)
moves a POI onto FLOOR (a name from map.json, or an index) and re-reads its z off
that floor's walk; it implies --write.
"""
import argparse
import json
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb

SPACING_M = 0.5          # node spacing, same as the nav graph
GRADE_WIN_M = 3.0        # horizontal walk the local grade is measured over
STEEP_GRADE = 0.3        # steeper than this = stairs / escalator / lift. Drift peaks
                         # ~0.1 and an accessible ramp is 1:12 (0.083); stairs ~0.5+
MIN_STOREY_DZ_M = 2.0    # a level change nets at least this; drift between two passes
                         # over one spot tops out ~1.3 m, the shortest storey ~2.5 m
STAIR_LINK_DZ_M = 0.5    # a proximity link touching a stair node: only this much dz.
                         # Two passes down the same flight are at the same height; a
                         # switchback's two flights are 1 m apart in xy and ~1 m in z,
                         # with a handrail between them
LINK_RADIUS_M = 1.0      # proximity links, as in build_nav_graph
MIN_LEVEL_M = 20.0       # a flat piece shorter than this is a landing, not a level

# the floor under the walk -- the trajectory is the SCANNER, ~1.4 m up, not the floor
FLOOR_SEARCH_M = 3.0     # look this far below the walk for the floor
FLOOR_BIN_M = 0.05       # the floor = the densest layer this thick below the walk
FLOOR_NEAR_M = 0.4       # ...among cloud points this close (xy) to the walk
RIG_HEIGHT_M = 1.4       # fallback scanner-above-floor when the cloud shows no floor
                         # under the walk (measured 1.38-1.53 m, S1 and S2)
RIG_HEIGHT_RANGE_M = (0.5, 2.5)   # a measurement outside this is not the floor

# per-floor top-down backdrop: cloud points this high above THAT floor -- walls and
# furniture, no floor slab (it smears the walk into a blob) and no ceiling or the
# floor above/below. Same band mark_paths.py calls obstacles.
BACKDROP_BAND_M = (0.35, 2.0)
BACKDROP_MAX_PTS = 600_000   # per floor, as new_map.py caps topdown_xy.npy
STAIRS_MERGE_M = 3.0         # two passes over one staircase: centroids this close
FLOOR_COLORS = ['tab:blue', 'tab:red', 'tab:purple', 'tab:brown', 'tab:olive']
_BACKDROP_LOCK = threading.Lock()


def steep_mask(nodes, grade_win=GRADE_WIN_M, steep_grade=STEEP_GRADE, spacing=SPACING_M):
    """(M,) bool: node sits on a steep run -- net |dz| over +-grade_win/2 of
    HORIZONTAL walk around it, divided by that walk, exceeds steep_grade.

    `nodes` must be a path in walk order (a resampled trajectory, or a route's
    waypoints) -- the window runs along it.
    """
    nodes = np.asarray(nodes, float)
    M = len(nodes)
    if M < 2:
        return np.zeros(M, bool)
    h = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1))])
    lo = np.clip(np.searchsorted(h, h - grade_win / 2), 0, M - 1)
    hi = np.clip(np.searchsorted(h, h + grade_win / 2, side='right') - 1, 0, M - 1)
    run = np.maximum(h[hi] - h[lo], spacing / 2)       # a lift has ~0 run: floor it
    return np.abs(nodes[hi, 2] - nodes[lo, 2]) / run > steep_grade


def walk_ids(n, breaks=()):
    """(n,) which walk each node of a concatenation belongs to; `breaks` are the
    indices where a new walk starts (a site has one walk per member map)."""
    seg = np.zeros(n, int)
    for b in breaks:
        seg[int(b):] += 1
    return seg


def classify(nodes, spacing=SPACING_M, grade_win=GRADE_WIN_M, steep_grade=STEEP_GRADE,
             min_storey_dz=MIN_STOREY_DZ_M, link_radius=LINK_RADIUS_M,
             min_level_m=MIN_LEVEL_M, breaks=()):
    """Split already-resampled walk(s) (M,3) into levels.

    `breaks`: start indices of the 2nd, 3rd, ... walk when `nodes` concatenates
    several (a site). Steepness, the walk's own links and the stair bridges are
    then taken per walk -- the last node of one walk and the first of the next
    are not a step anybody took -- while separate passes still link across walks
    by proximity, which is exactly how two members' floors become one level.

    Returns dict:
      levels : [{index, z_median, z_p5, z_p95, walked_m, n_nodes}], lowest first
      label  : (M,) level index per node, -1 = stairs / landing / too small
      steep  : (M,) bool, node is on a steep run
    """
    nodes = np.asarray(nodes, float)
    M = len(nodes)
    z = nodes[:, 2]
    seg = walk_ids(M, breaks)
    steep = np.zeros(M, bool)
    runs = []
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        steep[idx] = steep_mask(nodes[idx], grade_win, steep_grade, spacing)
        runs += [(idx[0] + a, idx[0] + b) for a, b in runs_of(steep[idx])]

    rows, cols = [], []
    # the walk itself, except across a steep node or into the next walk
    i = np.flatnonzero(~steep[:-1] & ~steep[1:] & (seg[:-1] == seg[1:]))
    rows += list(i); cols += list(i + 1)
    # separate passes, but never across a storey's worth of dz
    pairs = cKDTree(nodes[:, :2]).query_pairs(link_radius, output_type='ndarray')
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        k = ~steep[a] & ~steep[b] & (np.abs(z[a] - z[b]) < min_storey_dz)
        rows += list(a[k]); cols += list(b[k])
    # a steep run that nets less than a storey is steps within a floor: bridge it
    for s, e in runs:
        if (s - 1 >= 0 and e + 1 < M and seg[s - 1] == seg[e + 1]
                and abs(z[e + 1] - z[s - 1]) < min_storey_dz):
            rows.append(s - 1); cols.append(e + 1)

    adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(M, M))
    _, comp = connected_components(adj, directed=False)
    comp[steep] = -1

    pieces = []
    for c in np.unique(comp[comp >= 0]):
        idx = np.flatnonzero(comp == c)
        if len(idx) * spacing >= min_level_m:
            pieces.append(idx)
    pieces.sort(key=lambda idx: np.median(z[idx]))

    label = np.full(M, -1, int)
    levels = []
    for n, idx in enumerate(pieces):
        label[idx] = n
        zz = z[idx]
        levels.append({'index': n,
                       'z_median': round(float(np.median(zz)), 3),
                       'z_p5': round(float(np.percentile(zz, 5)), 3),
                       'z_p95': round(float(np.percentile(zz, 95)), 3),
                       'walked_m': round(len(idx) * spacing, 1),
                       'n_nodes': int(len(idx))})
    return {'levels': levels, 'label': label, 'steep': steep}


def as_walks(traj_xyz):
    """A raw (N,3) trajectory, or a list of them (VpsMap.walks()) -> list of walks."""
    if isinstance(traj_xyz, (list, tuple)):
        return [np.asarray(w, float) for w in traj_xyz]
    return [np.asarray(traj_xyz, float)]


def detect_levels(traj_xyz, spacing=SPACING_M, **kw):
    """classify() on a raw TUM xyz trajectory -- or a list of them, one per walk
    (m.walks()). Adds `nodes`, the resampled walk(s) the labels refer to, and
    `breaks`, where each walk after the first starts in `nodes`."""
    # imported here: build_nav_graph imports this module for its constants
    from nav.build_nav_graph import resample
    parts = [resample(w, spacing) for w in as_walks(traj_xyz)]
    nodes = np.vstack(parts)
    breaks = np.cumsum([len(p) for p in parts])[:-1]
    return {**classify(nodes, spacing, breaks=breaks, **kw), 'nodes': nodes,
            'breaks': breaks}


def runs_of(mask):
    """[(start, end), ...] inclusive index ranges where mask is True."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def describe(levels):
    """'single floor' or 'N levels (z ~ a / b m)' -- the phrase map.json carries."""
    if len(levels) <= 1:
        return 'single floor'
    zs = ' / '.join(f'{lv["z_median"]:+.1f}' for lv in levels)
    return f'{len(levels)} levels (walked z ~ {zs} m)'


def manifest_levels(levels, existing=None):
    """The "levels" list for map.json: detected heights + names a human sets.

    Names from `existing` (the manifest's current list) are kept for whichever
    level they match by height, so re-running a build never wipes them.
    """
    names = match_names(levels, existing)
    return [{'index': lv['index'], 'name': names.get(lv['index']),
             'z_median': lv['z_median']} for lv in levels]


def match_names(levels, manifest):
    """{level index: name} for the detected `levels`, from map.json's list.

    Matched by HEIGHT, not by index: an index is only "n-th from the bottom of
    this walk", and a rebuild that walks one more floor shifts every index
    above it. A manifest entry claims the detected level nearest its z_median,
    and only within half a storey. Unnamed levels are simply absent.
    """
    out = {}
    for entry in manifest or []:
        if not entry.get('name') or entry.get('z_median') is None or not levels:
            continue
        best = min(levels, key=lambda lv: abs(lv['z_median'] - entry['z_median']))
        if abs(best['z_median'] - entry['z_median']) < MIN_STOREY_DZ_M / 2:
            out[best['index']] = entry['name']
    return out


class Floors:
    """A map's walk split by floor, for tools that turn a 2-D click into a point.

    Every RAW trajectory sample is labelled with the floor of the resampled walk
    node nearest it in 3-D; lookups are then restricted to one floor. On a
    one-floor map every sample (stairs included) is floor 0, so `lookup` is
    exactly the nearest-walked-sample rule the tools always used.
    """

    def __init__(self, traj_xyz, manifest_levels=None):
        # one walk (a plain map's trajectory) or several (a site's m.walks()):
        # samples are labelled from the walks together, but every polyline this
        # class hands out stays inside one walk
        walks = as_walks(traj_xyz)
        traj_xyz = np.vstack(walks)
        wid = np.concatenate([np.full(len(w), k) for k, w in enumerate(walks)])
        res = detect_levels(walks)
        self.levels = res['levels']
        self.names = match_names(self.levels, manifest_levels)
        self.multi = len(self.levels) > 1
        if self.multi:
            _, j = cKDTree(res['nodes']).query(traj_xyz)
            lab = res['label'][j]                  # -1 = on the stairs / a landing
        else:
            lab = np.zeros(len(traj_xyz), int)
        self.traj, self.sample_level = traj_xyz, lab
        self.nodes, self.node_label = res['nodes'], res['label']
        self.node_walk = walk_ids(len(self.nodes), res['breaks'])
        self._by, self._wid = {}, {}
        for i in (range(len(self.levels)) if self.multi else [0]):
            pts = traj_xyz[lab == i]
            self._by[i] = (pts, cKDTree(pts[:, :2]))
            self._wid[i] = wid[lab == i]
        on_floor = lab >= 0
        self._tree3, self._lab3 = cKDTree(traj_xyz[on_floor]), lab[on_floor]

    @property
    def order(self):
        """Floor indices highest first, like a building directory."""
        return sorted(self._by, reverse=True)

    def label(self, i):
        """What a person calls floor i: its map.json name, else its height."""
        if i is None or i < 0:
            return 'stairs'
        if i in self.names:
            return self.names[i]
        if not self.multi:
            return 'single floor'
        return f'level {i} (z {self.levels[i]["z_median"]:+.1f})'

    def walk(self, i):
        """(N,3) raw trajectory samples on floor i."""
        return self._by[i][0]

    def lookup(self, xy, level=0):
        """(z, xy distance) of floor `level`'s walked sample nearest xy."""
        pts, tree = self._by[level]
        d, k = tree.query(np.asarray(xy, float)[:2])
        return float(pts[k, 2]), float(d)

    def level_of(self, xyz):
        """Floor of saved 3-D point(s): the floor of the walked sample nearest in 3-D."""
        xyz = np.asarray(xyz, float)
        if not self.multi:
            return np.zeros(len(xyz), int) if xyz.ndim > 1 else 0
        _, k = self._tree3.query(xyz)
        return self._lab3[k] if xyz.ndim > 1 else int(self._lab3[k])

    def segments(self, i, max_step=3.0, spacing=SPACING_M):
        """Floor i's walk as polylines [(M,3), ...]: its samples in time order, cut
        wherever the walk left the floor and came back somewhere else, and
        wherever one walk ends and the next begins."""
        from nav.build_nav_graph import resample
        w, wid = self.walk(i), self._wid[i]
        if len(w) < 2:
            return []
        cut = np.flatnonzero((np.linalg.norm(np.diff(w[:, :2], axis=0), axis=1) > max_step)
                             | (np.diff(wid) != 0)) + 1
        return [resample(run, spacing) for run in np.split(w, cut) if len(run) >= 2]

    def stairs(self):
        """Every staircase the walk used: [{from_level, to_level, points (M,3)}].

        One entry per staircase, not per pass -- walking down and back up the same
        stairs is two spans of the walk and one thing on a map. Empty on a
        one-floor map.
        """
        if not self.multi:
            return []
        from nav.route_steps import stair_spans   # imports this module at load
        lab, out = self.node_label, []
        spans = []
        for k in np.unique(self.node_walk):        # a staircase is inside ONE walk
            idx = np.flatnonzero(self.node_walk == k)
            spans += [(idx[0] + a, idx[0] + b) for a, b in stair_spans(self.nodes[idx])]
        for a, b in spans:
            pts = self.nodes[a:b + 1]
            ends = sorted({int(lab[a]), int(lab[b])})
            c = pts[:, :2].mean(axis=0)
            if any(o['ends'] == ends and np.linalg.norm(o['c'] - c) < STAIRS_MERGE_M
                   for o in out):
                continue
            out.append({'ends': ends, 'c': c, 'from_level': int(lab[a]),
                        'to_level': int(lab[b]), 'points': pts})
        return [{k: v for k, v in o.items() if k not in ('ends', 'c')} for o in out]

    def near(self, xy, radius):
        """Floors whose walk comes within `radius` of xy -- more than one means a
        point with no height there could be on either."""
        xy = np.asarray(xy, float)[:2]
        return [i for i, (_, tree) in self._by.items() if tree.query(xy)[0] <= radius]


def floor_below_walk(pts, traj_xyz):
    """(metres the floor sits below the walked trajectory, measured?) -- the rig height.

    The densest FLOOR_BIN_M layer of cloud points within FLOOR_NEAR_M (xy) of the
    walk and up to FLOOR_SEARCH_M below it: right under the scanner the floor is
    the one big horizontal surface. Falls back to RIG_HEIGHT_M (measured=False)
    when that finds nothing floor-like -- colour-only S1 clouds can lack the
    floor under the rig.
    """
    walk = traj_xyz[::10]
    sub = pts[::4]
    d, k = cKDTree(walk[:, :2]).query(sub[:, :2], distance_upper_bound=FLOOR_NEAR_M,
                                      workers=-1)
    ok = np.isfinite(d)
    h = sub[ok, 2] - walk[k[ok], 2]
    below = h[(h < -RIG_HEIGHT_RANGE_M[0]) & (h > -FLOOR_SEARCH_M)]
    if len(below) < 500:
        return RIG_HEIGHT_M, False
    hist, edges = np.histogram(below, bins=np.arange(-FLOOR_SEARCH_M, 1e-9, FLOOR_BIN_M))
    rig = -(edges[hist.argmax()] + FLOOR_BIN_M / 2)
    lo, hi = RIG_HEIGHT_RANGE_M
    return (float(rig), True) if lo <= rig <= hi else (RIG_HEIGHT_M, False)


def floor_backdrops(m, floors=None, force=False):
    """{level: path} of each floor's top-down backdrop, built if missing or stale.

    A multi-floor map's cloud/topdown_xy.npy stacks every floor into one picture
    (USA_LARGE_MAP: the Lower corridors run through the Ground floor's rooms).
    Each floor gets cloud/topdown_xy_L<i>.npy instead: the BACKDROP_BAND_M slice
    above ITS floor, measured under its own walk (floor_below_walk). Derived data,
    rebuilt when the cloud or the trajectory is newer. On a one-floor map this is
    just {0: topdown_xy.npy}, the whole cloud as it always was.
    """
    floors = floors or Floors(m.walks(), m.levels)
    if not floors.multi:
        return {0: m.topdown_xy}
    out = {i: m.topdown_xy_level(i) for i in floors.order}
    src = max(Path(m.cloud).stat().st_mtime, Path(m.traj).stat().st_mtime)
    with _BACKDROP_LOCK:        # the server can ask from two threads at once
        stale = [i for i, p in out.items()
                 if force or not p.exists() or p.stat().st_mtime < src]
        if stale:
            import open3d as o3d
            pts = np.asarray(o3d.io.read_point_cloud(str(m.cloud)).points)
            lo, hi = BACKDROP_BAND_M
            for i in stale:
                walk = floors.walk(i)
                rig, _ = floor_below_walk(pts, walk)
                _, k = cKDTree(walk[:, :2]).query(pts[:, :2], workers=-1)
                h = pts[:, 2] - (walk[k, 2] - rig)
                xy = pts[(h >= lo) & (h <= hi), :2].astype(np.float32)
                xy = xy[::max(1, len(xy) // BACKDROP_MAX_PTS)]
                np.save(out[i], xy)
                print(f'  backdrop {floors.label(i)}: {len(xy):,} points -> {out[i]}')
    return out


def resolve_floor(floors, spec):
    """A floor given as a map.json name or an index -> its index."""
    for i in floors.order:
        if spec == floors.label(i) or spec == str(i):
            return i
    raise SystemExit(f'no floor {spec!r} -- have: '
                     + ', '.join(f'{floors.label(i)!r} ({i})' for i in floors.order))


def report_pois(m, floors, sets=(), write=False):
    """--pois / --set / --write: which floor each POI and drawn path is on."""
    from nav.build_nav_graph import SNAP_AMBIG_M   # import here: that module imports this one

    todo = {}
    for spec in sets:
        name, _, floor = spec.partition('=')
        name, _, k = name.partition('#')
        todo[(name.strip(), int(k) if k else None)] = resolve_floor(floors, floor.strip())

    if Path(m.pois).exists():
        doc = json.loads(Path(m.pois).read_text())
        seen, used = {}, set()
        print(f'\nPOIs ({m.pois}):')
        for p in doc['points']:
            seen[p['name']] = seen.get(p['name'], 0) + 1
            key = next((k for k in ((p['name'], seen[p['name']]), (p['name'], None))
                        if k in todo), None)
            was = p.get('level')
            if key is not None:                      # move it: z off THAT floor's walk
                used.add(key)
                lvl = todo[key]
                z, d = floors.lookup([p['x'], p['y']], lvl)
                p['z'], p['nearest_traj_dist_m'] = round(z, 4), round(d, 3)
            else:
                lvl = floors.level_of([p['x'], p['y'], p['z']])
            p['level'] = int(lvl)
            both = len(floors.near([p['x'], p['y']], SNAP_AMBIG_M)) > 1
            note = ('  <- MOVED here by --set' if key is not None else
                    '  <- CHECK: two floors walked within '
                    f'{SNAP_AMBIG_M:.0f} m; confirm, or --set "{p["name"]}=<floor>"'
                    if both else '')
            changed = '' if was is None or was == lvl else f'  (was level {was})'
            print(f'  {p["name"]:22s} ({p["x"]:7.2f}, {p["y"]:7.2f}, {p["z"]:+6.2f})  '
                  f'{floors.label(lvl)}{changed}{note}')
        missing = [k for k in todo if k not in used]
        if missing:
            raise SystemExit(f'--set names no POI: {", ".join(n for n, _ in missing)}')
        if write:
            Path(m.pois).write_text(json.dumps(doc, indent=1))
            print(f'-> {m.pois}')
    else:
        print(f'\nno {m.pois}')

    if Path(m.manual_paths).exists():
        doc = json.loads(Path(m.manual_paths).read_text())
        print(f'\ndrawn paths ({m.manual_paths}):')
        for path in doc.get('paths', []):
            lv = floors.level_of(np.asarray(path['points'], float))
            path['level'] = int(np.bincount(lv[lv >= 0]).argmax()) if (lv >= 0).any() else -1
            split = '  <- CHECK: points on more than one floor' if len(set(lv)) > 1 else ''
            print(f'  {path["name"]:22s} {len(path["points"])} pts  '
                  f'{floors.label(path["level"])}{split}')
        if write:
            Path(m.manual_paths).write_text(json.dumps(doc, indent=1))
            print(f'-> {m.manual_paths}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--traj', default=None, help='default <map>/cloud/trajectory.txt')
    ap.add_argument('--pois', action='store_true',
                    help='report the floor of every POI and drawn path')
    ap.add_argument('--write', action='store_true',
                    help='with --pois: store it as "level" in pois.json / manual_paths.json')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=FLOOR',
                    help='put POI NAME (NAME#k: its k-th instance) on FLOOR and re-read '
                         'its z off that floor; implies --pois --write')
    a = ap.parse_args()
    m = mapdb.load(a.map)
    # the map's walk(s) -- a site's members stay separate walks
    traj = m.walks() if a.traj is None else np.loadtxt(a.traj)[:, 1:4]
    res = detect_levels(traj)
    names = match_names(res['levels'], m.levels)
    print(f'map {m.id!r}: {describe(res["levels"])}')
    print(f'  {len(res["nodes"])} nodes, {int(res["steep"].sum())} on steep runs '
          f'(stairs / escalator / lift)')
    for lv in res['levels']:
        print(f'  level {lv["index"]}: z {lv["z_median"]:+.2f} m '
              f'(p5..p95 {lv["z_p5"]:+.2f}..{lv["z_p95"]:+.2f}), {lv["walked_m"]:.0f} m walked'
              f'  name: {names.get(lv["index"], "(unnamed -- set it in map.json)")}')
    if a.pois or a.set or a.write:
        report_pois(m, Floors(traj, m.levels), a.set, write=a.write or bool(a.set))


if __name__ == '__main__':
    main()
