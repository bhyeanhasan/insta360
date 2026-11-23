#!/usr/bin/env python3
"""Turn the walked trajectory (+ hand-drawn links) into a routable navigation graph.

The rig already walked most navigable routes in the building, so the trajectory
IS the road network -- and because the rig only ever stood in free space, any two
nearby trajectory samples can be connected without cutting through a wall (the
key reason we route on the trajectory instead of a free-space grid).

Where the rig SKIPPED a real corridor (walking it would have taken too long), the
missing link is drawn by hand with mark_paths.py and merged in here. A drawn path
is not free-space-by-construction like the walk is, so mark_paths.py clearance-
checks it against the cloud and this loader REFUSES any path it flagged.

Graph construction:
  1. resample the trajectory to ~SPACING-m nodes (drops pauses / dense clusters),
     and densify each drawn path to the same spacing,
  2. SEQUENTIAL edges between consecutive nodes OF THE SAME path = the path as
     walked/drawn (skipping any step longer than MAX_STEP_M, i.e. a recording
     gap / jump),
  3. PROXIMITY edges between nodes within LINK_RADIUS_M but far apart along their
     own path -- these merge separate passes / opposite directions / junctions so
     a route can hop between them instead of retracing the whole walk,
  4. JOIN edges tying each drawn path's two ENDPOINTS to the nearest walked node
     within JOIN_RADIUS_M, so a link drawn a little short of the corridor still
     connects instead of forming an island.

FLOORS. "Within 1 m" used to mean within 1 m in xy, and on a multi-floor map
that is a link straight through the slab: USA_LARGE_MAP got 1110 of them between
two levels 6.9 m apart, and every Ground -> Lower route dropped through the
floor instead of taking the stairs. Proximity and join edges now also need less
than a storey of dz (nav/levels.py has the measurements behind the numbers),
stair nodes get a tighter limit still, and the only way between floors is the
stairs the rig actually walked -- the sequential edges. Every node carries its
level (-1 = stairs), and snap() picks the floor from the position's height.

Used as a library by route.py (`build_graph`) and runnable on its own for a QC
look at the graph over the map:

    cd /home/rukon/Desktop/vidilabs/seekrP2P/lidar_data_visualize/hloc_v3
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/nav/build_nav_graph.py --map <id>

Writes <map>/nav/nav_graph.png (nodes + edges over the cloud) for inspection.

Note `build_graph(traj)` alone builds the WALKED graph only. The hand-drawn links
are per-map data, so they have to be passed in (`manual_paths=m.manual_paths`) --
see the note on the signature.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

import mapdb
from nav.levels import MIN_STOREY_DZ_M, STAIR_LINK_DZ_M, as_walks, classify

MAP = None             # QC render only: map id, None -> $VPS_MAP / maps/DEFAULT / the only map

SPACING_M = 0.5        # node spacing along the walked path
LINK_RADIUS_M = 1.0    # connect nodes at least this close...
SEQ_GAP = 3            # ...but only if >this many nodes apart along their own path
MAX_STEP_M = 3.0       # a sequential step longer than this is a gap/jump, not a walk -> no edge
JOIN_RADIUS_M = 3.0    # a drawn path's endpoint joins a walked node up to this far away
SNAP_AMBIG_M = 10.0    # a position with NO height, within this of the walk on two
                       # floors, cannot say which floor it is on -> refused


def resample(traj_xyz, spacing):
    """Keep trajectory samples ~`spacing` m apart; returns kept-sample xyz (M,3)."""
    keep = [0]
    for i in range(1, len(traj_xyz)):
        if np.linalg.norm(traj_xyz[i] - traj_xyz[keep[-1]]) >= spacing:
            keep.append(i)
    return traj_xyz[keep]


def densify(pts, spacing):
    """Resample a polyline to points ~`spacing` m apart along it (endpoints kept).

    The inverse of resample(): a hand-drawn path is a few far-apart clicks, and
    the graph needs nodes at the same density as the walked ones.
    """
    pts = np.asarray(pts, float)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = np.vstack([pts[:1], pts[1:][step > 0]])          # drop repeated clicks
    if len(pts) < 2:
        return pts
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(int(round(s[-1] / spacing)), 1)
    q = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(q, s, pts[:, k]) for k in range(pts.shape[1])])


def load_manual_paths(source, include_blocked=False, verbose=False):
    """Normalize the manual-path input to [(name, pts Nx3), ...].

    `source` may be a path to mark_paths.py's JSON (missing file = no paths),
    None/False to skip, or an already-loaded list of polylines. Paths that
    mark_paths.py flagged as blocked are DROPPED unless include_blocked -- a
    drawn line that clips a counter would send a blind user into it.
    """
    if source is None or source is False:
        return []
    if not isinstance(source, (str, Path)):
        return [(f'path {i}', np.asarray(p, float)) for i, p in enumerate(source)]

    p = Path(source)
    if not p.exists():
        return []
    out = []
    for i, item in enumerate(json.loads(p.read_text()).get('paths', [])):
        name = item.get('name', f'path {i}')
        pts = np.asarray(item['points'], float)
        if len(pts) < 2:
            continue
        clearance = item.get('clearance') or {}
        if not clearance.get('clear', True) and not include_blocked:
            print(f'  !! skipping drawn path "{name}": only '
                  f'{clearance.get("min_clearance_m")} m of clearance at '
                  f'{clearance.get("worst_xy")} -- a body does not fit there')
            continue
        if clearance.get('status') == 'tight':
            print(f'  .. drawn path "{name}" is TIGHT: {clearance.get("min_clearance_m")} m '
                  f'at {clearance.get("worst_xy")}')
        out.append((name, pts))
    if verbose and out:
        print(f'manual paths     : {len(out)} loaded from {p}')
    return out


def build_graph(traj_xyz, spacing=SPACING_M, link_radius=LINK_RADIUS_M,
                seq_gap=SEQ_GAP, max_step=MAX_STEP_M, manual_paths=None,
                join_radius=JOIN_RADIUS_M, include_blocked=False, verbose=False):
    """Build the nav graph from a TUM xyz trajectory plus any hand-drawn links.

    `traj_xyz` is one walk (N,3), or a LIST of walks -- `m.walks()`, which for a
    site is one walk per member map, already moved into the site frame. Each
    walk is its own path: sequential edges never run from the end of one into
    the start of the next. Proximity edges are what join them, wherever two
    members walked the same corridor -- the same rule that already joins two
    passes of one walk, so the overlap between chunks needs nothing special.

    manual_paths defaults to NONE, not to some map's file: hand-drawn links are
    per-map data, and a module-level default would quietly merge the default
    map's corridors into another building's graph. Every caller passes its own
    map's `m.manual_paths` (a missing file is fine -- load_manual_paths returns
    no paths for one).

    Returns dict: nodes (M,3), tree (cKDTree on node xy for snapping),
    csr (MxM symmetric distance-weighted adjacency), kind (0=walked, 1=drawn),
    level (M,) level index per node (-1 = stairs / landing), steep (M,) bool,
    levels (nav/levels.py's list, lowest first), walk_bounds (node ranges of
    the walks, in order), plus edge diagnostics.
    """
    walks = as_walks(traj_xyz)
    parts = [resample(w, spacing) for w in walks]
    walked = np.vstack(parts)
    n_walked = len(walked)
    drawn = [(name, densify(pts, spacing))
             for name, pts in load_manual_paths(manual_paths, include_blocked, verbose)]

    # one contiguous block of nodes per path, so sequential edges never jump
    # between two different paths that happen to be adjacent in the array
    chunks = parts + [pts for _, pts in drawn]
    nodes = np.vstack(chunks)
    M = len(nodes)
    seg_id = np.concatenate([np.full(len(c), i) for i, c in enumerate(chunks)])
    kind = (seg_id >= len(parts)).astype(int)
    bounds = np.cumsum([0] + [len(c) for c in chunks])

    # floors come off the WALK only; a drawn node takes the level of the walked
    # node nearest it in 3-D (its z was read off the walk by mark_paths.py)
    lv = classify(walked, spacing, breaks=bounds[1:len(parts)])
    levels = lv['levels']
    level = np.full(M, -1, int)
    steep = np.zeros(M, bool)
    level[:n_walked], steep[:n_walked] = lv['label'], lv['steep']
    tree3 = cKDTree(nodes)
    if M > n_walked:
        _, j = cKDTree(walked).query(nodes[n_walked:])
        level[n_walked:] = lv['label'][j]

    rows, cols, wts = [], [], []

    # sequential edges (each path as walked / as drawn)
    n_gap = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        d = np.linalg.norm(np.diff(nodes[a:b], axis=0), axis=1)
        for i, di in enumerate(d, start=a):
            if di <= max_step:
                rows.append(i); cols.append(i + 1); wts.append(di)
            else:
                n_gap += 1
    n_seq = (M - len(chunks)) - n_gap

    # proximity edges (merge separate passes / junctions / drawn crossings)
    tree = cKDTree(nodes[:, :2])
    pairs = tree.query_pairs(link_radius, output_type='ndarray')
    n_prox = n_refused = 0
    if len(pairs):
        pa, pb = pairs[:, 0], pairs[:, 1]
        same = seg_id[pa] == seg_id[pb]
        keep = ~same | (np.abs(pa - pb) > seq_gap)
        # close in xy is not close: never link across a floor, and on the stairs
        # only at the same height (not flight-to-flight over the handrail)
        dz = np.abs(nodes[pa, 2] - nodes[pb, 2])
        ok = np.where(steep[pa] | steep[pb], dz < STAIR_LINK_DZ_M, dz < MIN_STOREY_DZ_M)
        n_refused = int((keep & ~ok).sum())
        pairs = pairs[keep & ok]
        d = np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1)
        rows.extend(pairs[:, 0]); cols.extend(pairs[:, 1]); wts.extend(d)
        n_prox = len(pairs)

    # join edges: tie each drawn path's endpoints into the walked network
    n_join, orphans = 0, []
    if drawn:
        walked_tree = cKDTree(walked[:, :2])
        for k, (name, pts) in enumerate(drawn):
            a, b = bounds[len(parts) + k], bounds[len(parts) + k + 1] - 1
            joined = False
            for end in (a, b):
                # nearest walked node in xy ON THIS FLOOR -- the nearest in xy
                # alone can be the floor above
                ds, js = walked_tree.query(nodes[end, :2], k=min(16, n_walked),
                                           distance_upper_bound=join_radius)
                for dist, j in zip(np.atleast_1d(ds), np.atleast_1d(js)):
                    if not np.isfinite(dist):
                        break
                    if abs(nodes[end, 2] - walked[j, 2]) < MIN_STOREY_DZ_M:
                        rows.append(end); cols.append(int(j))
                        wts.append(float(np.linalg.norm(nodes[end] - walked[j])))
                        n_join += 1
                        joined = True
                        break
            if not joined:
                orphans.append(name)

    r = np.array(rows, int); c = np.array(cols, int); w = np.array(wts, float)
    # symmetric
    csr = csr_matrix((np.concatenate([w, w]),
                      (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(M, M))
    n_comp, labels = connected_components(csr, directed=False)

    if verbose:
        print(f'nodes            : {M}  ({n_walked} walked + {M - n_walked} drawn, '
              f'{spacing} m spacing, from {sum(len(w) for w in walks)} trajectory samples'
              f'{f" in {len(walks)} walks" if len(walks) > 1 else ""})')
        print(f'sequential edges : {n_seq}  ({n_gap} steps > {max_step} m skipped as gaps)')
        print(f'proximity edges  : {n_prox}  (<= {link_radius} m, > {seq_gap} nodes apart; '
              f'{n_refused} refused as across a floor / over a stair handrail)')
        if len(levels) > 1:
            zs = ', '.join(f'{lv["index"]}: z {lv["z_median"]:+.1f}' for lv in levels)
            print(f'levels           : {len(levels)} ({zs}); {int(steep.sum())} stair nodes')
        if drawn:
            print(f'join edges       : {n_join}  (drawn endpoints -> walked nodes '
                  f'within {join_radius} m)')
            for name, pts in drawn:
                print(f'  drawn "{name}": {len(pts)} nodes, '
                      f'{np.linalg.norm(np.diff(pts, axis=0), axis=1).sum():.1f} m')
        for name in orphans:
            print(f'  !! drawn path "{name}" has NO walked node within {join_radius} m of '
                  f'either end -- it may be an unreachable island')
        print(f'connected comps  : {n_comp}', '(1 = fully routable)' if n_comp == 1 else '(!! split graph)')
        if n_comp > 1:
            sizes = np.bincount(labels)
            print(f'  component sizes: {sorted(sizes, reverse=True)[:6]} ...')
    # per-floor xy trees for snap(); stair nodes belong to no floor
    level_trees = {}
    for lvl in range(len(levels)):
        idx = np.flatnonzero(level == lvl)
        if len(idx):
            level_trees[lvl] = (idx, cKDTree(nodes[idx, :2]))
    return {'nodes': nodes, 'tree': tree, 'tree3': tree3, 'csr': csr, 'labels': labels,
            'kind': kind, 'n_comp': n_comp, 'n_seq': n_seq, 'n_prox': n_prox,
            'n_join': n_join, 'n_walked': n_walked, 'drawn': drawn, 'orphans': orphans,
            'n_refused': n_refused, 'levels': levels, 'level': level, 'steep': steep,
            'level_trees': level_trees,
            'walk_bounds': [(int(a), int(b)) for a, b in zip(bounds[:len(parts)],
                                                             bounds[1:len(parts) + 1])]}


def walk_stair_spans(graph):
    """stair_spans over each walk of a graph separately -> [(a, b), ...] node ranges.

    A staircase is something ONE walk climbed; running stair_spans over the
    concatenated walks of a site would read the jump from one member's last node
    to the next member's first as a step.
    """
    from nav.route_steps import stair_spans
    nodes = graph['nodes']
    return [(a + s, a + e) for a, b in graph.get('walk_bounds', [(0, graph['n_walked'])])
            for s, e in stair_spans(nodes[a:b])]


def snap(graph, p, level=None):
    """Nearest graph node to a world point -> (node index, xy distance to it).

    `level` (a graph level index) snaps onto that floor's walk and nothing else
    -- for a caller that knows the floor some other way than z, like a click on
    pick_route's map with a floor selected. Otherwise, as follows.

    `p` is (x, y) or (x, y, z). On a one-floor map z is ignored and this is the
    plain xy snap it always was. On a multi-floor map the floor is chosen FIRST,
    from the height: each floor's walked z is read at its own nearest node (so
    drift across a floor does not matter) and a floor within a storey of p's z
    wins, nearest in xy among those. localize returns z and the rig carried its
    scanner at about the height a phone is held, so a real fix lands within
    decimetres of its own floor's walk and >= 2.5 m from any other.

    A position WITHOUT z, within SNAP_AMBIG_M of the walk on two floors, is
    refused (SystemExit, which the server sends back as an error): snapping it
    by xy picks whichever floor happens to have a node nearer, and a route that
    starts on the wrong floor sends a blind user to the wrong stairs.
    """
    p = np.asarray(p, float).ravel()
    per_level = graph.get('level_trees') or {}
    if level is not None:
        idx, tree = per_level[level]
        d, k = tree.query(p[:2])
        return int(idx[k]), float(d)
    if len(per_level) <= 1:
        d, i = graph['tree'].query(p[:2])
        return int(i), float(d)

    near = {}
    for lvl, (idx, tree) in per_level.items():
        d, k = tree.query(p[:2])
        near[lvl] = (int(idx[k]), float(d))

    if len(p) >= 3 and np.isfinite(p[2]):
        fits = [v for v in near.values()
                if abs(graph['nodes'][v[0], 2] - p[2]) < MIN_STOREY_DZ_M]
        if fits:
            return min(fits, key=lambda v: v[1])
        # between floors (on the stairs) or off every floor: nearest in 3-D
        _, i = graph['tree3'].query(p[:3])
        return int(i), float(np.linalg.norm(graph['nodes'][i, :2] - p[:2]))

    close = sorted(lvl for lvl, (_, d) in near.items() if d <= SNAP_AMBIG_M)
    if len(close) > 1:
        zs = ' / '.join(f'{graph["levels"][lvl]["z_median"]:+.1f}' for lvl in close)
        raise SystemExit(
            f'position ({p[0]:.1f}, {p[1]:.1f}) has no height, and this map has '
            f'{len(close)} floors there (walked z ~ {zs} m) -- send [x, y, z] '
            f'(localize returns it) so the route starts on the right floor')
    d, i = graph['tree'].query(p[:2])
    return int(i), float(d)


def path_levels(graph, waypoints):
    """(N,) level index of each route waypoint, -1 = on the stairs.

    A route's waypoints ARE graph nodes, so this is an exact lookup -- in 3-D,
    because two floors can hold nodes at the same xy. What route_steps needs to
    say which floor a staircase leads to.
    """
    wp = np.atleast_2d(np.asarray(waypoints, float))
    _, i = graph['tree3'].query(wp[:, :3])
    return graph['level'][i]


def _plot(graph, cloud_xy, out_png, names=None):
    """QC picture of the graph. On a multi-floor map nodes and edges are coloured
    by FLOOR and the stairs are orange -- in one colour, two stacked floors are
    indistinguishable, and a link through the slab would look like any other."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from nav.levels import FLOOR_COLORS

    nodes = graph['nodes']
    kind = graph['kind']
    level = graph['level']
    multi = len(graph['levels']) > 1
    csr = graph['csr'].tocoo()
    keep = csr.row < csr.col
    i, j = csr.row[keep], csr.col[keep]
    seg = np.stack([nodes[i, :2], nodes[j, :2]], axis=1)

    fig, ax = plt.subplots(figsize=(20, 10))
    ax.scatter(cloud_xy[:, 0], cloud_xy[:, 1], s=0.3, c='0.8', linewidths=0)
    if multi:
        names = names or {}
        same = level[i] == level[j]
        for lv in graph['levels']:
            n = lv['index']
            c = FLOOR_COLORS[n % len(FLOOR_COLORS)]
            e = same & (level[i] == n)
            ax.add_collection(LineCollection(seg[e], colors=c, linewidths=0.5, alpha=0.6))
            ax.scatter(nodes[level == n, 0], nodes[level == n, 1], s=3, c=c, linewidths=0,
                       label=f'{names.get(n) or "level " + str(n)} (z {lv["z_median"]:+.1f})')
        ax.add_collection(LineCollection(seg[~same], colors='tab:orange', linewidths=1.2))
        # stairs = where the WALK changes floor, not every steep node: lifting the
        # rig off the floor at the start of a recording is steep too
        st = np.zeros(len(nodes), bool)
        for a, b in walk_stair_spans(graph):
            st[a:b + 1] = True
        ax.scatter(nodes[st, 0], nodes[st, 1], s=8, c='tab:orange', linewidths=0,
                   label='stairs')
    else:
        ax.add_collection(LineCollection(seg, colors='tab:blue', linewidths=0.5, alpha=0.6))
        ax.scatter(nodes[kind == 0, 0], nodes[kind == 0, 1], s=3, c='red',
                   linewidths=0, label='walked')
    if (kind == 1).any():
        ax.scatter(nodes[kind == 1, 0], nodes[kind == 1, 1], s=8, c='black',
                   linewidths=0, label='hand-drawn')
    if multi or (kind == 1).any():
        ax.legend(loc='upper right')
    ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title(f'Nav graph: {len(nodes)} nodes, {graph["n_seq"]} seq + '
                 f'{graph["n_prox"]} proximity + {graph["n_join"]} join edges, '
                 f'{graph["n_comp"]} component(s)')
    plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close(fig)
    print(f'-> {out_png}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mapdb.add_map_arg(ap)
    ap.add_argument('--traj', default=None, help='default <map>/cloud/trajectory.txt')
    ap.add_argument('--spacing', type=float, default=SPACING_M)
    ap.add_argument('--link-radius', type=float, default=LINK_RADIUS_M)
    ap.add_argument('--max-step', type=float, default=MAX_STEP_M)
    ap.add_argument('--manual-paths', default=None,
                    help='hand-drawn links from mark_paths.py ("none" to ignore them; '
                         'default <map>/nav/manual_paths.json)')
    ap.add_argument('--join-radius', type=float, default=JOIN_RADIUS_M)
    ap.add_argument('--include-blocked', action='store_true',
                    help='also merge drawn paths flagged as blocked (unsafe)')
    ap.add_argument('--out', default=None, help='default <map>/nav/nav_graph.png')
    a = ap.parse_args()

    m = mapdb.load(a.map or MAP)
    m.fill(a, manual_paths='manual_paths', out='nav_graph_png')
    backdrop = m.topdown_xy

    # the map's walk(s): a site keeps one per member, see build_graph
    walks = [np.loadtxt(a.traj)[:, 1:4]] if a.traj else m.walks()
    for k, w in enumerate(walks):
        step = np.linalg.norm(np.diff(w, axis=0), axis=1)
        print(f'trajectory{f" {k}" if len(walks) > 1 else ""}: {len(w)} samples, max '
              f'consecutive step {step.max():.2f} m (median {np.median(step):.3f} m)')
    manual = None if a.manual_paths.lower() == 'none' else a.manual_paths
    graph = build_graph(walks, a.spacing, a.link_radius, max_step=a.max_step,
                        manual_paths=manual, join_radius=a.join_radius,
                        include_blocked=a.include_blocked, verbose=True)
    from nav.levels import match_names
    _plot(graph, np.load(backdrop), a.out, match_names(graph['levels'], m.levels))


if __name__ == '__main__':
    main()
