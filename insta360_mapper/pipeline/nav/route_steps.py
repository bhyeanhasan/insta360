#!/usr/bin/env python3
"""Turn a route's waypoint polyline into turn-by-turn steps.

The router (route.py) returns a dense list of world-metre waypoints. A phone
(especially for a blind user) needs coarse spoken directions instead: "walk
forward 40 m, bear left, continue 12 m, arrive". This collapses near-collinear
waypoints into straight runs and emits a turn between runs.

Waypoints come off the walked SLAM trajectory at ~0.5 m spacing and carry that
walk's wobble, so raw per-segment headings swing tens of degrees on a straight
corridor. Three defences, in order: simplify the polyline (Douglas-Peucker),
compare each segment against the running mean heading of the current run rather
than against its predecessor, and absorb short runs that do not corner sharply.
Without them a straight hallway yields spurious "U-turn, then continue 1 m".

The last defence cuts both ways -- see _absorb_short: absorbing on length alone
also swallows genuine short doglegs ("turn right 3 m, turn left 3 m" around a
corner), and the averaged heading it leaves behind points into a wall.

Heading is a world-frame bearing atan2(dy, dx) in degrees (x-right, y-up), NOT a
camera euler yaw. Turn sign: + = left (counter-clockwise), - = right.

STAIRS. A route between floors walks down the stairs the rig walked, and read
as a flat polyline a switchback is "turn right, make a U-turn, continue 6 m" --
true, and dangerous to hand a blind user with no word that there are steps. So
each staircase is cut out of the route (from the waypoints' own z, the same
steepness test nav/levels.py uses to find floors) and becomes ONE `stairs` step:
a caution due STAIRS_WARN_M before the first step, a suggestion to ask for help,
the handrail, the landings and which way to turn on each, and the floor it
leads to. The step after it opens by saying where the user now is. Steps with no
floor change -- a slope, SLAM drift -- never trigger it: a staircase has to net
at least a storey (MIN_STOREY_DZ_M) of height.

`landmarks_from_steps` then pins each step to the world-metre point it is due at,
which is what lets a phone trigger the next instruction by position rather than
by a timer.

Library used by vps_server.py / route.py; also runnable for a quick check:
    ~/miniconda3/envs/vps_all/bin/python3 pipeline/nav/route_steps.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ on the path

from nav.levels import MIN_STOREY_DZ_M, runs_of, steep_mask

MERGE_DEG = 25.0     # heading change vs the current run below this = same straight run
SIMPLIFY_M = 0.8     # Douglas-Peucker tolerance; below the walk's own lateral wobble
MIN_RUN_M = 3.0      # below this a run needs a sharp corner to earn its own step
NOISE_M = 1.5        # below a stride or two: always wobble, absorb whatever the angle
KEEP_TURN_DEG = 50.0 # a short run cornering this hard is a real dogleg, never absorb
                     # (same boundary _turn_phrase uses for "bear" vs "turn": below it
                     #  a short run is a rounded corner, and splitting it says "bear
                     #  right ... bear right" for what is one corner)
STAIRS_WARN_M = 3.0  # the stairs caution is due this far BEFORE the first step
STAIR_GAP_M = 5.0    # flat walk shorter than this between two steep stretches is a
                     # landing of the same staircase, not floor between two of them
LANDING_MIN_M = 1.5  # flat walk inside a staircase at least this long is a landing
                     # worth announcing (a U-turn landing walks ~2.7 m); shorter is
                     # a wide step or the flight's own wobble
STEP_MIN_DZ_M = 0.3  # a steep stretch netting less than this is z noise, not steps
EDGE_M = 1.5         # a flight's heading is read over its first / last this-many m
FLOOR_WIN_M = 5.0    # the floor's height beyond a staircase: median z over this much walk
SETTLE_DZ_M = 0.12   # the staircase ends where the route is within this of that height
_ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']


def _wrap180(deg):
    """Signed angle difference wrapped to (-180, 180]."""
    return (deg + 180.0) % 360.0 - 180.0


def _turn_phrase(delta):
    """(instruction, side) for a signed heading change in degrees."""
    a = abs(delta)
    if a < 15:
        return 'continue', 'straight'
    side = 'left' if delta > 0 else 'right'
    if a > 150:
        return f'make a U-turn to the {side}', side
    if a < 50:
        return f'bear {side}', side
    return f'turn {side}', side


def _face_phrase(delta):
    """(instruction, side) for turning ON THE SPOT before the first step.

    Same bands as _turn_phrase, different words: the user is standing still, so
    "make a U-turn" (which implies walking one) becomes "turn around". The side
    still matters -- "turn around" alone leaves a blind user to guess, and the
    two ways round are not equally safe.
    """
    a = abs(delta)
    if a < 15:
        return 'continue', 'straight'
    side = 'left' if delta > 0 else 'right'
    if a > 150:
        return f'turn around to the {side}', side
    if a < 50:
        return f'turn slightly {side}', side
    return f'turn {side}', side


def _simplify(xy, eps):
    """Douglas-Peucker. Returns indices of the points to keep (always ends included).

    Iterative, not recursive: routes run to hundreds of waypoints and the
    recursive form is one deep corridor away from a stack overflow.
    """
    n = len(xy)
    if n < 3 or eps <= 0:
        return np.arange(n)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, ab = xy[i], xy[j] - xy[i]
        rel = xy[i + 1:j] - a
        L = float(np.hypot(*ab))
        if L < 1e-9:                       # degenerate chord -> plain radial distance
            d = np.linalg.norm(rel, axis=1)
        else:                              # perpendicular distance (2-D cross product)
            d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / L
        k = int(np.argmax(d))
        if d[k] > eps:
            k += i + 1
            keep[k] = True
            stack += [(i, k), (k, j)]
    return np.flatnonzero(keep)


def _run_head(run):
    """Length-weighted mean heading of a run, in degrees."""
    return float(np.degrees(np.arctan2(run['vy'], run['vx'])))


def _add(run, head, dist):
    run['vx'] += dist * np.cos(np.radians(head))
    run['vy'] += dist * np.sin(np.radians(head))
    run['dist'] += dist


def _new_run(head, dist):
    run = {'vx': 0.0, 'vy': 0.0, 'dist': 0.0}
    _add(run, head, dist)
    return run


def _absorb_short(runs, min_run_m, noise_m, keep_turn_deg):
    """Fold short runs into a neighbour -- unless the short run is a real dogleg.

    Length alone is the wrong test. A 3 m leg between two ~90-deg corners is a
    genuine "turn right, then turn left" the user must hear; absorbing it
    averages the two headings into a bearing that points between the corridors,
    into a wall. So a short run survives if either end corners hard -- except
    below noise_m, which is a stride or two and always trajectory wobble.
    """
    if len(runs) < 2:
        return runs
    heads = [_run_head(r) for r in runs]
    out = []
    for i, run in enumerate(runs):
        if run['dist'] >= min_run_m or not out:
            out.append(run)
            continue
        sharp_in = abs(_wrap180(heads[i] - _run_head(out[-1]))) >= keep_turn_deg
        sharp_out = (i + 1 < len(runs)
                     and abs(_wrap180(heads[i + 1] - heads[i])) >= keep_turn_deg)
        if run['dist'] >= noise_m and (sharp_in or sharp_out):
            out.append(run)                           # a corner, not wobble -- keep it
        else:
            _add(out[-1], heads[i], run['dist'])
    if len(out) > 1 and out[0]['dist'] < noise_m:     # noise opening leg -> fold forward
        _add(out[1], _run_head(out[0]), out[0]['dist'])
        out = out[1:]
    return out


def _merge_similar(runs, merge_deg):
    """Join adjacent runs whose headings now agree (absorbing may have aligned them)."""
    out = []
    for run in runs:
        if out and abs(_wrap180(_run_head(run) - _run_head(out[-1]))) <= merge_deg:
            _add(out[-1], _run_head(run), run['dist'])
        else:
            out.append(run)
    return out


def _walk_runs(xy, walked, merge_deg, simplify_m, min_run_m, noise_m, keep_turn_deg):
    """Straight runs [{vx, vy, dist}] of one FLAT stretch of the route."""
    if len(xy) < 2:
        return []
    idx = _simplify(xy, simplify_m)
    seg = np.diff(xy[idx], axis=0)
    seg_len = np.diff(walked[idx])          # true walked length, not the simplified chord
    seg_head = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
    ok = seg_len > 1e-6
    seg_len, seg_head = seg_len[ok], seg_head[ok]

    # group segments into straight runs -- compared against the run's running mean
    # heading, so slow drift down a corridor never accumulates into a fake turn
    runs = []
    for head, dist in zip(seg_head, seg_len):
        if runs and abs(_wrap180(head - _run_head(runs[-1]))) <= merge_deg:
            _add(runs[-1], head, dist)
        else:
            runs.append(_new_run(head, dist))

    for _ in range(4):      # absorbing can align neighbours, which can free more absorbing
        before = len(runs)
        runs = _merge_similar(_absorb_short(runs, min_run_m, noise_m, keep_turn_deg),
                              merge_deg)
        if len(runs) == before:
            break
    return runs


def stair_spans(wp):
    """[(a, b), ...] waypoint index ranges, one per staircase on the route.

    `a` is the last floor point before the first step, `b` the first floor point
    after the last. Steep stretches closer than STAIR_GAP_M are one staircase
    (its flights and landings); a staircase must net MIN_STOREY_DZ_M or it is not
    a floor change -- a slope or SLAM drift never becomes stairs.
    """
    wp = np.asarray(wp, float)
    if wp.ndim != 2 or wp.shape[1] < 3 or len(wp) < 3:
        return []
    z = wp[:, 2]
    h = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(wp[:, :2], axis=0), axis=1))])
    last = len(wp) - 1
    groups = []
    for s, e in runs_of(steep_mask(wp)):
        if abs(z[min(e + 1, last)] - z[max(s - 1, 0)]) < STEP_MIN_DZ_M:
            continue                                    # z noise on a flat floor
        if groups and h[s] - h[groups[-1][1]] < STAIR_GAP_M:
            groups[-1][1] = e
        else:
            groups.append([s, e])
    spans = []
    for s, e in groups:
        # NOT s-1 / e+1: the steepness window is 3 m wide, so it blurs the last
        # step or two of a flight into "flat", and the noise filter above drops a
        # short final drop outright. Ending there told a user "you have reached
        # the bottom" with steps still in front of them. The ends are where the
        # route actually reaches the floor's height.
        a = _floor_edge(z, h, max(s - 1, 0), -1)
        b = _floor_edge(z, h, min(e + 1, last), +1)
        if abs(z[b] - z[a]) >= MIN_STOREY_DZ_M:
            spans.append((a, b))
    return spans


def _floor_edge(z, h, start, step):
    """First waypoint from `start` (moving `step`) at the height of the floor
    beyond it -- the floor being the median z over the next FLOOR_WIN_M of walk."""
    ks, k = [], start
    while 0 <= k < len(z) and abs(h[k] - h[start]) <= FLOOR_WIN_M:
        ks.append(k)
        k += step
    zf = float(np.median(z[ks]))
    return next((k for k in ks if abs(z[k] - zf) < SETTLE_DZ_M), ks[-1])


def _heading(xy, i, j):
    """Bearing (deg) of the straight line from waypoint i to waypoint j."""
    v = xy[j] - xy[i]
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _at(walked, target, lo, hi):
    """Index in [lo, hi] whose walked distance is nearest `target`."""
    k = int(np.searchsorted(walked[lo:hi + 1], target)) + lo
    return int(np.clip(k, lo, hi))


def _stairs_leg(wp, walked, a, b, levels, level_names):
    """One staircase (waypoints a..b) -> the leg dict its step is rendered from."""
    xy, z = wp[:, :2], wp[:, 2]
    down = z[b] < z[a]
    entry = _heading(xy, a, _at(walked, walked[a] + EDGE_M, a, b))
    exit_ = _heading(xy, _at(walked, walked[b] - EDGE_M, a, b), b)

    # flights = steep stretches; a flat stretch of >= LANDING_MIN_M between two
    # of them is a landing, and the turn there is last-metres-in vs first-metres-out
    steep = steep_mask(wp[a:b + 1])
    flights = []
    for s, e in runs_of(steep):
        s, e = s + a, e + a
        if flights and walked[s] - walked[flights[-1][1]] < LANDING_MIN_M:
            flights[-1][1] = e
        else:
            flights.append([s, e])
    turns = []
    for (s0, e0), (s1, e1) in zip(flights[:-1], flights[1:]):
        into = _heading(xy, _at(walked, walked[e0] - EDGE_M, s0, e0), e0)
        out = _heading(xy, s1, _at(walked, walked[s1] + EDGE_M, s1, e1))
        turns.append(_wrap180(out - into))

    def floor_at(i, step):
        if levels is None:
            return None
        while 0 <= i < len(levels) and levels[i] < 0:   # step off the stairs/landing
            i += step
        return int(levels[i]) if 0 <= i < len(levels) else None

    frm, to = floor_at(a, -1), floor_at(b, +1)
    names = level_names or {}
    return {'kind': 'stairs', 'dist': float(walked[b] - walked[a]),
            'direction': 'down' if down else 'up',
            'height_m': round(float(abs(z[b] - z[a])), 1),
            'entry_head': entry, 'exit_head': exit_, 'landing_turns': turns,
            'from_level': frm, 'to_level': to,
            'n_floors': abs(to - frm) if frm is not None and to is not None else None,
            'to_name': names.get(to)}


def _landing_phrase(delta):
    a = abs(delta)
    if a < 30:
        return 'keep going straight'
    side = 'left' if delta > 0 else 'right'
    return f'turn around to the {side}' if a > 150 else f'turn {side}'


def _stairs_phrase(leg):
    """The caution a user hears before a staircase -- say everything, once."""
    way = leg['direction']
    n = leg['n_floors']
    if leg['to_name']:
        where = f' to the {leg["to_name"]}'
    elif n:
        where = f', {"one floor" if n == 1 else f"{n} floors"} {way}'
    else:
        where = ''
    when = (f'in about {max(leg["warn_m"], 1.0):.0f} m, stairs' if leg.get('warn_m')
            else 'stairs just ahead,')
    parts = [f'{leg["lead_phrase"]}.'] if leg.get('lead_phrase') else []
    parts += [f'Caution: {when} going {way}{where}.',
             'If you can, ask someone nearby to help you.',
             f'Find the handrail and go {way} slowly, one step at a time.']
    turns = leg['landing_turns']
    if turns:
        parts.append(f'There are {len(turns) + 1} flights:')
        for i, t in enumerate(turns):
            at = ('at the landing' if len(turns) == 1 else
                  f'at the {_ORDINAL[i] if i < len(_ORDINAL) else f"{i + 1}th"} landing')
            parts.append(f'{at}, {_landing_phrase(t)}, then continue {way}.')
    return ' '.join(parts)


def _arrived_phrase(leg):
    """What the user hears once the stairs are done: where they now are."""
    end = 'bottom' if leg['direction'] == 'down' else 'top'
    on = f', on the {leg["to_name"]}' if leg['to_name'] else ''
    return f'You have reached the {end} of the stairs{on}.'


def steps_from_waypoints(waypoints, dest_name='destination', merge_deg=MERGE_DEG,
                         simplify_m=SIMPLIFY_M, min_run_m=MIN_RUN_M,
                         noise_m=NOISE_M, keep_turn_deg=KEEP_TURN_DEG,
                         start_heading_deg=None, levels=None, level_names=None):
    """Return a list of step dicts from an Nx3 (or Nx2) waypoint array.

    Each step: {instruction, type, dist_m, cumulative_m, heading_deg, turn_deg}.
    type is 'start' | 'turn' | 'stairs' | 'arrive'. A 'stairs' step also has
    direction ('down'|'up'), height_m, to_level (the floor's NAME, or None),
    n_landings, and exit_heading_deg (the way the user faces at the foot / top);
    its heading_deg / turn_deg are the walk and turn at its landmark, as for any
    step.

    Distances always come from the ORIGINAL polyline, so the final cumulative_m
    still matches the router's path length -- simplification only decides where
    the turns are, never how far the user is told to walk.

    `start_heading_deg` is which way the user is ALREADY FACING (map bearing, as
    localize returns). A route only knows where to walk, not which way the user
    points, so without it the first step says "walk forward" no matter what --
    and a user who happens to be facing back down the corridor walks away from
    the destination with nothing in the steps to warn them. Given it, the start
    step carries the on-the-spot turn that lines them up first.

    `levels` (per-waypoint level index, build_nav_graph.path_levels) and
    `level_names` ({level index: name}, levels.match_names) only NAME the floor a
    staircase leads to; stairs are found from the waypoints' z with or without
    them, so an Nx3 route alone still gets its caution.
    """
    wp = np.asarray(waypoints, float)
    if len(wp) < 2:
        return [{'instruction': f'arrive at {dest_name}', 'type': 'arrive',
                 'dist_m': 0.0, 'cumulative_m': 0.0, 'heading_deg': None, 'turn_deg': 0.0}]

    xy = wp[:, :2]
    walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    lv = None if levels is None else np.asarray(levels, int)

    # flat stretches become straight runs; each staircase between them one leg
    legs, cut = [], 0
    for a, b in stair_spans(wp) + [(len(wp) - 1, None)]:
        legs += [{'kind': 'walk', **r} for r in
                 _walk_runs(xy[cut:a + 1], walked[cut:a + 1], merge_deg, simplify_m,
                            min_run_m, noise_m, keep_turn_deg)]
        if b is None:
            break
        legs.append(_stairs_leg(wp, walked, a, b, lv, level_names))
        cut = b
    if not legs:
        return [{'instruction': f'arrive at {dest_name}', 'type': 'arrive',
                 'dist_m': 0.0, 'cumulative_m': 0.0, 'heading_deg': None, 'turn_deg': 0.0}]

    # the caution must come BEFORE the first step, not at it. A long walk in hands
    # its last STAIRS_WARN_M to the stairs leg, whose landmark then sits there. A
    # SHORT one (a corner just before the top) is folded in whole: its turn opens
    # the caution, spoken at the corner -- otherwise "turn right, continue 2 m"
    # and the caution land a stride apart and the caution comes at the edge.
    k = 0
    while k < len(legs):
        leg = legs[k]
        if leg['kind'] == 'stairs' and k and legs[k - 1]['kind'] == 'walk':
            prev = legs[k - 1]
            if prev['dist'] < STAIRS_WARN_M + noise_m:
                leg['lead'] = prev
                leg['dist'] += prev['dist']
                leg['warn_m'] = prev['dist']
                del legs[k - 1]
                k -= 1
                if k and legs[k - 1]['kind'] == 'walk':
                    legs[k - 1]['to_stairs'] = True
            else:
                prev['to_stairs'] = True
                prev['dist'] -= STAIRS_WARN_M
                leg['dist'] += STAIRS_WARN_M
                leg['warn_m'] = STAIRS_WARN_M
        k += 1

    steps, cum, prev_head, after = [], 0.0, None, None
    for leg in legs:
        dist = leg['dist']
        cum += dist
        if leg['kind'] == 'stairs':
            # heading/turn describe the landmark itself, as for every step: the
            # way to walk from it and the turn made there -- the folded lead-in's
            # if there is one, else onto the first flight
            ref = prev_head if prev_head is not None else start_heading_deg
            head = _run_head(leg['lead']) if 'lead' in leg else leg['entry_head']
            turn = 0.0 if ref is None else _wrap180(head - float(ref))
            if 'lead' in leg and ref is not None:
                phrase, side = (_turn_phrase(turn) if prev_head is not None
                                else _face_phrase(turn))
                if side != 'straight':
                    leg['lead_phrase'] = phrase[0].upper() + phrase[1:]
            steps.append({'instruction': _stairs_phrase(leg), 'type': 'stairs',
                          'dist_m': round(float(dist), 2), 'cumulative_m': round(float(cum), 2),
                          'heading_deg': round(float(head), 1),
                          'turn_deg': round(float(turn), 1),
                          'direction': leg['direction'], 'height_m': leg['height_m'],
                          'to_level': leg['to_name'], 'n_landings': len(leg['landing_turns']),
                          'exit_heading_deg': round(float(leg['exit_head']), 1)})
            prev_head, after = leg['exit_head'], leg
            continue

        head = _run_head(leg)
        towards = ' towards the stairs' if leg.get('to_stairs') else ''
        if prev_head is None:
            typ = 'start'
            if start_heading_deg is None:
                instruction, turn = f'walk forward {dist:.0f} m{towards}', 0.0
            else:
                turn = _wrap180(head - float(start_heading_deg))
                phrase, side = _face_phrase(turn)
                instruction = (f'walk forward {dist:.0f} m{towards}' if side == 'straight'
                               else f'{phrase}, then walk forward {dist:.0f} m{towards}')
        else:
            turn = _wrap180(head - prev_head)
            phrase, side = _turn_phrase(turn)
            typ = 'turn'
            instruction = (f'continue {dist:.0f} m{towards}' if side == 'straight'
                           else f'{phrase}, then continue {dist:.0f} m{towards}')
        if after is not None:
            instruction = f'{_arrived_phrase(after)} {instruction[0].upper()}{instruction[1:]}'
            after = None
        steps.append({'instruction': instruction, 'type': typ,
                      'dist_m': round(float(dist), 2), 'cumulative_m': round(float(cum), 2),
                      'heading_deg': round(float(head), 1), 'turn_deg': round(float(turn), 1)})
        prev_head = head

    arrive = f'arrive at {dest_name}'
    if after is not None:
        arrive = f'{_arrived_phrase(after)} Arrive at {dest_name}'
    steps.append({'instruction': arrive, 'type': 'arrive',
                  'dist_m': 0.0, 'cumulative_m': round(float(cum), 2),
                  'heading_deg': None, 'turn_deg': 0.0})
    return steps


def landmarks_from_steps(waypoints, steps):
    """Where on the route each step's instruction becomes due -> list of dicts.

    One landmark per step, numbered from 1 in step order -- the same numbers, at
    the same points, as the circled markers plot_route draws on both its maps. A
    phone holding these can fire step N's audio when the user reaches step N's
    corner, and the corner it speaks is the one a sighted helper can point to on
    route_map.png.

    A step's `cumulative_m` is measured at the END of its leg, so the corner its
    instruction describes sits at `cumulative_m - dist_m`. Reading the cumulative
    value directly puts every landmark one leg too far along, announcing each
    turn at the NEXT corner -- a silent failure, since the numbers still look
    plausible. plot_route.step_markers defers to this function for that reason:
    two copies of the offset drift apart, and then the spoken landmark and the
    drawn one are different places.

    Each landmark: {index, x, y, z, instruction, type, along_route_m, leg_dist_m,
    heading_deg, turn_deg}. `along_route_m` is measured from the start of the
    route TO the landmark, and `leg_dist_m` is how far to walk on from it -- so
    `along_route_m` is deliberately not the step's `cumulative_m`; the two differ
    by exactly the one leg described above.
    """
    wp = np.atleast_2d(np.asarray(waypoints, float))
    if not len(steps) or not wp.size:
        return []
    cum = np.concatenate([[0.0],
                          np.cumsum(np.linalg.norm(np.diff(wp[:, :2], axis=0), axis=1))])

    out = []
    for k, s in enumerate(steps, 1):
        at = float(np.clip(s['cumulative_m'] - s['dist_m'], 0.0, cum[-1]))
        # a degenerate route (user already standing on the destination) has no arc
        # length to interpolate along -- every landmark is the single point there is
        p = (wp[0] if cum[-1] <= 0 else
             np.array([np.interp(at, cum, wp[:, c]) for c in range(wp.shape[1])]))
        out.append({'index': k,
                    'x': round(float(p[0]), 3),
                    'y': round(float(p[1]), 3),
                    'z': round(float(p[2]), 3) if len(p) > 2 else 0.0,
                    'instruction': s['instruction'],
                    'type': s['type'],
                    'along_route_m': round(at, 2),
                    'leg_dist_m': s['dist_m'],
                    'heading_deg': s['heading_deg'],
                    'turn_deg': s['turn_deg']})
    return out


def _demo():
    # L-shaped path: 30 m east, then 90-deg left, then 20 m north
    east = [[x, 0, 0] for x in range(0, 31, 2)]
    north = [[30, y, 0] for y in range(2, 21, 2)]
    steps = steps_from_waypoints(east + north, 'gate 3')
    for s in steps:
        print(f"  [{s['type']:6s}] {s['instruction']:38s} "
              f"cum={s['cumulative_m']:6.1f} m  head={s['heading_deg']}")
    print('\n  landmarks (the numbered circles on route_map.png):')
    for l in landmarks_from_steps(east + north, steps):
        print(f"    {l['index']}. ({l['x']:7.2f}, {l['y']:7.2f}, {l['z']:5.2f})  "
              f"@{l['along_route_m']:6.1f} m  {l['instruction']}")


if __name__ == '__main__':
    _demo()
