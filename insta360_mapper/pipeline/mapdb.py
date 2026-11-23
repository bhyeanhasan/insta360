#!/usr/bin/env python3
"""Where a map's files live. One map = one directory under `maps/`.

Before this module every script hardcoded `session_04/...` and
`phase1_keyframes/...`, so "the map" was whatever those two directories happened
to contain -- and a second building could only exist by DELETING the first. This
makes a map a named, self-contained thing that scripts ask for by id:

    maps/<map_id>/
        map.json          the manifest (id, label, world frame, source bags, ...)
        cloud/            trajectory.txt + the SLAM clouds + topdown_xy.npy
        keyframes/        images/, poses.json, features, lifted 3D
        nav/              pois.json, manual_paths.json, nav_graph.png
        export/           map.png + map_meta.json for the phone app
        vps_map.h5        the packaged database

Everything a map IS lives in there; everything a map PRODUCES (localization runs,
routes, eval sets) stays outside in `hloc_result/<map_id>/`, `route_results/<map_id>/`,
`queries/<map_id>/`. That split is deliberate: the map directory is the asset you
back up and ship, and run output is churn you clear often -- keeping them apart
means "wipe my results" can never take the map with it, and copying the map
doesn't drag gigabytes of old pan runs along.

Usage in an argparse script -- keep the flags, drop the defaults:

    ap.add_argument('--map', default=None, help=mapdb.MAP_ARG_HELP)
    ap.add_argument('--poses', default=None)
    ap.add_argument('--pcd', default=None)
    args = ap.parse_args()
    m = mapdb.load(args.map)
    m.fill(args, poses='poses', pcd='cloud')      # only fills what is still None

and in a CONFIG-block runner, one line instead of five:

    MAP = None      # None -> $VPS_MAP, else maps/DEFAULT, else the only map there is

Paths are absolute, anchored at the repo root via __file__, so a map resolves the
same wherever you are. That does NOT lift the "run from hloc_v3/" rule -- that
one is about `../hloc` shadowing the installed `hloc` package on import.
"""
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]     # the repo root, hloc_v3/
OUTPUT = ROOT / 'output'                       # insta360_mapper: all output lives here
MAPS_ROOT = OUTPUT / 'maps'
WORK_ROOT = OUTPUT / 'work'
DEFAULT_FILE = MAPS_ROOT / 'DEFAULT'           # one line: the id to use when nothing says
ENV_VAR = 'VPS_MAP'

MAP_ARG_HELP = (f'map id under maps/ (default: ${ENV_VAR}, else maps/DEFAULT, '
                f'else the only map present)')

# The feature filenames come from phase2_extract_features.py's --local-conf /
# --global-conf, so they are NOT fixed: change the conf and the names change with
# it. Each map records what it was actually built with in map.json; these are the
# defaults for superpoint_max + netvlad, used when the manifest doesn't say.
DEFAULT_LOCAL_FEATS = 'feats-superpoint-n4096-rmax1600.h5'
DEFAULT_GLOBAL_FEATS = 'global-feats-netvlad.h5'

DEFAULT_WORLD_FRAME = 'SLAM world (FAST-LIO2, gravity-aligned), metres, single floor'

# A POI is either a DESTINATION (a unique named place -- 'Gate 25' -- which is
# what the user is actually travelling to) or a FACILITY (a shared amenity the
# same building repeats -- three male toilets, two water points). The split is by
# NAME, and it matters twice over: a destination name is unique across maps and
# so can resolve which building a request is about, while a facility name is
# deliberately shared and never can. Facilities are also the only POIs routed to
# by NEAREST INSTANCE rather than by identity.
#
# Overridden per map by a "facilities" list in map.json -- a building with a
# different set of amenities says so in its own manifest rather than by editing
# this. These are the defaults, matching what the airport maps mark today.
DEFAULT_FACILITIES = ['Concierge point', 'Caring corner', 'Male toilet',
                      'Female toilet', 'Hot water', 'Accessibility toilet',
                      'Baby care']


class MapNotFound(SystemExit):
    """Raised as SystemExit so a CLI dies with the message, not a traceback."""


class VpsMap:
    """The paths and manifest of one map. Cheap to build -- it touches no data."""

    def __init__(self, map_id, root=None):
        self.id = map_id
        self.root = Path(root) if root else MAPS_ROOT / map_id
        self._manifest = None

    def __repr__(self):
        return f'<VpsMap {self.id} at {self.root}>'

    def __str__(self):
        return self.id

    # ---- manifest -----------------------------------------------------------
    @property
    def manifest_path(self):
        return self.root / 'map.json'

    @property
    def manifest(self):
        """map.json, read once. Missing file = an empty manifest, not an error:
        the paths below still resolve, so a half-built map stays workable."""
        if self._manifest is None:
            p = self.manifest_path
            self._manifest = json.loads(p.read_text()) if p.exists() else {}
        return self._manifest

    def update_manifest(self, **fields):
        """Merge fields into map.json and write it back (kept sorted-ish by insertion)."""
        man = dict(self.manifest)
        man.update(fields)
        man['updated'] = datetime.now().isoformat(timespec='seconds')
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(man, indent=1))
        self._manifest = man
        return man

    @property
    def label(self):
        return self.manifest.get('label') or self.id

    @property
    def world_frame(self):
        """Human description of the coordinate frame, stamped into every export.

        Read from the manifest so a POI file or map_meta.json says which map's
        metres it is in -- two maps have unrelated origins, and a payload that
        doesn't name its frame is a coordinate waiting to be used in the wrong one.
        """
        return self.manifest.get('world_frame') or f'{self.id} {DEFAULT_WORLD_FRAME}'

    @property
    def facilities(self):
        """POI names this map treats as facilities rather than destinations.

        From map.json's "facilities" if it says, else DEFAULT_FACILITIES. A map
        that lists an empty array genuinely has none -- `or` would read that as
        "unset" and hand back the defaults, so this checks for the KEY.
        """
        names = self.manifest.get('facilities')
        return list(names) if names is not None else list(DEFAULT_FACILITIES)

    @property
    def levels(self):
        """map.json's "levels": [{index, name, z_median}], lowest first; [] if unset.

        Written by the map build (nav/levels.py detects them off the walk); the
        `name` is for a human to fill in -- it is what the stairs instruction
        says ("stairs going down, to the Lower level"). Match these to a graph's
        levels by height with nav.levels.match_names, never by index alone.
        """
        return list(self.manifest.get('levels') or [])

    def level_name(self, i):
        """map.json's name for floor index i, or None."""
        return next((lv.get('name') for lv in self.levels if lv.get('index') == i), None)

    def poi_level(self, p):
        """A pois.json entry's floor: its stored `level`; 0 on a one-floor map even
        if never stamped; None = unknown (multi-floor map, not yet stamped --
        run nav/levels.py --map <id> --pois --write)."""
        if p.get('level') is not None:
            return int(p['level'])
        return 0 if len(self.levels) <= 1 else None

    # ---- sites: one map assembled from several (pipeline/stitch/) -----------
    @property
    def is_site(self):
        """True for a map stitched together from member maps (map.json kind=site).

        A site has the ordinary map layout -- cloud/, keyframes/, nav/, export/ --
        but its files are ASSEMBLED from its members, moved into one shared frame,
        rather than produced by SLAM. So everything that reads a map (localize,
        route, export) reads a site unchanged. Rebuild it with
        pipeline/stitch/build_site.py whenever a member changes.
        """
        return self.manifest.get('kind') == 'site'

    @property
    def members(self):
        """[{map_id, T_site_map (4x4 nested list), aligned_to, alignment}] -- the
        maps a site is made of, the first one being the frame it is expressed in.
        [] for a plain map."""
        return list(self.manifest.get('members') or [])

    def walks(self):
        """The mapping walk(s) as [(N,3) xyz, ...] -- what the nav graph is built on.

        A plain map has one walk, its whole trajectory. A site has one PER MEMBER,
        concatenated in cloud/trajectory.txt and split again by map.json's `walks`
        index ranges. They must stay apart: the nav graph links consecutive
        samples of a walk, and the end of member A's walk followed by the start of
        member B's is not a step anyone took.
        """
        import numpy as np
        xyz = np.loadtxt(self.traj)[:, 1:4]
        bounds = self.manifest.get('walks')
        if not bounds:
            return [xyz]
        return [xyz[a:b] for a, b in bounds]

    def walk_members(self):
        """The member map each of walks() came from -- [] for a plain map.

        One walk per member for a site of plain maps; a member that is itself a
        site brings all of ITS walks, so the two lists only line up through
        map.json's `walk_members`, which build_site.py writes."""
        if not self.is_site:
            return []
        return list(self.manifest.get('walk_members')
                    or [e['map_id'] for e in self.members])

    def leaf_maps(self):
        """Every PLAIN map this map is assembled from, through nested sites --
        [self.id] for a plain map."""
        if not self.is_site:
            return [self.id]
        return [leaf for e in self.members for leaf in load(e['map_id']).leaf_maps()]

    def stale_reason(self):
        """Why this site's built files no longer match its manifest -- None when
        they do, or for a plain map. A member added after the last build_site
        is not in the files yet."""
        if not self.is_site:
            return None
        built = self.manifest.get('built') or ''
        if not built or not self.traj.exists():
            return 'never built (run pipeline/stitch/build_site.py)'
        late = [e['map_id'] for e in self.members if (e.get('added') or '') > built]
        if late:
            return f'{", ".join(late)} added after the last build_site'
        return None

    # ---- the map itself -----------------------------------------------------
    @property
    def cloud_dir(self):
        return self.root / 'cloud'

    @property
    def traj(self):
        """TUM trajectory: timestamp x y z qx qy qz qw (FAST-LIO2 /Odometry)."""
        return self.cloud_dir / 'trajectory.txt'

    @property
    def cloud_raw(self):
        """The colourised SLAM cloud at full resolution (1 cm)."""
        return self.cloud_dir / 'all_raw_points.pcd'

    @property
    def cloud(self):
        """3 cm voxel downsample of cloud_raw -- derived, regenerate if the map is rebuilt."""
        return self.cloud_dir / 'all_downsampled_points.pcd'

    @property
    def topdown_xy(self):
        """World-XY of the cloud as float32 (N,2): the numpy-only plot backdrop."""
        return self.cloud_dir / 'topdown_xy.npy'

    def topdown_xy_level(self, i):
        """One floor's backdrop (nav.levels.floor_backdrops builds it) -- derived."""
        return self.cloud_dir / f'topdown_xy_L{i}.npy'

    @property
    def topdown_png(self):
        return self.cloud_dir / 'topdown.png'

    @property
    def keyframes(self):
        """Root of the keyframe set -- poses.json's image paths are relative to this."""
        return self.root / 'keyframes'

    @property
    def images(self):
        return self.keyframes / 'images'

    @property
    def poses(self):
        return self.keyframes / 'poses.json'

    @property
    def feats(self):
        return self.keyframes / self.manifest.get('local_features', DEFAULT_LOCAL_FEATS)

    @property
    def globals(self):
        return self.keyframes / self.manifest.get('global_features', DEFAULT_GLOBAL_FEATS)

    @property
    def lifted(self):
        return self.keyframes / 'lifted-points.h5'

    @property
    def coverage_qc(self):
        return self.keyframes / 'coverage_qc.png'

    @property
    def nav_dir(self):
        return self.root / 'nav'

    @property
    def pois(self):
        return self.nav_dir / 'pois.json'

    @property
    def pois_png(self):
        return self.nav_dir / 'pois.png'

    @property
    def manual_paths(self):
        return self.nav_dir / 'manual_paths.json'

    @property
    def manual_paths_png(self):
        return self.nav_dir / 'manual_paths.png'

    @property
    def nav_graph_png(self):
        return self.nav_dir / 'nav_graph.png'

    @property
    def export_dir(self):
        return self.root / 'export'

    @property
    def map_png(self):
        return self.export_dir / 'map.png'

    @property
    def map_meta(self):
        return self.export_dir / 'map_meta.json'

    @property
    def database(self):
        """The packaged single-file database (package_database.py)."""
        return self.root / 'vps_map.h5'

    # ---- what the map PRODUCES (outside it, namespaced by id) ---------------
    @property
    def results(self):
        """hloc_result/<id>/ -- one subdir per run_pan run / server session."""
        return WORK_ROOT / self.id / 'hloc_result'

    @property
    def queries(self):
        """queries/<id>/ -- the held-out eval set built from this map's keyframes."""
        return WORK_ROOT / self.id / 'eval' / 'queries'

    @property
    def routes(self):
        return WORK_ROOT / self.id / 'route_results'

    @property
    def batches(self):
        return WORK_ROOT / self.id / 'pan_batch_results'

    @property
    def gt_eval(self):
        return WORK_ROOT / self.id / 'eval'

    # ---- helpers ------------------------------------------------------------
    def exists(self):
        return self.root.is_dir()

    def mkdirs(self):
        """Create the map's directory skeleton (idempotent)."""
        for d in (self.root, self.cloud_dir, self.keyframes, self.images,
                  self.nav_dir, self.export_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def fill(self, args, **fields):
        """Fill argparse defaults from this map: fill(args, poses='poses', pcd='cloud').

        Only touches attributes that are still None, so an explicitly passed flag
        always wins over the map -- which is what lets a one-off point at a file
        outside the map without the map having to know about it.
        """
        for flag, field in fields.items():
            if getattr(args, flag, None) is None:
                setattr(args, flag, str(getattr(self, field)))
        return args

    def summary(self):
        """One line per built/missing artifact -- what `list_maps.py` and the
        pipeline scripts print so a half-built map is visible at a glance."""
        checks = [('cloud', self.cloud), ('trajectory', self.traj),
                  ('keyframes', self.poses), ('features', self.feats),
                  ('lifted 3D', self.lifted), ('POIs', self.pois),
                  ('export', self.map_meta), ('database', self.database)]
        return [(name, p.exists(), p) for name, p in checks]


def _ids(root=None):
    root = Path(root) if root else MAPS_ROOT
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.'))


def map_ids(root=None):
    """Just the ids, cheapest possible listing."""
    return _ids(root)


def list_maps(root=None):
    """Every map under maps/, as VpsMap objects."""
    root = Path(root) if root else MAPS_ROOT
    return [VpsMap(i, root / i) for i in _ids(root)]


def sites_containing(map_id, root=None):
    """Ids of the sites that list map_id as a member -- [] for a standalone map.

    A member map is served THROUGH its site, never on its own: the site and the
    member describe the same rooms in two different frames, and serving both
    would hand a client two coordinates for one corridor.
    """
    return [m.id for m in list_maps(root)
            if m.is_site and any(e.get('map_id') == map_id for e in m.members)]


def contains(site_id, map_id, root=None):
    """True if map_id is site_id itself or anywhere inside it, through nested
    sites -- what keeps a site from becoming a member of itself."""
    if site_id == map_id:
        return True
    m = VpsMap(site_id, (Path(root) / site_id) if root else None)
    return m.exists() and any(contains(e['map_id'], map_id, root) for e in m.members)


def default_id(root=None):
    """Which map to use when the caller didn't say.

    In order: $VPS_MAP, then maps/DEFAULT, then -- only if there is exactly one
    map -- that one. Never guesses between several: picking the wrong building
    silently is precisely the failure this module exists to prevent.
    """
    env = os.environ.get(ENV_VAR)
    if env:
        return env
    default_file = (Path(root) / 'DEFAULT') if root else DEFAULT_FILE
    if default_file.exists():
        name = default_file.read_text().strip()
        if name:
            return name
    ids = _ids(root)
    if len(ids) == 1:
        return ids[0]
    if not ids:
        raise MapNotFound(
            f'no maps in {MAPS_ROOT}/ -- create one with:\n'
            f'  python pipeline/mapping/new_map.py --id <name> --bags <bags-dir>')
    raise MapNotFound(
        f'several maps exist and none is selected: {", ".join(ids)}\n'
        f'  pass --map <id>, or export {ENV_VAR}=<id>, or write the id into {DEFAULT_FILE}')


def set_default(map_id, root=None):
    """Write maps/DEFAULT. This is what the server and every bare command follow."""
    f = (Path(root) / 'DEFAULT') if root else DEFAULT_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(map_id + '\n')
    return f


def load(map_id=None, root=None, must_exist=True):
    """Resolve a map id (or None -> default_id) to a VpsMap."""
    map_id = map_id or default_id(root)
    m = VpsMap(map_id, (Path(root) / map_id) if root else None)
    if must_exist and not m.exists():
        have = ', '.join(_ids(root)) or '(none)'
        raise MapNotFound(f'no map {map_id!r} in {MAPS_ROOT}/ -- have: {have}')
    return m


def create(map_id, root=None, **manifest):
    """Make an empty map directory + manifest. Refuses to overwrite an existing one."""
    m = VpsMap(map_id, (Path(root) / map_id) if root else None)
    if m.exists():
        raise SystemExit(f'map {map_id!r} already exists at {m.root} -- '
                         f'pick another id, or delete that directory first')
    m.mkdirs()
    m.update_manifest(id=map_id, created=datetime.now().isoformat(timespec='seconds'),
                      **manifest)
    return m


def add_map_arg(ap):
    """Add the standard --map flag to an argparse parser."""
    ap.add_argument('--map', default=None, help=MAP_ARG_HELP)
    return ap
