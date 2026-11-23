#!/usr/bin/env python3
"""Runs hloc's torch work (feature extraction, matching, localize.py) in its own
process, with pycolmap NOT loaded.

Why: torch and pycolmap each ship their own OpenMP runtime (libomp). On macOS two
copies in one process abort or segfault ("OMP: Error #15", "pthread_mutex_init
failed"). hloc imports pycolmap on import, so every hloc call would load both.
Here a stand-in `pycolmap` module is installed BEFORE hloc is imported: the parts
of hloc used here never call pycolmap, they only reference it. The SfM side
(reconstruct.py) imports pycolmap but never torch, so each process has exactly
one libomp, on every OS.

    python hloc_worker.py extract <conf name> <image_dir> <export_dir> <image_list.txt> [output name]
    python hloc_worker.py match   <conf name> <pairs.txt> <features.h5> <matches.h5>
    python hloc_worker.py script  <script.py> [args ...]      # run a script under the stand-in
"""
import runpy
import sys
import types
from pathlib import Path


class _Unavailable:
    """Placeholder for any pycolmap attribute: fine to reference (type hints),
    an error to use."""

    def __init__(self, *a, **k):
        raise RuntimeError('pycolmap is not loaded in the torch worker (see hloc_worker.py)')


def install_pycolmap_standin():
    if 'pycolmap' in sys.modules:
        raise RuntimeError('the real pycolmap is already loaded in this process')
    stub = types.ModuleType('pycolmap')
    stub.__version__ = 'dev'          # hloc/__init__ skips its version check for "dev"
    def attr(name):
        if name.startswith('_'):              # __file__, __path__, __spec__ ... : behave like a plain module
            raise AttributeError(name)
        return type(f'pycolmap.{name}', (_Unavailable,), {})
    stub.__getattr__ = attr
    sys.modules['pycolmap'] = stub


# At import time, not in main(): torch DataLoader workers on macOS are SPAWNED and
# re-import this file as __mp_main__; they must get the stand-in too.
if 'pycolmap' not in sys.modules:
    install_pycolmap_standin()


def main():
    cmd, *a = sys.argv[1:]
    if cmd == 'extract':
        from hloc import extract_features
        conf_name, image_dir, export_dir, image_list = a[:4]
        conf = dict(extract_features.confs[conf_name])
        if len(a) > 4:
            conf['output'] = a[4]
        names = [l for l in Path(image_list).read_text().splitlines() if l.strip()]
        out = extract_features.main(conf, Path(image_dir), Path(export_dir), image_list=names)
        print(f'OUTPUT {out}')
    elif cmd == 'match':
        from hloc import match_features
        conf_name, pairs, feats, matches = a
        match_features.main(match_features.confs[conf_name], Path(pairs),
                            features=Path(feats), matches=Path(matches))
    elif cmd == 'script':
        script, *rest = a
        sys.argv = [script, *rest]
        sys.path.insert(0, str(Path(script).resolve().parent))
        runpy.run_path(script, run_name='__main__')
    else:
        raise SystemExit(__doc__)
    if not isinstance(sys.modules.get('pycolmap'), types.ModuleType) or \
            getattr(sys.modules['pycolmap'], '__file__', None):
        raise RuntimeError('the real pycolmap got loaded in the torch worker')


if __name__ == '__main__':
    main()
