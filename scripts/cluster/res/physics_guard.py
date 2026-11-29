"""A training launch that names no physics backend refuses to build PhysX.

A task built on one backend declares it in its registration, but code lines without that default (or a task that
forgot it) fall back to PhysX silently. The runner starts ``train.py`` through :data:`CODE` (``python -c CODE
train.py ARGS``); when ARGS name no ``physics=``, it patches the PhysX physics managers so starting one exits with
the reason, then runs the script unchanged. Stdlib only, so it works on any staged code line.
"""

from __future__ import annotations

import os

PHYSX_MANAGERS = (
    ("isaaclab_ov.physics.ovphysx_manager", "OvPhysxManager"),
    ("isaaclab_physx.physics.physx_manager", "PhysxManager"),
)
"""The physics managers that run PhysX, as (module, class)."""

REFUSAL = (
    "[res] refused: this run resolved to PhysX, and the launch named no physics backend. Pass physics=<preset> "
    "(physics=newton_mjwarp for T1/T2; physics=physx to choose PhysX on purpose). A task whose registration declares "
    "its backend gets it by default only on code lines that carry that default."
)

CODE = f"""
import importlib.abc, importlib.util, os, runpy, sys
_MANAGERS = {dict(PHYSX_MANAGERS)!r}
_REFUSAL = {REFUSAL!r}

def _refuse(*args, **kwargs):
    raise SystemExit(_REFUSAL)

class _Patch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in _MANAGERS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module, run=run):
            run(module)
            cls = getattr(module, _MANAGERS[name], None)
            for attr in ("_prepare_stage_creation", "initialize"):  # the simulation context uses the class itself
                if cls is not None and hasattr(cls, attr):
                    setattr(cls, attr, classmethod(_refuse))

        spec.loader.exec_module = exec_module
        return spec

script, sys.argv = sys.argv[1], sys.argv[1:]
if not any(arg.startswith("physics=") for arg in sys.argv[1:]):
    sys.meta_path.insert(0, _Patch())
sys.path[0] = os.path.dirname(os.path.abspath(script))  # as `python script` sets it, so its siblings import
runpy.run_path(script, run_name="__main__")
"""


def guards(script: str) -> bool:
    """Whether a launch of ``script`` starts under :data:`CODE`: training runs."""
    return os.path.basename(script) == "train.py"
