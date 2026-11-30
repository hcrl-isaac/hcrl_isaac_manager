"""A training run that starts PhysX without naming it refuses to, on any staged code line.

Newton is the default backend, but code lines without that default fall back to PhysX silently. The runner starts
``train.py`` through :data:`CODE` (``python -c CODE train.py ARGS``): it patches the PhysX physics managers so
starting one exits with the reason unless the process's argv names ``physics=`` by then (the CLI, or the task's
declared backend, which the Hydra wrapper appends). Stdlib only, so it works on any staged code line.
"""

from __future__ import annotations

import os

PHYSX_MANAGERS = (
    ("isaaclab_ov.physics.ovphysx_manager", "OvPhysxManager"),
    ("isaaclab_physx.physics.physx_manager", "PhysxManager"),
)
"""The physics managers that run PhysX, as (module, class)."""

REFUSAL = (
    "[res] refused: this run resolved to PhysX, and neither the launch nor the task's registration named a physics "
    "backend. Pass physics=<preset> (physics=newton_mjwarp for Newton; physics=physx to choose PhysX on purpose)."
)

PRESETS = {"NewtonMJWarpManager": "newton_mjwarp", "PhysxManager": "physx", "OvPhysxManager": "physx"}
"""Physics manager class name -> the ``physics=`` preset that builds it."""

CODE = f"""
import importlib.abc, importlib.util, os, runpy, sys
_MANAGERS = {dict(PHYSX_MANAGERS)!r}
_REFUSAL = {REFUSAL!r}

def _named():
    return any(arg.startswith("physics=") for arg in sys.argv[1:])

def _guarded(method):
    def call(cls, *args, **kwargs):
        if not _named():
            raise SystemExit(_REFUSAL)
        return method.__get__(None, cls)(*args, **kwargs)
    return classmethod(call)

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
            # the simulation context starts the manager class itself, without an instance
            for attr in ("_prepare_stage_creation", "initialize"):
                if cls is not None and isinstance(cls.__dict__.get(attr), classmethod):
                    setattr(cls, attr, _guarded(cls.__dict__[attr]))
                    print(f"[res] physics guard: {{name}}.{{cls.__name__}}.{{attr}} refuses unless physics= is named",
                          flush=True)

        spec.loader.exec_module = exec_module
        return spec

script, sys.argv = sys.argv[1], sys.argv[1:]
sys.meta_path.insert(0, _Patch())
print("[res] physics guard: armed" + (" (physics= given)" if _named() else ""), flush=True)
sys.path[0] = os.path.dirname(os.path.abspath(script))  # as `python script` sets it, so its siblings import
runpy.run_path(script, run_name="__main__")
"""


def guards(script: str) -> bool:
    """Whether a launch of ``script`` starts under :data:`CODE`: training runs."""
    return os.path.basename(script) == "train.py"


def preset_of(env_cfg: dict) -> str | None:
    """The ``physics=`` preset a run's dumped env cfg was built with.

    Args:
        env_cfg: The run's env cfg as W&B records it (``config["env_cfg"]``).

    Returns:
        ``"newton_mjwarp"`` or ``"physx"``, or None when it records no physics manager.
    """
    physics = ((env_cfg or {}).get("sim") or {}).get("physics")
    class_type = str(physics.get("class_type") or "") if isinstance(physics, dict) else ""
    return PRESETS.get(class_type.rsplit(":", 1)[-1])
