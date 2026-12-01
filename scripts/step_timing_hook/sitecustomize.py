"""Attach the engine step timer to an unmodified vLLM.

Put this directory on PYTHONPATH and set VLLM_STEP_TIMING_PATH. Python imports
`sitecustomize` at startup in every process, including the spawned EngineCore
process. When `vllm.v1.engine.core` is first imported, `EngineCore.__init__`
is wrapped to attach `StepTimer` (loaded by file path from
third_party/vllm/vllm/v1/engine/step_timing.py; stdlib only), and `shutdown`
is wrapped to flush it. If the engine already has a timer (the fork attaches
its own), nothing is added. No vLLM source is modified.
"""

import os
import sys

_PATH = os.environ.get("VLLM_STEP_TIMING_PATH")
_TARGET = "vllm.v1.engine.core"
_TIMER_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "third_party", "vllm", "vllm", "v1", "engine", "step_timing.py",
)


def _load_step_timer():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_predbatch_step_timing", _TIMER_SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StepTimer


def _patch(core_module):
    engine_cls = core_module.EngineCore
    if getattr(engine_cls, "_predbatch_hooked", False):
        return
    step_timer_cls = _load_step_timer()
    orig_init = engine_cls.__init__
    orig_shutdown = engine_cls.shutdown

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if getattr(self, "_step_timer", None) is None:
            self._step_timer = step_timer_cls(self, _PATH)
            print(
                f"[step_timing_hook] attached StepTimer pid={os.getpid()} "
                f"mode={self._step_timer._mode} path={_PATH}",
                file=sys.stderr,
                flush=True,
            )

    def shutdown(self, *args, **kwargs):
        if (timer := getattr(self, "_step_timer", None)) is not None:
            timer.flush()
        return orig_shutdown(self, *args, **kwargs)

    engine_cls.__init__ = __init__
    engine_cls.shutdown = shutdown
    engine_cls._predbatch_hooked = True


if _PATH:
    import importlib.abc
    import importlib.util

    class _PatchOnImport(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                _patch(module)

            spec.loader.exec_module = exec_and_patch
            return spec

    sys.meta_path.insert(0, _PatchOnImport())
