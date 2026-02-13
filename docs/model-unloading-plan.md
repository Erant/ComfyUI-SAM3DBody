# Implementation Plan: Model Unloading for ComfyUI-SAM3DBody

## Problem Statement

The SAM3D model is loaded inside an isolated persistent subprocess managed by
`comfy_env`'s `PersistentVenvWorker`, but there is no mechanism to unload it on
demand. When ComfyUI's memory manager requests a cache flush (e.g.,
`soft_empty_cache` / `free_memory`), the model in the subprocess remains loaded,
permanently consuming GPU VRAM until ComfyUI itself exits.

## Architecture Analysis

### How It Actually Works (comfy_env v0.0.41)

The `@isolated` decorator (or `wrap_nodes()`) creates a `PersistentVenvWorker`
for the SAM3DBody environment. This worker:

1. **Stays alive across node calls** -- cached in a global `_workers` dict
   (`decorator.py:156`), reused via `_get_or_create_worker()` (`decorator.py:160`)
2. **Runs a persistent subprocess** -- a `while True` loop reading JSON commands
   from stdin (`_PERSISTENT_WORKER_SCRIPT` in `venv.py:476-533`)
3. **Caches the model in-process** -- `_MODEL_CACHE` at module level in the
   subprocess (`process.py:29-30`) holds the loaded model between calls
4. **Only shuts down at ComfyUI exit** -- via `atexit.register(shutdown_all_processes)`
   (`decorator.py:208`)

```
Main ComfyUI Process
  └── _workers = {"sam3d:/path/to/venv/python": PersistentVenvWorker}
        └── subprocess.Popen (persistent, alive for entire session)
              └── while True: read JSON command from stdin
                    └── _MODEL_CACHE = {"model.ckpt": {model, cfg, device, ...}}
                          └── sam_3d_model (on CUDA -- VRAM consumed permanently)
```

### Current IPC Protocol

The persistent worker script (`_PERSISTENT_WORKER_SCRIPT`) handles:
- `{"type": "call_method", "module": ..., "class_name": ..., "method_name": ..., "inputs_path": ..., "outputs_path": ...}` -- call a class method
- `{"type": "call_module", "module": ..., "func": ..., "inputs_path": ..., "outputs_path": ...}` -- call a module function
- `{"method": "shutdown"}` -- exit the loop and terminate

There is **no unload command**.

### Key Insight

We don't need a separate model server. The persistent subprocess already exists
and already holds the model. We just need:
1. A function in the worker that can unload the model
2. A way to call that function from the main process
3. A hook into ComfyUI's memory management to trigger it

The existing `call_module` IPC mechanism already lets the main process call
arbitrary functions in the subprocess. We can use it to call an unload function
without modifying comfy_env at all.

## Proposed Implementation (Recommended)

### Overview

```
ComfyUI memory manager calls soft_empty_cache()
  └── Our hook intercepts this
        └── Calls worker.call_module("nodes.processing.process", "_unload_sam3d_model")
              └── In the persistent subprocess:
                    └── _MODEL_CACHE.clear()
                    └── del model references
                    └── gc.collect()
                    └── torch.cuda.empty_cache()
                    └── VRAM freed! (subprocess stays alive for fast reload)
```

### Component 1: Unload Function in Worker (process.py, process_multiple.py)

Add an `_unload_sam3d_model()` function alongside the existing `_load_sam3d_model()`.
Since this runs inside the persistent subprocess, it has direct access to
`_MODEL_CACHE` and the CUDA context.

```python
# process.py (and process_multiple.py)

def _unload_sam3d_model(cache_key=None):
    """
    Unload SAM 3D Body model from GPU memory.

    Called via IPC from the main process when ComfyUI's memory manager
    requests a cache flush. The persistent worker subprocess stays alive
    (Python + deps remain imported) so reloading is faster than a cold start.

    Args:
        cache_key: Specific model checkpoint path to unload, or None to unload all.

    Returns:
        Dict with status and freed memory info.
    """
    import gc
    import torch

    freed_keys = []

    if cache_key and cache_key in _MODEL_CACHE:
        entry = _MODEL_CACHE.pop(cache_key)
        _deep_delete_model(entry)
        freed_keys.append(cache_key)
    elif cache_key is None:
        freed_keys = list(_MODEL_CACHE.keys())
        for entry in _MODEL_CACHE.values():
            _deep_delete_model(entry)
        _MODEL_CACHE.clear()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[SAM3DBody] Unloaded models: {freed_keys or 'none cached'}")
    return {"status": "ok", "freed": freed_keys}


def _deep_delete_model(entry):
    """Recursively delete model and sub-models to release GPU memory."""
    model = entry.get("model")
    if model is not None:
        # Move to CPU first (frees CUDA memory before Python GC)
        try:
            model.cpu()
        except Exception:
            pass
        del entry["model"]
    # Clear remaining references
    entry.clear()
```

### Component 2: Worker Access from Main Process (__init__.py)

The main process needs to access the `PersistentVenvWorker` instance to send
the unload command. comfy_env v0.0.41 stores workers in
`comfy_env.decorator._workers` (a global dict). We can access them directly.

```python
# __init__.py

def _get_sam3d_worker():
    """Get the PersistentVenvWorker for SAM3DBody, if one exists."""
    try:
        from comfy_env.decorator import _workers
        for key, worker in _workers.items():
            if worker.is_alive():
                return worker
    except (ImportError, AttributeError):
        pass
    return None


def _unload_sam3d_models():
    """Send unload command to the SAM3D persistent worker."""
    worker = _get_sam3d_worker()
    if worker is None:
        return

    try:
        # Use existing call_module IPC to invoke the unload function
        # in the persistent subprocess
        worker.call_module(
            module="nodes.processing.process",
            func="_unload_sam3d_model",
            timeout=30.0,
        )
        print("[SAM3DBody] Model unloaded from worker subprocess")
    except Exception as e:
        print(f"[SAM3DBody] Failed to unload model: {e}")
        # Fallback: kill the worker entirely
        try:
            worker.shutdown()
        except Exception:
            pass
```

### Component 3: ComfyUI Memory Management Hook (__init__.py)

Hook into ComfyUI's `soft_empty_cache` so that when ComfyUI flushes its cache,
we also unload the SAM3D model from the subprocess.

```python
# __init__.py

def _install_memory_hook():
    """Patch ComfyUI's soft_empty_cache to also unload SAM3D models."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return  # Not running inside ComfyUI

    _original = mm.soft_empty_cache

    def _patched_soft_empty_cache(force=False):
        _original(force=force)
        _unload_sam3d_models()

    mm.soft_empty_cache = _patched_soft_empty_cache

# Install hook at import time
_install_memory_hook()
```

### Component 4: Fallback Robustness

If `call_module` fails (e.g., the module path doesn't resolve in the worker's
sys.path), fall back to `call_method` targeting the process node class, or
ultimately kill the worker:

```python
def _unload_sam3d_models():
    worker = _get_sam3d_worker()
    if worker is None:
        return

    # Strategy 1: call_module (cleanest -- frees VRAM, keeps worker alive)
    try:
        worker.call_module(
            module="nodes.processing.process",
            func="_unload_sam3d_model",
            timeout=30.0,
        )
        return
    except Exception:
        pass

    # Strategy 2: shutdown worker entirely (frees all VRAM, slower reload)
    try:
        worker.shutdown()
        # Remove from comfy_env's worker cache so it gets recreated next call
        from comfy_env.decorator import _workers, _workers_lock
        with _workers_lock:
            to_remove = [k for k, v in _workers.items() if v is worker]
            for k in to_remove:
                del _workers[k]
    except Exception as e:
        print(f"[SAM3DBody] Failed to shutdown worker: {e}")
```

## Alternative Considered: Worker Shutdown Only

Instead of adding an unload function, we could simply kill the worker on cache
flush and let it be recreated on the next call.

```python
def _unload_sam3d_models():
    worker = _get_sam3d_worker()
    if worker:
        worker.shutdown()
```

**Pros**: Zero changes to process.py / process_multiple.py. Very simple.

**Cons**: Killing the worker means the next inference call must:
1. Spawn a new Python subprocess
2. Import all SAM3D dependencies (detectron2, pytorch-lightning, etc.)
3. Reload the model from disk

This is significantly slower than the recommended approach where the worker
stays alive and only the model weights are freed. The subprocess restart +
dependency re-import alone can take 15-30 seconds, vs near-instant for the
targeted unload.

## Implementation Phases

### Phase 1: Add Unload Function
- Add `_unload_sam3d_model()` and `_deep_delete_model()` to `process.py`
- Add matching function to `process_multiple.py`
- Test: call the function directly in the subprocess, verify VRAM is freed
  via `nvidia-smi`

### Phase 2: Main Process Hook
- Add `_get_sam3d_worker()`, `_unload_sam3d_models()`, and
  `_install_memory_hook()` to `__init__.py`
- Add fallback path (shutdown worker if call_module fails)
- Test: trigger `soft_empty_cache()` from ComfyUI, verify VRAM is freed

### Phase 3: Edge Cases and Hardening
- Handle worker already dead (process crashed)
- Handle concurrent unload + inference (use worker's `_lock`)
- Handle module import path resolution in worker (may need to adjust the
  module path used in `call_module` to match worker's sys.path)
- Test: run workflow → unload → run workflow again (verify reload works)
- Test: rapid flush during inference (verify no corruption)

## File Changes Summary

| File | Change |
|------|--------|
| `nodes/processing/process.py` | **Modified** - Add `_unload_sam3d_model()`, `_deep_delete_model()` |
| `nodes/processing/process_multiple.py` | **Modified** - Add matching unload functions |
| `__init__.py` | **Modified** - Add memory hook, worker access, unload orchestration |

No new files needed. No changes to comfy_env.
