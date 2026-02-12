# Implementation Plan: Model Unloading for ComfyUI-SAM3DBody

## Problem Statement

The SAM3D model is loaded inside an isolated subprocess managed by `comfy_env`,
but there is no mechanism to unload it on demand. When ComfyUI's memory manager
requests a cache flush (e.g., `soft_empty_cache` / `free_memory`), the model in
the subprocess remains loaded, wasting GPU VRAM that other models could use.

## Architecture Analysis

### Current Data Flow

```
LoadSAM3DBodyModel (main process, wrapped by comfy_env)
  -> Returns config dict {ckpt_path, mhr_path, device}

SAM3DBodyProcess.process() (ephemeral comfy_env subprocess)
  -> _load_sam3d_model(config)     # lazy load + cache in _MODEL_CACHE
  -> SAM3DBodyEstimator(model)     # run inference
  -> return mesh_data, skeleton, debug_image
  -> subprocess exits (worker.shutdown())
```

### Key Findings

1. **`comfy_env` spawns a fresh subprocess for every node execution** and kills
   it when the call completes. Workers are NOT persistent across calls.

2. **`_MODEL_CACHE` is effectively dead code.** Since each call runs in a new
   subprocess, the module-level cache never gets a hit. The model is loaded from
   disk on every single inference call.

3. **Model memory IS freed automatically** when the ephemeral subprocess exits,
   but this happens after every call rather than being controlled by ComfyUI's
   memory manager.

4. **No ComfyUI `model_management` integration exists.** The model is invisible
   to ComfyUI's VRAM tracking, priority-based unloading, and cache flushing.

5. **The isolation is required** because SAM3D's dependencies (detectron2,
   pytorch-lightning, hydra, etc.) conflict with the main ComfyUI environment.

### Core Tension

There are two problems masquerading as one:

- **Performance**: Model reloads from disk on every call because workers are
  ephemeral and `_MODEL_CACHE` is never reused.
- **Memory management**: No integration with ComfyUI's memory manager, so even
  if we make the model persistent, ComfyUI cannot request its unloading.

A complete solution must address both.

## Options Evaluated

### Option A: Persistent Model Server (Recommended)

Create a **standalone persistent subprocess** that holds the loaded model
between node executions, independent of comfy_env's per-call workers. The main
process communicates with it via IPC to request loads, inference, and unloads.

#### Architecture

```
Main ComfyUI Process
  |
  |-- ModelManager (singleton)
  |     |-- Manages model server subprocess lifecycle
  |     |-- Integrates with comfy.model_management
  |     |-- Sends unload commands on cache flush
  |
  |-- LoadSAM3DBodyModel node
  |     |-- Ensures model server is running
  |     |-- Returns config + server address
  |
  +-- comfy_env ephemeral workers (for process nodes)
        |-- Connect to model server via socket
        |-- Send inference requests
        |-- Receive results
        |-- Exit (no model loaded locally)

Model Server (persistent subprocess, runs in comfy_env venv)
  |-- Listens on Unix domain socket
  |-- Loads model on first request, caches in memory
  |-- Handles: load, infer, unload, ping, shutdown
  |-- Unloads model: deletes refs, moves to CPU, empty_cache
```

#### Components

**1. `nodes/processing/model_server.py` - Persistent Subprocess**

A standalone script that runs in the comfy_env isolated Python environment:

```python
# Runs as: <comfy_env_python> model_server.py <socket_path>
class SAM3DModelServer:
    def __init__(self, socket_path):
        self.socket_path = socket_path
        self.model_cache = {}
        self.server = None

    def handle_load(self, config):
        """Load model if not already cached."""
        cache_key = config["ckpt_path"]
        if cache_key not in self.model_cache:
            from sam_3d_body import load_sam_3d_body
            model, cfg, _ = load_sam_3d_body(...)
            self.model_cache[cache_key] = {"model": model, "cfg": cfg, ...}
        return {"status": "ok", "cache_key": cache_key}

    def handle_infer(self, request):
        """Run inference using cached model."""
        loaded = self.model_cache[request["cache_key"]]
        estimator = SAM3DBodyEstimator(loaded["model"], ...)
        outputs = estimator.process_one_image(request["image_path"], ...)
        return {"status": "ok", "outputs": serialize(outputs)}

    def handle_unload(self, request):
        """Unload model and free GPU memory."""
        cache_key = request.get("cache_key")  # None = unload all
        if cache_key:
            entry = self.model_cache.pop(cache_key, None)
            if entry:
                del entry["model"]
        else:
            self.model_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return {"status": "ok"}

    def run(self):
        """Main event loop - accept and handle commands."""
        # Listen on Unix socket, process JSON commands
```

**2. `nodes/processing/model_manager.py` - Main Process Singleton**

Manages the server lifecycle and provides the ComfyUI integration:

```python
class ModelManager:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def ensure_server(self, env_dir):
        """Start model server if not running."""
        if self._process is None or self._process.poll() is not None:
            self._start_server(env_dir)

    def request_unload(self, cache_key=None):
        """Send unload command to model server."""
        self._send({"command": "unload", "cache_key": cache_key})

    def shutdown(self):
        """Kill model server process."""
        self._send({"command": "shutdown"})
        self._process.wait(timeout=10)

    def register_with_comfyui(self):
        """Hook into ComfyUI's memory management."""
        # See Component 5 below
```

**3. Modified `LoadSAM3DBodyModel`**

```python
def load_model(self, model_path):
    # ... existing config creation ...

    # Ensure model server is running
    manager = ModelManager.get_instance()
    manager.ensure_server(env_dir=COMFY_ENV_DIR)

    # Pre-load model in server (non-blocking or blocking)
    manager.request_load(model_config)

    # Register with ComfyUI memory tracking
    manager.register_with_comfyui()

    return (model_config,)
```

**4. Modified `_load_sam3d_model()` in process nodes**

Instead of loading the model directly, the ephemeral workers connect to the
model server:

```python
def _load_sam3d_model(model_config):
    """Connect to persistent model server instead of loading directly."""
    server_socket = os.environ.get("SAM3D_MODEL_SERVER_SOCKET")
    if server_socket:
        # Connect to persistent server
        client = ModelServerClient(server_socket)
        client.send({"command": "load", "config": model_config})
        return client  # Used for inference requests
    else:
        # Fallback: direct loading (current behavior)
        return _load_sam3d_model_direct(model_config)
```

**5. ComfyUI Memory Management Hook**

```python
# In __init__.py or model_manager.py
import comfy.model_management as mm

_original_soft_empty_cache = mm.soft_empty_cache

def _patched_soft_empty_cache(force=False):
    """Extended cache flush that also unloads SAM3D subprocess model."""
    _original_soft_empty_cache(force=force)

    manager = ModelManager.get_instance()
    if manager.is_running():
        manager.request_unload()

mm.soft_empty_cache = _patched_soft_empty_cache
```

#### IPC Protocol

Communication between main process / workers and the model server uses JSON
over a Unix domain socket:

```
-> {"command": "load", "config": {"ckpt_path": "...", "device": "cuda", ...}}
<- {"status": "ok", "cache_key": "..."}

-> {"command": "infer", "cache_key": "...", "image_path": "/tmp/img.jpg",
    "bbox_threshold": 0.8, "inference_type": "full", ...}
<- {"status": "ok", "outputs": [...]}

-> {"command": "unload", "cache_key": null}  // null = unload all
<- {"status": "ok"}

-> {"command": "ping"}
<- {"status": "ok"}

-> {"command": "shutdown"}
<- {"status": "ok"}  // server exits
```

For large tensor results (vertices, joints, etc.), use shared memory blocks to
avoid serialization overhead, following the same pattern comfy_env uses
internally.

#### Pros

- Model stays loaded between calls (major performance improvement)
- Fine-grained unload: frees GPU memory without killing the process
- Can reload model quickly after unload (process still alive, deps imported)
- Integrates with ComfyUI's memory management
- Does not require modifying comfy_env

#### Cons

- Most complex option
- Custom IPC implementation to build and maintain
- Two subprocess types to manage (model server + comfy_env workers)
- Socket-based inference has serialization overhead (mitigated by shared memory)

---

### Option B: Kill-Process-on-Flush (Simple)

Keep the current architecture but add a mechanism to forcibly terminate any
comfy_env subprocess when ComfyUI requests a cache flush. Since model memory is
freed when the process exits, killing the process IS the unload.

#### Architecture

```
Main Process
  |-- Hook soft_empty_cache to kill SAM3D subprocesses
  |-- Track PIDs of comfy_env workers that loaded SAM3D models

comfy_env workers (unchanged)
  |-- Load model, run inference, exit normally
  |-- OR get killed early by the flush hook
```

#### Implementation

```python
# In __init__.py
import comfy.model_management as mm
import signal

_sam3d_worker_pids = set()

_original_soft_empty_cache = mm.soft_empty_cache

def _patched_soft_empty_cache(force=False):
    _original_soft_empty_cache(force=force)
    for pid in list(_sam3d_worker_pids):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    _sam3d_worker_pids.clear()

mm.soft_empty_cache = _patched_soft_empty_cache
```

#### Pros

- Very simple to implement
- No new IPC, no new subprocess management
- Works with current comfy_env architecture

#### Cons

- **Does not solve the performance problem** - model still reloads every call
- Killing workers during execution could corrupt results
- Limited: only useful if comfy_env workers become persistent in the future
- Race conditions between killing and normal shutdown

---

### Option C: Upstream comfy_env Persistent Worker Support

Contribute persistent worker support to `comfy_env` upstream. Workers would
stay alive between calls with their model cache intact, and accept a shutdown
signal for cache flushing.

#### Changes to comfy_env

```python
# In wrap.py - add persistent worker option
def _wrap_node_class(cls, env_dir, ..., persistent=False):
    if persistent:
        _worker_pool = {}

        @wraps(original)
        def proxy(self, **kwargs):
            key = env_dir
            if key not in _worker_pool or not _worker_pool[key].is_alive():
                _worker_pool[key] = _create_worker(...)
            worker = _worker_pool[key]
            return worker.call_method(...)

        # Expose shutdown for memory management
        cls._shutdown_worker = lambda: _worker_pool.pop(env_dir, None)?.shutdown()
    else:
        # Current ephemeral behavior
        ...
```

#### Configuration

```toml
# comfy-env.toml
[options]
persistent_workers = true
```

#### ComfyUI Hook

```python
# In __init__.py
def _on_cache_flush():
    for cls in [SAM3DBodyProcess, SAM3DBodyProcessAdvanced, ...]:
        if hasattr(cls, '_shutdown_worker'):
            cls._shutdown_worker()
```

#### Pros

- Cleanest architecture - works within comfy_env's design
- Benefits all comfy_env users, not just SAM3D
- Minimal code in this node pack
- Model persistence handled by worker process lifecycle

#### Cons

- Requires upstream comfy_env changes (may take time to merge)
- Less fine-grained than Option A (kills whole worker vs. targeted unload)
- Depends on external project's release cycle

---

## Recommendation

**Option A (Persistent Model Server)** is recommended for the following reasons:

1. **Solves both problems**: model persistence for performance AND controlled
   unloading for memory management.

2. **Self-contained**: no external dependencies to modify, no upstream PRs to
   wait for.

3. **Fine-grained control**: can unload the model while keeping the server
   process alive (fast reload since Python + deps are already imported).

4. **ComfyUI integration**: hooks into the memory manager so the model is
   treated as a first-class VRAM consumer.

Option C should be pursued in parallel as a longer-term improvement to
comfy_env, but the node pack shouldn't block on it.

## Implementation Phases

### Phase 1: Model Server Core

Create the persistent model server subprocess:
- `nodes/processing/model_server.py` - server with socket IPC
- `nodes/processing/model_client.py` - client library for workers
- Socket protocol for load/infer/unload/ping/shutdown
- Shared memory for tensor transfer (reuse comfy_env patterns)

### Phase 2: Node Integration

Modify existing nodes to use the model server:
- Update `_load_sam3d_model()` in `process.py` and `process_multiple.py`
- Update `LoadSAM3DBodyModel` in `load_model.py` to start/manage server
- Add `ModelManager` singleton in main process
- Maintain fallback to direct loading for compatibility

### Phase 3: ComfyUI Memory Integration

Hook into ComfyUI's memory management:
- Patch `soft_empty_cache` to trigger model unloading
- Track approximate VRAM usage for ComfyUI's memory accounting
- Handle edge cases (server crash, reconnection, concurrent access)

### Phase 4: Testing and Hardening

- Test model load/unload cycles
- Test concurrent workflow execution
- Test server crash recovery
- Test interaction with ComfyUI's memory pressure scenarios
- Benchmark: measure load time savings from persistence
- Benchmark: measure VRAM recovery on unload

## File Changes Summary

| File | Change |
|------|--------|
| `nodes/processing/model_server.py` | **New** - Persistent model server subprocess |
| `nodes/processing/model_client.py` | **New** - Socket client for workers |
| `nodes/processing/model_manager.py` | **New** - Main process server lifecycle manager |
| `nodes/processing/load_model.py` | **Modified** - Start server, register with ComfyUI |
| `nodes/processing/process.py` | **Modified** - Use model client instead of direct load |
| `nodes/processing/process_multiple.py` | **Modified** - Use model client instead of direct load |
| `__init__.py` | **Modified** - Initialize memory management hooks |
