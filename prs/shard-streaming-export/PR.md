# Shard the streaming CB export instead of writing one monolithic `model.safetensors`

**Status:** prepared locally, NOT filed. Fork-only per standing policy.
**Repo:** PrismaQuant · **Touches:** `prismaquant/export_nvfp4_cb_streaming.py`

---

## The defect

`_StreamWriter.write()` (`export_nvfp4_cb_streaming.py:483`) builds **one** safetensors header over
every entry and streams them all into a single file:

```python
writer.write(
    out_dir / "model.safetensors",
    before_publish=_assert_source_coverage_before_publish,
)
```

For DeepSeek-V4-Flash-0731 that produces a **95.6 GB single file**. It cannot be loaded.

## Why a single file cannot be loaded, measured

vLLM's safetensors iterator opens one checkpoint file at a time and **closes it before moving to the
next**. Closing is what lets the kernel release that file's page cache. With one file, the file stays
open for the entire load and the cache is never released.

On a DGX Spark (GB10) this is fatal because the GPU is **unified memory** — page cache and device
allocations compete for the same physical pool. In-process sampling during a load
(`torch.cuda.mem_get_info` plus torch's own counters):

| t | `torch.memory_allocated` | `torch.memory_reserved` | device used |
|---|---|---|---|
| 6 s | 86.87 GB | 87.95 GB | 105.90 GB |
| 51 s | **86.87 GB** | **87.95 GB** | 118.95 GB |
| 105 s | **86.87 GB** | **87.95 GB** | **130.02 GB** |

Torch allocates the parameters once and **never grows**. The additional ~24 GB is entirely outside
torch — it is the page cache of the checkpoint read — and it exhausts the 130.60 GB pool, killing the
load about a quarter of the way through.

The same programme's own notes already recorded the working case
(`24-vLLM/docs/GRIDBOOK-ENCODER-NOTES.md` §14.2): a **98.47 GiB checkpoint in 5 shards** loaded on a
121.63 GiB Spark — *"memory oscillated to ~119 used mid-load (per-shard transient) … no OOM, no
livelock"* — because each shard's cache is released at its close.

Three artifacts, same box, same family:

| artifact | on-disk | shards | loads? |
|---|---|---|---|
| C16 (uniform CB) | 91.93 GiB | 23 | ✅ |
| HY3 / 295B | 98.47 GiB | 5 | ✅ |
| **graded CB (this exporter)** | **89.03 GiB** | **1** | ❌ |

The failing artifact is the **smallest of the three**. This is not a capacity problem; it is a
packaging one. Every upstream producer (`transformers`, `safetensors`, vLLM's own converters) shards
by default for exactly this reason — the source checkpoint here ships **48** shards.

## The change

Partition `self._entries` by cumulative byte size, write one file per group with its own header, and
emit the standard `model.safetensors.index.json`. Single-file output remains reachable by passing
`max_shard_bytes=0`, so nothing that depends on the old layout breaks.

```diff
--- a/prismaquant/export_nvfp4_cb_streaming.py
+++ b/prismaquant/export_nvfp4_cb_streaming.py
@@
-    def write(self, path: Path, *, before_publish=None) -> None:
+    DEFAULT_MAX_SHARD_BYTES = 5_000_000_000
+
+    def write(self, path: Path, *, before_publish=None,
+              max_shard_bytes: int | None = None) -> None:
+        """Write the planned tensors, SHARDED by default.
+
+        A single-file checkpoint keeps its one file open for the whole load, so
+        the reader never reaches a close() and the kernel never releases that
+        file's page cache. On unified-memory devices (GB10) that cache competes
+        with the weights themselves and the load dies. Sharding restores the
+        per-shard release point. `max_shard_bytes=0` forces the legacy single
+        file.
+        """
+        limit = (self.DEFAULT_MAX_SHARD_BYTES
+                 if max_shard_bytes is None else max_shard_bytes)
+        if limit <= 0:
+            return self._write_one(path, before_publish=before_publish)
+
+        groups, cur, cur_bytes = [], [], 0
+        for entry in self._entries:
+            nb = _nbytes(entry[1], entry[2])
+            if cur and cur_bytes + nb > limit:
+                groups.append(cur)
+                cur, cur_bytes = [], 0
+            cur.append(entry)
+            cur_bytes += nb
+        if cur:
+            groups.append(cur)
+
+        n = len(groups)
+        weight_map, total = {}, 0
+        all_entries = self._entries
+        try:
+            for i, group in enumerate(groups, 1):
+                shard = path.with_name(
+                    f"model-{i:05d}-of-{n:05d}.safetensors")
+                self._entries = group
+                # before_publish is a whole-assignment coverage assert; run it
+                # once, on the final shard, when every tensor has been emitted.
+                self._write_one(
+                    shard,
+                    before_publish=before_publish if i == n else None)
+                for name, dtype, shape, _, _ in group:
+                    weight_map[name] = shard.name
+                    total += _nbytes(dtype, shape)
+        finally:
+            self._entries = all_entries
+
+        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
+        (path.parent / "model.safetensors.index.json").write_text(
+            json.dumps(index, indent=2))
+        print(f"[export-cb-stream] wrote {n} shards + index", flush=True)
+
+    def _write_one(self, path: Path, *, before_publish=None) -> None:
         header: dict[str, dict] = {}
         off = 0
         for name, dtype, shape, _, _ in self._entries:
```

The body of the original `write()` becomes `_write_one()` unchanged — every existing guard (duplicate-
name assertion, the unbound-resume refusal, the `.tmp` aliasing refusal, span checks) still runs, now
per shard.

## Why 5 GB

Matches what the ecosystem emits and what was measured to work here: 5 shards for 98.47 GiB (§14.2)
and 23 for 91.93 GiB. Any bound well under the device pool restores the release point; 5 GB keeps the
shard count sane for a ~90 GiB artifact (~20 files).

## Test plan

1. **Unit:** plan a small synthetic assignment, write with `max_shard_bytes` forcing 3 shards; assert
   every tensor byte-identical to a `max_shard_bytes=0` write, `weight_map` covers exactly the tensor
   set, and `total_size` equals the sum of spans.
2. **Guard preservation:** duplicate-name and pre-existing-`.tmp` cases must still raise, per shard.
3. **Served:** load the sharded artifact and confirm device memory no longer climbs monotonically
   past the parameter total — the per-shard oscillation from §14.2 should reappear.

## Interim workaround (already applied to the affected artifact)

`shard_artifact.py` repacks an existing single-file export into shards + index by verbatim byte copy,
SHA-256-verifying every tensor against the source. It needs free space equal to the artifact, and it
never deletes the original. That unblocks the current artifact without re-running an ~8 h export, but
the exporter is where the fix belongs.
