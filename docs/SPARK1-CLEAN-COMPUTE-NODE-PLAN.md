# Spark-1 Clean-Compute-Node Plan — offload support containers to free the serve path

*2026-07-13. Status: **PLAN — awaiting Jason review.** Owner: Jason. Trigger: the 2×Spark Hy3
serve hit a vLLM engine-ready timeout because Spark-1 loads far slower than Spark-2.*

## 1. Root cause

During the 2-node TP=2 serve of `hy3-hq-v1`, **Spark-1 (rank 0) took 675 s to load the model
vs Spark-2's ~200 s.** vLLM's `VLLM_ENGINE_READY_TIMEOUT_S` defaults to **600 s**, so the driver
gave up waiting for the engine and raised `shm_broadcast … RuntimeError: cancelled` (a startup
timeout, NOT an OOM — both nodes stayed memory-healthy).

The 3.4× slowdown is **CPU/IO contention**: the model load is dominated by the CPU-bound NVFP4→Marlin
weight repack, and Spark-1 is also running three support containers that Spark-2 is not. Spark-2 is a
clean compute node → fast; Spark-1 is doing double duty → slow.

**Band-aid already applied:** `VLLM_ENGINE_READY_TIMEOUT_S=1800` on both ray containers (survives the
675 s load). This plan is the durable fix: make Spark-1 a clean compute node like Spark-2.

## 2. What's on Spark-1 (from `docker inspect`, 2026-07-13)

| Container | Image | Data to migrate | Host coupling | Verdict |
|---|---|---|---|---|
| **open-webui** | `ghcr.io/open-webui/open-webui:main` (ports 3000/8080) | one named volume `open-webui` → `/app/backend/data` (chats, users, settings) | none — only `OPENAI_API_BASE_URLS=http://host.docker.internal:8082/v1` | **✅ move to NUC — easy & safe** |
| **litellm** + **litellm-postgres** | `postgres:16` + a `litellm` container | pg data dir `~/.litellm-postgres-data` (`POSTGRES_DB=litellm`) | none (host net) | **⚠️ verify → retire or migrate** — 9router (on the NUC) replaced LiteLLM per infra notes; containers still present |
| **dgx-dashboard** | `dgx-dashboard` (host net) | `~/.dgx-dashboard` (small app data) | **HEAVY** — binds `/var/run/docker.sock`, `/usr/bin/nvidia-smi`, `~/bench`, `~/.cache/huggingface/hub`, litellm config/pg dir, and svelte **source** files (runs a **dev server**) | **❌ can't naively move** — it monitors *this* host; dev-mode is a CPU hog |

Key detail: **dgx-dashboard reads Spark-1's LOCAL nvidia-smi + docker.sock + bench dir.** Moving it to
the NUC would make it monitor the NUC (no GPU), not the Sparks. It is structurally tied to the host it
watches. It also runs a **vite dev server** (`dev-server.js` + source bind-mounts, not a prod build) —
that hot-reload server is the biggest single CPU contributor.

## 3. The plan (phased)

### Phase 0 — DONE (band-aid)
- `VLLM_ENGINE_READY_TIMEOUT_S=1800` added to `ray_head.sh` + `ray_worker.sh` env. Keeps the serve
  working today regardless of load speed.

### Phase 1 — the real fix (low effort, high payoff)
1. **open-webui → NUC.**
   - Stop it on Spark-1. Migrate the volume: `docker run --rm -v open-webui:/from -v $PWD:/to alpine
     tar czf /to/open-webui.tgz -C /from .` → scp to NUC → restore into a fresh `open-webui` volume there.
   - Launch on the NUC (which already hosts the bench dashboard :8888 and 9router — it's the infra box).
   - Repoint `OPENAI_API_BASE_URLS` from `host.docker.internal:8082` to the DGX serve endpoint over the
     LAN/Tailscale (e.g. `http://192.168.108.246:8082/v1`, or route via 9router).
   - **Rollback:** keep the Spark-1 volume until the NUC instance is verified. UI-only downtime.
2. **litellm stack → verify then retire (most likely) or migrate.**
   - Verify nothing live routes through it: check 9router config (the live router), confirm open-webui
     points at `:8082` (it does, not litellm), grep for any consumer of `litellm:4000`/the pg.
   - If stale → `docker stop litellm litellm-postgres && docker rm` on Spark-1 (reclaims CPU + RAM +
     the pg data dir). Archive `~/.litellm-postgres-data` first.
   - If still used → `pg_dump` → restore on NUC pg, move the litellm proxy container to the NUC, repoint
     its `DATABASE_URL` + whatever calls it.
3. **dgx-dashboard → neutralize in place (it can't leave Spark-1).** Pick one:
   - **(a) Quick:** rebuild it as a **production** SvelteKit build (drop `dev-server.js`, serve the
     compiled output). Removes the hot-reload CPU hog while keeping local GPU/docker/bench access.
   - **(b) Proper (separate project):** re-architect to a **central NUC dashboard** that scrapes BOTH
     Sparks remotely (node-exporter / SSH / docker-API-over-TLS + a small metrics agent on each Spark).
     Better for the 2-node cluster long-term, but a real build.

### Phase 2 — belt-and-suspenders (regardless of the above)
- A **pre-serve hook**: before a model load, `docker stop` any heavy non-serving containers on the
  target compute node; restart them after the serve is up (or after the bench). Makes either Spark a
  clean compute node on demand. Trivial to add to the serve wrapper.

## 4. Expected outcome
After Phase 1, Spark-1 loads in ~200 s like Spark-2, and the engine-ready timeout becomes irrelevant
(can revert to default or keep 1800 s as headroom). The dashboard is the only component structurally
bound to Spark-1; prod-mode (3a) + the Phase-2 stop-during-serve hook removes its impact without moving it.

## 5. Safety / rollback
- All three are **UI/infra services with zero model-serving role** — fully stop/restartable.
- open-webui + litellm migrations are **data moves** (volume tar / `pg_dump`) with **keep-the-original**
  rollback until the NUC copy is verified.
- dgx-dashboard carries **no data risk** (it's a monitor); worst case a prod-build hiccup → revert to the
  dev container.
- **Do NOT run any of this while a serve is loading** — moving/stopping containers mid-load disturbs the
  run. Execute between serve/bench cycles.

## 6. Open decisions for Jason
- **D1:** open-webui — move to NUC now, or just stop-during-serve? (Recommend move — it's the easy win.)
- **D2:** litellm stack — confirm stale and retire, or is something still using it? (Recommend verify → retire.)
- **D3:** dgx-dashboard — quick prod-mode rebuild (3a) now, or invest in the central-NUC re-architecture (3b)? (Recommend 3a now, 3b later as its own task.)
- **D4:** keep `VLLM_ENGINE_READY_TIMEOUT_S=1800` permanently as headroom, or revert to 600 once Spark-1 is clean?
