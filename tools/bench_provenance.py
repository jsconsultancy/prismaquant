#!/usr/bin/env python3
"""bench_provenance.py — every bench result must carry its full context, or it
is not citable (Jason, 2026-07-04: "All bench should state versions and
details, otherwise they are worthless").

Modes:
  snapshot <out.json> [container]   capture the current serving context
  stamp <result.json> <snapshot.json>   embed `_provenance` into a result

Captured: date, host, kernel, NVIDIA driver, docker image repo@digest, full
serve argv, VLLM_* env, vLLM version, model dir + config.json sha256 +
weight-index sha256, hf_quant_config recipe fields, Model-Optimizer commit,
harness identifiers. A result with `_provenance` can be reproduced or
disqualified years later; one without is an anecdote."""
import hashlib, json, subprocess, sys
from datetime import datetime, timezone


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:
        return ""


def fhash(path, limit=1 << 24):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read(limit))
        return h.hexdigest()[:16]
    except Exception:
        return None


def snapshot(container="vllm-server"):
    img = sh(f"docker inspect {container} --format '{{{{.Config.Image}}}}'")
    digest = sh(f"docker inspect {img} --format '{{{{index .RepoDigests 0}}}}'") or \
             sh(f"docker inspect {img} --format '{{{{.Id}}}}'")
    argv = sh(f"docker inspect {container} --format '{{{{json .Args}}}}'")
    env = sh(f"docker inspect {container} --format '{{{{json .Config.Env}}}}'")
    envs = [e for e in (json.loads(env) if env else []) if e.split("=")[0].startswith(("VLLM_", "PYTORCH_", "TORCH_", "FLASHINFER", "KVSCALE"))]
    mounts = sh(f"docker inspect {container} --format '{{{{json .Mounts}}}}'")
    model_dir = None
    for m in (json.loads(mounts) if mounts else []):
        if "model" in m.get("Destination", ""):
            model_dir = m.get("Source")
    vllm_ver = sh(f"docker exec {container} python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null")
    snap = {
        "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": sh("hostname"),
        "kernel": sh("uname -r"),
        "nvidia_driver": sh("head -1 /proc/driver/nvidia/version").split("Module")[-1].strip()[:40],
        "boot_time": sh("uptime -s"),
        "container": container,
        "image": img, "image_digest": digest,
        "vllm_version": vllm_ver,
        "serve_argv": json.loads(argv) if argv else None,
        "env": envs,
        "model_dir": model_dir,
        "model_config_sha16": fhash(f"{model_dir}/config.json") if model_dir else None,
        "model_index_sha16": fhash(f"{model_dir}/model.safetensors.index.json") if model_dir else None,
        "modelopt_commit": sh("git -C /home/jason/Model-Optimizer rev-parse HEAD 2>/dev/null")[:12],
        "modelopt_dirty": bool(sh("git -C /home/jason/Model-Optimizer status --porcelain 2>/dev/null")),
        "teb_version": sh("tool-eval-bench --version 2>/dev/null || pip show tool-eval-bench 2>/dev/null | grep -i ^version"),
    }
    if model_dir:
        try:
            hq = json.load(open(f"{model_dir}/hf_quant_config.json"))
            snap["quant_algo"] = hq["quantization"].get("quant_algo")
            snap["kv_cache_quant_algo"] = hq["quantization"].get("kv_cache_quant_algo")
            snap["quant_producer"] = hq.get("producer")
        except Exception:
            pass
    return snap


def main():
    mode = sys.argv[1]
    if mode == "snapshot":
        out = sys.argv[2]
        container = sys.argv[3] if len(sys.argv) > 3 else "vllm-server"
        s = snapshot(container)
        json.dump(s, open(out, "w"), indent=1)
        print(f"snapshot -> {out} ({s['image']} vllm={s['vllm_version']})")
    elif mode == "stamp":
        res_p, snap_p = sys.argv[2], sys.argv[3]
        res = json.load(open(res_p))
        res["_provenance"] = json.load(open(snap_p))
        json.dump(res, open(res_p, "w"), indent=1)
        print(f"stamped {res_p}")
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
