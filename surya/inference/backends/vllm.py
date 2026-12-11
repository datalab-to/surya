"""vllm backend: spawns the vllm/vllm-openai docker image (VLLM_DOCKER_IMAGE).

MTP speculative decoding is on when the checkpoint ships an MTP head (VLLM_ENABLE_MTP=None, the default),
with VLLM_MTP_TOKENS speculative tokens.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

from openai import OpenAI

from surya.inference.backends.base import Backend, ServerHandle
from surya.inference.backends.openai_client import chat_completions_batch
from surya.inference.backends.spawn import (
    SpawnHandle,
    SpawnError,
    attach_or_spawn,
)
from surya.inference.schema import BatchInputItem, BatchOutputItem
from surya.logging import get_logger
from surya.settings import settings

logger = get_logger()


# 24GB baseline (re-tune for surya-2 once benchmarks land)
BASELINE_VRAM_GB = 24
BASELINE_MAX_BATCHED_TOKENS = 8192
BASELINE_MAX_NUM_SEQS = 32

GPU_VRAM_GB = {
    "b300": 270,
    "b200": 180,
    "h200": 141,
    "h100": 80,
    "a100-80": 80,
    "a100": 40,
    "a100-40": 40,
    "l40s": 48,
    "l40": 48,
    "a40": 48,
    "a6000": 48,
    "6000ada": 48,
    "a10": 24,
    "l4": 24,
    "5090": 32,
    "4090": 24,
    "3090": 24,
    "t4": 16,
}


def _gpu_settings(gpu: str) -> tuple[int, int]:
    vram = GPU_VRAM_GB.get(gpu)
    if vram is None:
        available = ", ".join(sorted(GPU_VRAM_GB.keys()))
        raise SpawnError(f"Unknown VLLM_GPU_TYPE {gpu!r}. Available: {available}")
    ratio = vram / BASELINE_VRAM_GB
    raw_tokens = BASELINE_MAX_BATCHED_TOKENS * ratio
    max_batched_tokens = max(1024, 2 ** math.floor(math.log2(raw_tokens)))
    max_num_seqs = max(8, (int(BASELINE_MAX_NUM_SEQS * ratio) // 8) * 8)
    return max_batched_tokens, max_num_seqs


def _checkpoint_has_mtp_head(checkpoint: str) -> bool:
    """True when the checkpoint's config declares an MTP head (Surya 2: num_nextn_predict_layers=1)."""
    cfg = None
    try:
        from huggingface_hub import hf_hub_download

        try:
            cfg_path = hf_hub_download(checkpoint, "config.json", local_files_only=True)
        except Exception:
            cfg_path = hf_hub_download(checkpoint, "config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
    except Exception as e:  # offline or a local path: try a local config.json
        local = os.path.join(checkpoint, "config.json")
        try:
            with open(local) as f:
                cfg = json.load(f)
        except Exception:
            logger.warning(f"Could not read config for MTP auto-detect ({e}); MTP off")
            return False
    if not isinstance(cfg, dict):
        return False
    sub = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    for c in (cfg, sub):
        for key in ("num_nextn_predict_layers", "mtp_num_hidden_layers"):
            v = c.get(key)
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return True
    return False


def _mtp_enabled() -> bool:
    if settings.VLLM_ENABLE_MTP is not None:
        return settings.VLLM_ENABLE_MTP
    has = _checkpoint_has_mtp_head(settings.SURYA_MODEL_CHECKPOINT)
    logger.info(
        f"VLLM_ENABLE_MTP auto: checkpoint {'has' if has else 'has no'} MTP head"
    )
    return has


def _resolve_container_runtime() -> str:
    """Resolve the container runtime binary (`docker` or `podman`)."""
    configured = settings.SURYA_CONTAINER_RUNTIME
    if configured:
        if os.path.isfile(configured):
            return configured
        found = shutil.which(configured)
        if found:
            return found
        raise SpawnError(
            f"SURYA_CONTAINER_RUNTIME={configured!r} not found in PATH."
        )
    for candidate in ("docker", "podman"):
        found = shutil.which(candidate)
        if found:
            return found
    raise SpawnError(
        "Neither docker nor podman binary found. Install Docker (https://docs.docker.com/get-docker/) "
        "or Podman (https://podman.io/) and ensure the runtime is available."
    )


def _resolve_docker_binary() -> str:
    """Backwards-compatible alias for _resolve_container_runtime()."""
    return _resolve_container_runtime()


def _runtime_kind(binary_path: str) -> str:
    name = Path(binary_path).name.lower()
    return "podman" if "podman" in name else "docker"


def _gpu_args(runtime_kind: str, gpus: str) -> List[str]:
    if runtime_kind == "podman":
        # Podman uses CDI (--device nvidia.com/gpu=...)
        devices = [g.strip() for g in gpus.split(",") if g.strip()]
        if not devices or devices == ["all"]:
            return ["--device", "nvidia.com/gpu=all", "--security-opt=label=disable"]
        args = ["--security-opt=label=disable"]
        for dev in devices:
            args.extend(["--device", f"nvidia.com/gpu={dev}"])
        return args
    return ["--runtime", "nvidia", "--gpus", f"device={gpus}"]


def _health_url(port: int) -> str:
    return f"http://{settings.SURYA_INFERENCE_HOST}:{port}"


def _openai_url(port: int) -> str:
    return f"http://{settings.SURYA_INFERENCE_HOST}:{port}/v1"


class VllmBackend(Backend):
    name = "vllm"

    # Cap auto-scaled client concurrency at the GPU-saturation knee. Measured
    # layout throughput on a B200 (max_num_seqs=240): 48→96 gives +28%, but
    # 96→240 only +5% — the GPU is compute-bound past ~96 concurrent, so extra
    # requests just queue while adding thread/connection overhead. Smaller GPUs
    # are bounded by their own (lower) max_num_seqs below this.
    MAX_AUTO_PARALLEL = 96

    def __init__(self):
        self.handle: Optional[ServerHandle] = None
        self._client: Optional[OpenAI] = None
        # Server concurrency capacity, set when the server is configured;
        # used to default client-side parallelism to the GPU's capability.
        self._max_num_seqs: int = 8

    def capacity(self) -> int:
        return self._max_num_seqs

    def _client_parallel(self) -> int:
        if settings.SURYA_INFERENCE_PARALLEL is not None:
            return settings.SURYA_INFERENCE_PARALLEL
        return min(self._max_num_seqs, self.MAX_AUTO_PARALLEL)

    def start(self) -> ServerHandle:
        if self.handle is not None:
            return self.handle

        # Best-effort server capacity for defaulting client concurrency, even
        # when attaching to an external server.
        try:
            self._max_num_seqs = _gpu_settings(settings.VLLM_GPU_TYPE)[1]
        except SpawnError:
            pass

        # If user pinned an external server, attach without spawning docker.
        if settings.SURYA_INFERENCE_URL:
            spawned = attach_or_spawn(
                backend=self.name,
                expected_model_name=settings.SURYA_MODEL_CHECKPOINT,
                spawn_fn=lambda port: SpawnHandle(
                    pid=None, cleanup_id="", cleanup_kind="docker"
                ),
                health_url_for=_health_url,
                openai_url_for=_openai_url,
                startup_timeout=settings.SURYA_INFERENCE_STARTUP_TIMEOUT,
            )
            self.handle = ServerHandle(
                base_url=spawned.base_url,
                model_name=spawned.model_name,
                spawned_by_us=spawned.spawned_by_us,
            )
            self._client = OpenAI(
                api_key=settings.VLLM_API_KEY, base_url=self.handle.base_url
            )
            return self.handle

        runtime_bin = _resolve_container_runtime()
        runtime_kind = _runtime_kind(runtime_bin)
        max_batched_tokens, max_num_seqs = _gpu_settings(settings.VLLM_GPU_TYPE)
        self._max_num_seqs = max_num_seqs

        def spawn_fn(port: int) -> SpawnHandle:
            container_name = f"surya-vllm-{port}"
            hf_cache = os.path.expanduser(settings.DOCKER_HF_CACHE_PATH)
            host_bind = settings.SURYA_INFERENCE_HOST or "127.0.0.1"
            cmd = [
                runtime_bin,
                "run",
                "--rm",
                "-d",
                "--name",
                container_name,
                *_gpu_args(runtime_kind, settings.VLLM_GPUS),
                "-v",
                f"{hf_cache}:/root/.cache/huggingface",
                "-p",
                f"{host_bind}:{port}:8000",
                "--ipc=host",
                settings.VLLM_DOCKER_IMAGE,
                "--model",
                settings.SURYA_MODEL_CHECKPOINT,
                "--no-enforce-eager",
                "--max-num-seqs",
                str(max_num_seqs),
                "--dtype",
                settings.VLLM_DTYPE,
                "--max-model-len",
                str(settings.VLLM_MAX_MODEL_LEN),
                "--max-num-batched-tokens",
                str(max_batched_tokens),
                "--gpu-memory-utilization",
                str(settings.VLLM_GPU_MEMORY_UTILIZATION),
                # Pages are distinct images, so the only shared prefix is the chat template's few
                # tokens. vllm/vllm-openai:v0.25.1 spells the off switch --no-enable-prefix-caching.
                "--enable-prefix-caching"
                if settings.VLLM_PREFIX_CACHING
                else "--no-enable-prefix-caching",
                "--mm-processor-kwargs",
                json.dumps({"min_pixels": 3136, "max_pixels": 6291456}),
                "--served-model-name",
                settings.SURYA_MODEL_CHECKPOINT,
            ]
            if settings.VLLM_MAMBA_SSM_CACHE_DTYPE:
                # The Gated DeltaNet state of the linear-attention layers (FP32 by default).
                cmd.extend(
                    ["--mamba-ssm-cache-dtype", settings.VLLM_MAMBA_SSM_CACHE_DTYPE]
                )
            if _mtp_enabled():
                spec_config = json.dumps(
                    {
                        "method": "mtp",
                        "num_speculative_tokens": settings.VLLM_MTP_TOKENS,
                    }
                )
                cmd.extend(["--speculative-config", spec_config])
            for extra in shlex.split(settings.VLLM_EXTRA_ARGS or ""):
                cmd.append(extra)
            logger.info(f"Spawning: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise SpawnError(
                    f"{runtime_kind} run failed: {result.stderr or result.stdout}"
                )
            return SpawnHandle(
                pid=None,
                cleanup_id=container_name,
                cleanup_kind="docker",
                runtime=runtime_kind,
            )

        spawned = attach_or_spawn(
            backend=self.name,
            expected_model_name=settings.SURYA_MODEL_CHECKPOINT,
            spawn_fn=spawn_fn,
            health_url_for=_health_url,
            openai_url_for=_openai_url,
            startup_timeout=settings.SURYA_INFERENCE_STARTUP_TIMEOUT,
        )
        self.handle = ServerHandle(
            base_url=spawned.base_url,
            model_name=spawned.model_name,
            spawned_by_us=spawned.spawned_by_us,
            cleanup_fn=getattr(spawned, "cleanup_fn", None),
        )
        self._client = OpenAI(
            api_key=settings.VLLM_API_KEY,
            base_url=self.handle.base_url,
        )
        return self.handle

    def stop(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        if self.handle is not None and self.handle.cleanup_fn is not None:
            try:
                self.handle.cleanup_fn()
            except Exception:
                pass
        self.handle = None
        self._client = None

    def generate(self, batch: List[BatchInputItem]) -> List[BatchOutputItem]:
        if self.handle is None or self._client is None:
            self.start()
        return chat_completions_batch(
            batch,
            client=self._client,
            model_name=self.handle.model_name,
            timeout=settings.SURYA_INFERENCE_TIMEOUT_SECONDS,
            max_workers=self._client_parallel(),
            request_logprobs_default=settings.SURYA_INFERENCE_LOGPROBS,
        )
