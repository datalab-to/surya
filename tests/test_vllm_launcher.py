"""The vllm launcher builds the container command: image tag, MTP flag, host binding, and Podman support."""

import json
from types import SimpleNamespace

from surya.inference.backends import vllm
from surya.settings import settings


def _argv(monkeypatch, has_mtp, runtime_bin="/usr/bin/docker"):
    captured = {}
    monkeypatch.setattr(settings, "SURYA_INFERENCE_URL", None)
    monkeypatch.setattr(settings, "SURYA_CONTAINER_RUNTIME", None)
    monkeypatch.setattr(settings, "VLLM_ENABLE_MTP", None)
    monkeypatch.setattr(vllm, "_checkpoint_has_mtp_head", lambda ckpt: has_mtp)
    monkeypatch.setattr(
        vllm.shutil,
        "which",
        lambda name: runtime_bin if name in runtime_bin else None,
    )
    monkeypatch.setattr(
        vllm.subprocess,
        "run",
        lambda cmd, **kw: captured.setdefault("cmd", cmd)
        and SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    def fake_attach(
        backend,
        expected_model_name,
        spawn_fn,
        health_url_for,
        openai_url_for,
        startup_timeout,
        **kw,
    ):
        spawn_fn(8123)
        return SimpleNamespace(
            base_url="http://x/v1", model_name=expected_model_name, spawned_by_us=True
        )

    monkeypatch.setattr(vllm, "attach_or_spawn", fake_attach)
    vllm.VllmBackend().start()
    return captured["cmd"]


def test_launcher_image_and_no_mtp(monkeypatch):
    cmd = _argv(monkeypatch, has_mtp=False)
    assert "vllm/vllm-openai:v0.25.1" in cmd
    assert "--speculative-config" not in cmd
    # Host-bound port mapping (#547, #548)
    assert "127.0.0.1:8123:8000" in cmd


def test_launcher_mtp_when_head_present(monkeypatch):
    cmd = _argv(monkeypatch, has_mtp=True)
    i = cmd.index("--speculative-config")
    assert json.loads(cmd[i + 1]) == {
        "method": "mtp",
        "num_speculative_tokens": settings.VLLM_MTP_TOKENS,
    }


def test_launcher_cache_defaults(monkeypatch):
    monkeypatch.setattr(settings, "VLLM_MAMBA_SSM_CACHE_DTYPE", None)
    monkeypatch.setattr(settings, "VLLM_PREFIX_CACHING", True)
    cmd = _argv(monkeypatch, has_mtp=False)
    assert "--enable-prefix-caching" in cmd
    assert "--no-enable-prefix-caching" not in cmd
    assert "--mamba-ssm-cache-dtype" not in cmd


def test_launcher_state_dtype_and_no_prefix_caching(monkeypatch):
    monkeypatch.setattr(settings, "VLLM_MAMBA_SSM_CACHE_DTYPE", "float16")
    monkeypatch.setattr(settings, "VLLM_PREFIX_CACHING", False)
    cmd = _argv(monkeypatch, has_mtp=False)
    assert cmd[cmd.index("--mamba-ssm-cache-dtype") + 1] == "float16"
    assert "--no-enable-prefix-caching" in cmd
    assert "--enable-prefix-caching" not in cmd


def test_gpu_settings_48gb_cards():
    assert vllm._gpu_settings("a6000") == vllm._gpu_settings("l40s") == (16384, 64)


def test_launcher_podman_fallback(monkeypatch):
    cmd = _argv(monkeypatch, has_mtp=False, runtime_bin="/usr/bin/podman")
    assert cmd[0] == "/usr/bin/podman"
    assert "--device" in cmd
    assert "nvidia.com/gpu=0" in cmd
    assert "--security-opt=label=disable" in cmd
