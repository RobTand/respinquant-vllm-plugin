"""vLLM plugin for ReSpinQuant residual adapters."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from .manifest import (
    CONFIG_KEY,
    MANIFEST_FILENAME,
    PLUGIN_ARCHITECTURE,
    LowRankResidualAdapter,
    ResidualAdapterManifest,
    ResidualAdapterSpec,
    apply_adapter_to_output,
    infer_hidden_size_from_config,
    make_identity_manifest,
    patch_config_for_residual_adapter,
)

__all__ = [
    "CONFIG_KEY",
    "MANIFEST_FILENAME",
    "PLUGIN_ARCHITECTURE",
    "LowRankResidualAdapter",
    "PrismaResidualAdapterForCausalLM",
    "ResidualAdapterManifest",
    "ResidualAdapterSpec",
    "apply_adapter_to_output",
    "infer_hidden_size_from_config",
    "make_identity_manifest",
    "patch_config_for_residual_adapter",
    "register",
]


def _cfg_get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _model_path_from_vllm_config(vllm_config) -> Path | None:
    model_config = getattr(vllm_config, "model_config", None)
    for key in ("model", "model_path"):
        value = getattr(model_config, key, None)
        if isinstance(value, str) and value:
            return Path(value)
    return None


def _load_manifest(vllm_config) -> ResidualAdapterManifest:
    hf_config = vllm_config.model_config.hf_config
    cfg = _cfg_get(hf_config, CONFIG_KEY)
    if cfg is None:
        return ResidualAdapterManifest(version=1, base_architectures=(), adapters=())
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()
    manifest_file = _cfg_get(cfg, "manifest_file", MANIFEST_FILENAME)
    model_path = _model_path_from_vllm_config(vllm_config)
    if model_path is not None:
        path = model_path / str(manifest_file)
        if path.is_file():
            return ResidualAdapterManifest.load(path)
    base = tuple(str(x) for x in (_cfg_get(cfg, "base_architectures", ()) or ()))
    return ResidualAdapterManifest(version=1, base_architectures=base, adapters=())


def _hidden_size_from_hf_config(hf_config) -> int:
    for key in ("hidden_size", "d_model", "n_embd"):
        value = _cfg_get(hf_config, key)
        if isinstance(value, int) and value > 0:
            return value
    for key in ("text_config", "language_model_config", "llm_config"):
        nested = _cfg_get(hf_config, key)
        if nested is not None:
            try:
                return _hidden_size_from_hf_config(nested)
            except ValueError:
                pass
    raise ValueError("could not infer residual adapter hidden size")


def _base_architectures(vllm_config, manifest: ResidualAdapterManifest) -> list[str]:
    if manifest.base_architectures:
        return list(manifest.base_architectures)
    hf_config = vllm_config.model_config.hf_config
    cfg = _cfg_get(hf_config, CONFIG_KEY, {}) or {}
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()
    arch = _cfg_get(cfg, "base_architectures", ()) or ()
    return [str(x) for x in arch]


def _is_plugin_architecture(architectures) -> bool:
    if isinstance(architectures, str):
        return architectures == PLUGIN_ARCHITECTURE
    return PLUGIN_ARCHITECTURE in set(architectures or ())


def _base_architectures_from_model_config(model_config) -> list[str]:
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return []
    cfg = _cfg_get(hf_config, CONFIG_KEY, {}) or {}
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()
    arch = _cfg_get(cfg, "base_architectures", ()) or ()
    if isinstance(arch, str):
        return [arch]
    return [str(x) for x in arch]


def _patch_model_registry_interfaces(registry) -> None:
    """Report base-model vLLM capabilities while resolving to this wrapper."""

    if getattr(registry, "_respinquant_residual_adapter_patched", False):
        return
    original_inspect_model_cls = registry.inspect_model_cls

    def inspect_model_cls(architectures, model_config):
        if _is_plugin_architecture(architectures):
            base_architectures = _base_architectures_from_model_config(model_config)
            if base_architectures:
                return original_inspect_model_cls(base_architectures, model_config)
        return original_inspect_model_cls(architectures, model_config)

    registry.inspect_model_cls = inspect_model_cls
    registry._respinquant_residual_adapter_patched = True


def _patch_multimodal_registry(model_registry) -> None:
    """Let multimodal processors come from the wrapped base model class."""

    try:
        from vllm.multimodal import MULTIMODAL_REGISTRY
    except Exception:
        return

    mm_registry = MULTIMODAL_REGISTRY
    if getattr(mm_registry, "_respinquant_residual_adapter_patched", False):
        return
    original_get_model_cls = mm_registry._get_model_cls

    def _get_model_cls(model_config):
        hf_config = getattr(model_config, "hf_config", None)
        architectures = getattr(hf_config, "architectures", None) or []
        if _is_plugin_architecture(architectures):
            base_architectures = _base_architectures_from_model_config(model_config)
            if base_architectures:
                model_cls, _ = model_registry.resolve_model_cls(
                    base_architectures,
                    model_config,
                )
                return model_cls
        return original_get_model_cls(model_config)

    mm_registry._get_model_cls = _get_model_cls
    mm_registry._respinquant_residual_adapter_patched = True


class PrismaResidualAdapterForCausalLM(nn.Module):
    """Generic residual-adapter wrapper around an existing vLLM model class."""

    supports_mrope = True

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        from vllm import ModelRegistry

        self.vllm_config = vllm_config
        self.manifest = _load_manifest(vllm_config)
        base_architectures = _base_architectures(vllm_config, self.manifest)
        if not base_architectures:
            raise RuntimeError(
                "PrismaResidualAdapterForCausalLM requires "
                "prisma_residual_adapter.base_architectures in config.json"
            )
        if PLUGIN_ARCHITECTURE in base_architectures:
            raise RuntimeError("residual adapter base architecture cannot be itself")

        base_cls, resolved_arch = ModelRegistry.resolve_model_cls(
            base_architectures,
            vllm_config.model_config,
        )
        self.base_architecture = resolved_arch
        self.inner = base_cls(vllm_config=vllm_config, prefix=prefix)

        hidden_size = _hidden_size_from_hf_config(vllm_config.model_config.hf_config)
        self.adapters = nn.ModuleDict()
        self._adapter_specs_by_weight: dict[str, tuple[str, str]] = {}
        self._attach_adapters(hidden_size)
        if hasattr(self.inner, "make_empty_intermediate_tensors"):
            self.make_empty_intermediate_tensors = (
                self.inner.make_empty_intermediate_tensors
            )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            modules = self.__dict__.get("_modules", {})
            inner = modules.get("inner")
            if inner is not None and hasattr(inner, name):
                return getattr(inner, name)
            raise exc

    def _attach_adapters(self, hidden_size: int) -> None:
        modules = dict(self.inner.named_modules())
        for spec in self.manifest.adapters:
            if not spec.enabled:
                continue
            module = modules.get(spec.module_path)
            if module is None:
                raise RuntimeError(
                    f"residual adapter insertion point not found: {spec.module_path}"
                )
            adapter = LowRankResidualAdapter(hidden_size, int(spec.rank))
            self.adapters[spec.adapter_id] = adapter
            if spec.u_name:
                self._adapter_specs_by_weight[spec.u_name] = (spec.adapter_id, "u")
            if spec.v_name:
                self._adapter_specs_by_weight[spec.v_name] = (spec.adapter_id, "v")

            def hook(_module, _inputs, output, *,
                     adapter_id=spec.adapter_id, mode=spec.mode):
                return apply_adapter_to_output(self.adapters[adapter_id], output,
                                               mode=mode)

            module.register_forward_hook(hook)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.inner.embed_input_ids(input_ids, *args, **kwargs)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs):
        return self.inner(input_ids=input_ids, positions=positions, **kwargs)

    def compute_logits(self, *args, **kwargs):
        return self.inner.compute_logits(*args, **kwargs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loaded_adapters: set[str] = set()

        def base_weights():
            for name, tensor in weights:
                target = self._adapter_specs_by_weight.get(name)
                if target is None:
                    yield name, tensor
                    continue
                adapter_id, attr = target
                param = getattr(self.adapters[adapter_id], attr)
                if param is None:
                    continue
                param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
                loaded_adapters.add(f"adapters.{adapter_id}.{attr}")

        loaded = {
            name if name.startswith("inner.") else f"inner.{name}"
            for name in self.inner.load_weights(base_weights())
        }
        loaded.update(loaded_adapters)
        return loaded

    def get_input_embeddings(self, *args, **kwargs):
        if hasattr(self.inner, "get_input_embeddings"):
            return self.inner.get_input_embeddings(*args, **kwargs)
        raise AttributeError("wrapped model does not implement get_input_embeddings")

    def get_mrope_input_positions(self, *args, **kwargs):
        return self.inner.get_mrope_input_positions(*args, **kwargs)


def register():
    from vllm import ModelRegistry

    _patch_model_registry_interfaces(ModelRegistry)
    _patch_multimodal_registry(ModelRegistry)
    ModelRegistry.register_model(
        PLUGIN_ARCHITECTURE,
        "respinquant_vllm_plugin:PrismaResidualAdapterForCausalLM",
    )
