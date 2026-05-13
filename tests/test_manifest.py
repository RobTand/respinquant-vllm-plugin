import json

import torch

from respinquant_vllm_plugin import (
    CONFIG_KEY,
    MANIFEST_FILENAME,
    PLUGIN_ARCHITECTURE,
    LowRankResidualAdapter,
    ResidualAdapterSpec,
    apply_adapter_to_output,
    infer_hidden_size_from_config,
    make_identity_manifest,
    patch_config_for_residual_adapter,
)


def test_patch_config_preserves_base_architecture():
    config = {"architectures": ["ToyForCausalLM"], "hidden_size": 8}
    manifest = make_identity_manifest(config, ["model.layers.0"], rank=0)

    patched = patch_config_for_residual_adapter(config, manifest)

    assert patched["architectures"] == [PLUGIN_ARCHITECTURE]
    assert patched[CONFIG_KEY]["base_architectures"] == ["ToyForCausalLM"]
    assert patched[CONFIG_KEY]["manifest_file"] == MANIFEST_FILENAME
    assert CONFIG_KEY not in config


def test_manifest_round_trip(tmp_path):
    manifest = make_identity_manifest(
        {"architectures": ["ToyForCausalLM"], "hidden_size": 8},
        ["model.layers.0", "model.layers.1"],
        rank=2,
    )
    path = tmp_path / MANIFEST_FILENAME
    manifest.write(path)
    payload = json.loads(path.read_text())

    assert payload["base_architectures"] == ["ToyForCausalLM"]
    assert payload["adapters"][1]["v_name"] == (
        "prisma_residual_adapters.model_layers_1.v"
    )


def test_rank_zero_adapter_is_identity():
    adapter = LowRankResidualAdapter(hidden_size=4, rank=0)
    x = torch.randn(2, 3, 4)

    assert adapter(x) is x


def test_low_rank_adapter_math():
    adapter = LowRankResidualAdapter(hidden_size=2, rank=1)
    with torch.no_grad():
        adapter.u.copy_(torch.tensor([[1.0], [2.0]]))
        adapter.v.copy_(torch.tensor([[3.0, 4.0]]))
    x = torch.tensor([[[5.0, 7.0]]])

    expected = x + (x @ adapter.u) @ adapter.v
    assert torch.allclose(adapter(x), expected)


def test_residual_pair_output_transforms_hidden_and_residual():
    adapter = LowRankResidualAdapter(hidden_size=2, rank=1)
    with torch.no_grad():
        adapter.u.copy_(torch.tensor([[1.0], [0.0]]))
        adapter.v.copy_(torch.tensor([[0.5, 0.0]]))
    hidden = torch.tensor([[2.0, 3.0]])
    residual = torch.tensor([[4.0, 5.0]])

    out_hidden, out_residual = apply_adapter_to_output(
        adapter,
        (hidden, residual),
        mode="residual_pair",
    )

    assert torch.allclose(out_hidden, adapter(hidden))
    assert torch.allclose(out_residual, adapter(residual))


def test_residual_adapter_spec_from_dict_fills_weight_names():
    spec = ResidualAdapterSpec.from_dict({
        "module_path": "model.layers.0",
        "rank": 2,
    })

    assert spec.u_name == "prisma_residual_adapters.model_layers_0.u"
    assert spec.v_name == "prisma_residual_adapters.model_layers_0.v"


def test_infer_nested_hidden_size():
    assert infer_hidden_size_from_config({"text_config": {"hidden_size": 16}}) == 16
