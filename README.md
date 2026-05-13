# ReSpinQuant vLLM Plugin

Optional vLLM runtime support for ReSpinQuant-style residual adapters.

This package registers a generic wrapper architecture,
`PrismaResidualAdapterForCausalLM`, that delegates to an artifact's original
vLLM model class and applies low-rank residual transitions at module paths
listed in `prisma_residual_adapters.json`.

The adapter applies:

```text
x -> x + (x @ U) @ V
```

It uses ordinary PyTorch/vLLM matmul execution. It does not add custom CUDA
kernels.

## Install

```bash
pip install git+https://github.com/RobTand/respinquant-vllm-plugin.git
```

For editable development:

```bash
git clone https://github.com/RobTand/respinquant-vllm-plugin.git
cd respinquant-vllm-plugin
pip install -e .[test]
pytest -q
```

## Load an Artifact

Artifacts must include:

- `config.json` with `architectures: ["PrismaResidualAdapterForCausalLM"]`
- `config.json` key `prisma_residual_adapter`
- `prisma_residual_adapters.json`
- adapter tensors referenced by the manifest, usually in
  `prisma-residual-adapters.safetensors`

Then run vLLM with the plugin enabled:

```bash
VLLM_PLUGINS=respinquant_residual_adapter python3 -m vllm.entrypoints.openai.api_server \
  --model /path/to/respin-artifact \
  --trust-remote-code
```

The package also registers a backwards-compatible entry point named
`prismaquant_residual_adapter`.

## Artifact Manifest

`prisma_residual_adapters.json` records the base architecture and adapter
insertion points:

```json
{
  "version": 1,
  "format": "low_rank_residual_delta",
  "base_architectures": ["Qwen3_5ForConditionalGeneration"],
  "adapters": [
    {
      "module_path": "language_model.model.layers.0",
      "adapter_id": "language_model_model_layers_0",
      "rank": 16,
      "mode": "residual_pair",
      "u_name": "prisma_residual_adapters.language_model_model_layers_0.u",
      "v_name": "prisma_residual_adapters.language_model_model_layers_0.v",
      "enabled": true
    }
  ]
}
```

`mode: "residual_pair"` transforms every tensor returned by a decoder layer.
That is the correct default for vLLM decoder layers that return
`(hidden_states, residual)`.

## Scope

This is a runtime plugin for research artifacts that need residual-basis
transitions. It is not a quantizer and it does not train rotations. PrismaQuant
or another export tool is responsible for rotating weights, writing the
manifest, and writing adapter tensors.

ReSpinQuant paper: https://arxiv.org/abs/2604.11080
