"""Convert a local SLA Orbax params directory to FP32 LeRobot initialization weights."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PALI = "model.paligemma_with_expert.paligemma"
EXPERT = "model.paligemma_with_expert.gemma_expert"
VISION = f"{PALI}.model.vision_tower.vision_model"


def canonical_params(params):
    leaves = {}
    for name, array in params.items():
        name = name.removeprefix("params/").removesuffix("/value")
        if name in leaves:
            raise ValueError(f"Duplicate parameter {name}")
        leaves[name] = array
    return leaves


def converted_tensors(params):
    """Yield one PyTorch weight at a time. Stacked Flax layers are sliced before reading."""
    params = canonical_params(params)
    used = set()

    def read(key, *index):
        used.add(key)
        array = params[key]
        if index:
            array = array[index]
        return np.asarray(array, dtype=np.float32)

    def linear(source, target, *index):
        yield target + ".weight", read(source + "/kernel", *index).T
        yield target + ".bias", read(source + "/bias", *index)

    def norm(source, target, *index):
        yield target + ".weight", read(source + "/scale", *index)
        yield target + ".bias", read(source + "/bias", *index)

    img = "PaliGemma/img/"
    patch = VISION + ".embeddings.patch_embedding"
    yield patch + ".weight", read(img + "embedding/kernel").transpose(3, 2, 0, 1)
    yield patch + ".bias", read(img + "embedding/bias")
    yield VISION + ".embeddings.position_embedding.weight", read(img + "pos_embedding")[0]
    yield from norm(img + "Transformer/encoder_norm", VISION + ".post_layernorm")
    yield from linear(img + "head", PALI + ".model.multi_modal_projector.linear")
    block = img + "Transformer/encoderblock/"
    for i in range(params[block + "LayerNorm_0/scale"].shape[0]):
        layer = f"{VISION}.encoder.layers.{i}"
        for j in range(2):
            yield from norm(f"{block}LayerNorm_{j}", f"{layer}.layer_norm{j + 1}", i)
            yield from linear(f"{block}MlpBlock_0/Dense_{j}", f"{layer}.mlp.fc{j + 1}", i)
        for src, dst in (("query", "q"), ("key", "k"), ("value", "v"), ("out", "out")):
            name = f"{block}MultiHeadDotProductAttention_0/{src}"
            weight = read(name + "/kernel", i)
            matrix = (
                weight.reshape(-1, weight.shape[-1]) if src == "out" else weight.reshape(weight.shape[0], -1)
            )
            yield f"{layer}.self_attn.{dst}_proj.weight", matrix.T
            yield f"{layer}.self_attn.{dst}_proj.bias", read(name + "/bias", i).reshape(-1)

    llm = "PaliGemma/llm/"
    layer_path = llm + "layers/"
    table = read(llm + "embedder/input_embedding")
    yield PALI + ".model.language_model.embed_tokens.weight", table
    yield PALI + ".lm_head.weight", table
    # The action expert's unused vocabulary head has no Flax parameter.
    vocab_size = table.shape[0]
    del table
    yield (
        EXPERT + ".lm_head.weight",
        np.broadcast_to(np.float32(0), (vocab_size, params["action_in_proj/bias"].shape[0])),
    )

    def read_kernel(name, i):
        stem = layer_path + name
        lora_prefix = stem.removesuffix("w") if stem.endswith("/w") else stem + "_"
        a, b = lora_prefix + "lora_a", lora_prefix + "lora_b"
        weight = read(stem, i)
        if a in params or b in params:
            # Released Gemma LoRA uses alpha/rank = 1. For the output
            # projection SLA contracts BTNH,NHL -> BTL, then BTL,NLD -> BTD.
            right = read(b, i)
            if name.startswith("attn/attn_vec_einsum"):
                right = right.sum(axis=0)
            weight = weight + read(a, i) @ right
        return weight

    for suffix, target in (("", PALI + ".model.language_model"), ("_1", EXPERT + ".model")):
        depth = params[f"{layer_path}mlp{suffix}/linear"].shape[0]
        for i in range(depth):
            layer = f"{target}.layers.{i}"
            q = read_kernel(f"attn/q_einsum{suffix}/w", i)
            yield layer + ".self_attn.q_proj.weight", q.transpose(0, 2, 1).reshape(-1, q.shape[1])
            k, v = read_kernel(f"attn/kv_einsum{suffix}/w", i)
            for name, kv in (("k", k), ("v", v)):
                yield f"{layer}.self_attn.{name}_proj.weight", kv.transpose(0, 2, 1).reshape(-1, kv.shape[1])
            o = read_kernel(f"attn/attn_vec_einsum{suffix}/w", i)
            yield layer + ".self_attn.o_proj.weight", o.reshape(-1, o.shape[-1]).T
            gate, up = read_kernel(f"mlp{suffix}/gating_einsum", i)
            yield layer + ".mlp.gate_proj.weight", gate.T
            yield layer + ".mlp.up_proj.weight", up.T
            yield layer + ".mlp.down_proj.weight", read_kernel(f"mlp{suffix}/linear", i).T
            for src, dst in (
                ("pre_attention_norm", "input_layernorm"),
                ("pre_ffw_norm", "post_attention_layernorm"),
            ):
                norm_path = layer_path + src + suffix
                if suffix:
                    yield from linear(norm_path + "/Dense_0", f"{layer}.{dst}.dense", i)
                else:
                    yield f"{layer}.{dst}.weight", read(norm_path + "/scale", i)
        if suffix:
            yield from linear(llm + "final_norm_1/Dense_0", target + ".norm.dense")
        else:
            yield target + ".norm.weight", read(llm + "final_norm/scale")

    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        yield from linear(name, f"model.{name}")
    for name in ("fc1", "fc2", "vla_gate", "vggt_gate"):
        if name.startswith("fc") or f"align_projector/{name}/kernel" in params:
            yield from linear(f"align_projector/{name}", f"model.align_projector.{name}")
    if "align_projector/vlm_norm/scale" in params:
        yield from norm("align_projector/vlm_norm", "model.align_projector.vlm_norm")
    if unused := params.keys() - used:
        raise ValueError(f"Unmapped source parameters: {sorted(unused)}")


def convert_parameters(params):
    """Convert an in-memory parameter tree flattened with '/' separators."""
    return dict(converted_tensors(params))


def open_orbax(directory):
    import tensorstore as ts

    directory = Path(directory).resolve()
    metadata = json.loads((directory / "_METADATA").read_text())
    base = {"driver": "file", "path": str(directory)}
    arrays = {}
    for leaf in metadata["tree_metadata"].values():
        parts = [entry["key"] for entry in leaf["key_metadata"]]
        name = "/".join(parts)
        if parts[0] != "params":
            raise ValueError(f"Expected an Orbax params checkpoint, found {name}")
        arrays[name] = ts.open(
            {
                "driver": "zarr3" if metadata.get("use_zarr3") else "zarr",
                "kvstore": {"driver": "ocdbt", "base": base, "path": ".".join(parts)},
            },
            read=True,
            open=True,
        ).result()
    return canonical_params(arrays)


def write_weights(path, tensors):
    """Stream rows into one safetensors file without retaining the whole model in RAM."""
    from safetensors import safe_open

    header_bytes = 256 * 1024
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    with path.open("xb") as file:
        file.write(struct.pack("<Q", header_bytes))
        file.seek(8 + header_bytes)
        for key, array in tensors:
            if key in header:
                raise ValueError(f"Duplicate target {key}")
            end = offset + array.size * 4
            header[key] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, end]}
            rows = max(1, (16 << 20) // (4 * int(np.prod(array.shape[1:]))))
            for i in range(0, len(array), rows):
                block = np.ascontiguousarray(array[i : i + rows], dtype="<f4")
                if not np.isfinite(block).all():
                    raise ValueError(f"Non-finite parameter {key}")
                file.write(memoryview(block).cast("B"))
            offset = end
        encoded = json.dumps(header, separators=(",", ":")).encode()
        if len(encoded) > header_bytes:
            raise ValueError("Safetensors header exceeds the reserved size")
        file.seek(8)
        file.write(encoded.ljust(header_bytes, b" "))
    with safe_open(path, framework="np") as saved:
        if set(saved.keys()) != header.keys() - {"__metadata__"}:
            raise ValueError("Safetensors key verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params", type=Path, help="Directory containing _METADATA and manifest.ocdbt")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--chunk-size", type=int, default=50, help="Source action horizon (LIBERO-Plus uses 10)"
    )
    args = parser.parse_args()
    if args.output.exists() or args.chunk_size <= 0:
        parser.error("Supply a new output directory and a positive action horizon")
    params = open_orbax(args.params)
    config = {
        "type": "sla_pi05",
        "chunk_size": args.chunk_size,
        "n_action_steps": args.chunk_size,
        "max_action_dim": params["action_out_proj/bias"].shape[0],
        "vggt_dim": params["align_projector/fc2/bias"].shape[0] // 2,
        "vla_adapt_layers_align": "align_projector/vla_gate/kernel" in params,
        "vggt_adapt_layers_align": "align_projector/vggt_gate/kernel" in params,
        "use_vlm_norm": "align_projector/vlm_norm/scale" in params,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        export = Path(tmp) / "export"
        export.mkdir()
        write_weights(export / "model.safetensors", converted_tensors(params))
        (export / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        export.rename(args.output)


if __name__ == "__main__":
    main()
