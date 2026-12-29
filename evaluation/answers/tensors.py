"""Decode the quantised base or convert an adapter for llama.cpp."""
import sys
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from weights import verified, WORK
import json,re
NAMES = {
    "token_embd": "model.embed_tokens",
    "output": "lm_head",
    "output_norm": "model.norm",
    "attn_norm": "input_layernorm",
    "ffn_down": "mlp.down_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "attn_k": "self_attn.k_proj",
    "attn_q": "self_attn.q_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
}


def unpack():
    BASE = verified("released")
    target = WORK / "decoded"
    target.mkdir(exist_ok=False)
    for tensor in GGUFReader(BASE).tensors:
        name, kind = tensor.name.rsplit(".", 1)
        if name.startswith("blk."):
            _, layer, k = name.split(".")
            key = f"model.layers.{layer}.{NAMES[k]}.{kind}"
        else:
            key = f"{NAMES[name]}.{kind}"
        values = np.asarray(
            dequantize(tensor.data, tensor.tensor_type), dtype=np.float16
        )
        if not np.isfinite(values).all():
            raise ValueError(key)
        with (target / f"{key}.npy").open("xb") as f:
            np.save(f, values, allow_pickle=False)
        print(key, values.shape, flush=True)
        del values
def convert(path, destination):
    import gguf
    from safetensors.numpy import load_file

    cfg = json.loads((path / "adapter_config.json").read_text())
    if (cfg["r"], cfg["lora_alpha"], sorted(cfg["target_modules"])) != (
        8,
        16,
        ["q_proj", "v_proj"],
    ):
        raise ValueError("Unexpected adapter")
    tensors = load_file(path / "adapter_model.safetensors")
    if len(tensors) != 112 or destination.exists():
        raise ValueError("Incomplete adapter or output already exists")
    writer = gguf.GGUFWriter(destination, "qwen2")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", 16.0)
    for name in sorted(tensors):
        m = re.fullmatch(
            r"base_model\.model\.model\.layers\.(\d+)\.self_attn\.([qv])_proj\.lora_([AB])\.weight",
            name,
        )
        if not m:
            raise ValueError(name)
        layer, projection, part = m.groups()
        key = f"blk.{layer}.attn_{projection}.weight.lora_{part.lower()}"
        tensor = np.ascontiguousarray(tensors[name], dtype=np.float32)
        expected = (8, 1536) if part == "A" else (1536 if projection == "q" else 256, 8)
        if tensor.shape != expected or not np.isfinite(tensor).all():
            raise ValueError((name, tensor.shape))
        writer.add_tensor(key, tensor)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

if __name__ == "__main__":
    if sys.argv[1:] == ["unpack"]:
        unpack()
    elif sys.argv[1:] == ["convert"]:
        convert(WORK / "adapter", WORK / "workspace.gguf")
    else:
        raise SystemExit("use unpack or convert")
