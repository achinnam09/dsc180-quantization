from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, BatchEncoding
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from pathlib import Path
import torch
import json
import zipfile
from huggingface_hub import hf_hub_download


QKVs = {"query": [], "keys": [], "values": []}


def capture_attention(module, query, key, value, attention_mask, **kwargs):
    if module.layer_idx == len(QKVs["query"]):
        QKVs["query"].append(query.detach().cpu())
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("capture", capture_attention)

LONGBENCH_TASK = "multifieldqa_en"   # any task name from the dataset card
SAMPLE_INDEX = 0
MAX_CONTEXT_TOKENS = 4096            # keeps the saved Q/K/V tensors a manageable size


def load_longbench(task):
    zip_path = hf_hub_download(
        repo_id="zai-org/LongBench", filename="data.zip", repo_type="dataset"
    )
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if n.endswith(f"{task}.jsonl"))
        with z.open(member) as f:
            return [json.loads(line) for line in f]

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype="auto", device_map="auto", attn_implementation="capture")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")

assert tokenizer

sample = load_longbench(LONGBENCH_TASK)[SAMPLE_INDEX]

# Truncate the context from the middle (keep both ends), the same convention
# LongBench's own evaluation uses, so the question at the end is never cut off.
ids = tokenizer(sample["context"], add_special_tokens=False)["input_ids"]
if len(ids) > MAX_CONTEXT_TOKENS:
    half = MAX_CONTEXT_TOKENS // 2
    ids = ids[:half] + ids[-half:]
context = tokenizer.decode(ids)

chat = [
    {"role": "user", "content": f"{context}\n\nQuestion: {sample['input']}\nAnswer briefly."},
]

# Thinking mode off: we want the answer directly, the same prompt format used for generation.
inputs = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)
assert isinstance(inputs, BatchEncoding)
inputs.to(model.device)
print("prompt tokens:", inputs["input_ids"].shape[1])

with torch.no_grad():
    outputs = model(**inputs, use_cache=True)
    

for layer in outputs.past_key_values.layers:

    QKVs["keys"].append(layer.keys.cpu())
    QKVs["values"].append(layer.values.cpu())

output_dir = Path(__file__).resolve().parents[2] / "kv_snapshots"
output_dir.mkdir(exist_ok=True)

torch.save(
    QKVs,
    output_dir / "layer.pt",
)
print(f"Saved Q/K/V to {output_dir / 'layer.pt'}")