"""Saves the text part of a multimodal Gemma 3 checkpoint (4B, 12B, 27B) as a plain Gemma3ForCausalLM.

verl and vLLM then load it like any text-only model (no image processor, no vision tower). The tokenizer's end token
is set to <end_of_turn>, which ends every chat answer.
Usage: python scripts/gemma3_text_only.py models/gemma-3-4b-it models/gemma-3-4b-it-text
"""
import os
import shutil
import sys

import torch
from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3ForConditionalGeneration

src, dst = sys.argv[1], sys.argv[2]
full = Gemma3ForConditionalGeneration.from_pretrained(src, torch_dtype=torch.bfloat16)
config = full.config.text_config
config.architectures = ["Gemma3ForCausalLM"]
config.torch_dtype = torch.bfloat16

prefixes = ("model.language_model.", "language_model.model.")   # newer / older transformers layouts
state = {}
for name, tensor in full.state_dict().items():
    for prefix in prefixes:
        if name.startswith(prefix):
            state["model." + name[len(prefix):]] = tensor
state["lm_head.weight"] = full.get_output_embeddings().weight

with torch.device("meta"):
    text = Gemma3ForCausalLM(config)
missing, unexpected = text.load_state_dict(state, strict=False, assign=True)
missing = [m for m in missing if m != "lm_head.weight"]   # tied to the embeddings
if missing or unexpected:
    sys.exit(f"weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
text.tie_weights()
text.save_pretrained(dst, safe_serialization=True)

# A chat answer ends with <end_of_turn>, not <eos>: make it the tokenizer's end token, so that verl's rollout and
# response masks stop there (as verl does for gemma-2-2b-it in verl/utils/tokenizer.py)
AutoTokenizer.from_pretrained(src, eos_token="<end_of_turn>").save_pretrained(dst)
for name in ("generation_config.json", "chat_template.json", "chat_template.jinja"):
    if os.path.exists(os.path.join(src, name)) and not os.path.exists(os.path.join(dst, name)):
        shutil.copy(os.path.join(src, name), dst)
n = sum(t.numel() for t in text.parameters())
print(f"saved {dst}: {n / 1e9:.2f}B parameters, {config.num_hidden_layers} layers")
