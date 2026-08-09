"""Micro-benchmark one SFT training step under different thread/seq settings."""

import os
import sys
import time

threads = int(sys.argv[1])
seq = int(sys.argv[2])
batch = int(sys.argv[3])

os.environ["OMP_NUM_THREADS"] = str(threads)
os.environ["MKL_NUM_THREADS"] = str(threads)

import torch

torch.set_num_threads(threads)

from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
model.train()

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
ids = torch.randint(0, 1000, (batch, seq))

# warmup
out = model(input_ids=ids, labels=ids)
out.loss.backward()
opt.step(); opt.zero_grad()

t0 = time.perf_counter()
N = 3
for _ in range(N):
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    opt.step(); opt.zero_grad()
dt = (time.perf_counter() - t0) / N
print(f"threads={threads} seq={seq} batch={batch}: {dt:.1f}s/step")
