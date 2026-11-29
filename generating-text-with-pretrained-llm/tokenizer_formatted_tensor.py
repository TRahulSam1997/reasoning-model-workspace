import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from reasoning_from_scratch.qwen3 import (
    download_qwen3_small,
    Qwen3Tokenizer,
    Qwen3Model,
    QWEN_CONFIG_06_B,
)

from scripts.get_device import get_device

download_qwen3_small(kind="base", tokenizer_only=True, out_dir="qwen3")

device = get_device()
# may have to remove the cpu bit here
device = torch.device("cpu") # Temp override for debugging

model = Qwen3Model(QWEN_CONFIG_06_B)
model.to(device)  # Ensures model weights and input tensors live on the same device
model.eval()      # Disables training-only behaviors like dropout

tokenizer_path = Path("qwen3") / "tokenizer-base.json"
tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_path)

prompt = "Explain large language models."
input_token_ids_list = tokenizer.encode(prompt)
print(f"Number of input tokens: {len(input_token_ids_list)}")

input_tensor = torch.tensor(input_token_ids_list) # this converts python list to pytorth tensor
input_tensor_fmt = input_tensor.unsqueeze(0)
input_tensor_fmt = input_tensor_fmt.to(device)

with torch.inference_mode():
    output_tensor = model(input_tensor_fmt)
output_tensor_fmt = output_tensor.squeeze(0)
print(f"Formatted Output tensor shape: {output_tensor_fmt.shape}")