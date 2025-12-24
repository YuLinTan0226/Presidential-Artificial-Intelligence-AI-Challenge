import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import LoraConfig, get_peft_model
from datasets import load_dataset

MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct"

processor = AutoProcessor.from_pretrained(MODEL)

model = AutoModelForVision2Seq.from_pretrained(
    MODEL,
    load_in_4bit=True,
    torch_dtype=torch.float16,
    device_map="auto"
)

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora)
model.train()

dataset = load_dataset("json", data_files="train.jsonl")["train"]

def prep(x):
    return processor(
        images=x["image"],
        text=x["messages"],
        return_tensors="pt",
        padding=True
    )

dataset = dataset.map(prep)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

for epoch in range(4):
    for s in dataset:
        out = model(
            input_ids=s["input_ids"],
            pixel_values=s["pixel_values"],
            labels=s["input_ids"]
        )
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    print(f"Epoch {epoch+1} done")

model.save_pretrained("food_lora_5080")
