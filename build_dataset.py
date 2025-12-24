import json
import os

BASE = "data/processed"
OUT = "train.jsonl"

def entry(path, label):
    answer = (
        "This food is good to eat. It looks fresh and safe."
        if label == "good"
        else
        "This food is not good to eat. It shows signs of spoilage."
    )

    return {
        "image": path.replace("\\", "/"),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Is this food good to eat?"}
                ]
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]
    }

with open(OUT, "w", encoding="utf-8") as f:
    for label in ["good", "bad"]:
        folder = os.path.join(BASE, label)
        for img in os.listdir(folder):
            if img.endswith(".jpg"):
                e = entry(f"{folder}/{img}", label)
                f.write(json.dumps(e) + "\n")

print("Dataset ready:", OUT)
