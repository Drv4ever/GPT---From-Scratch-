import json
import os
import urllib.request

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel

from gpt2 import GPTModel, SimpleTokenizer, generate_text, END_OF_TEXT
from load_gpt2 import load_pretrained_gpt2_weights


# -----------------------------------------
# 1. Download instruction dataset (once)
# -----------------------------------------
DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
    "ch07/01_main-chapter-code/instruction-data.json"
)
DATA_FILE = "instruction-data.json"


def download_instruction_data():
    if os.path.exists(DATA_FILE):
        return
    print("Downloading instruction dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    print(f"Saved dataset to {DATA_FILE}")


# -----------------------------------------
# 2. Format each entry as a prompt
# -----------------------------------------
def format_input(entry):
    prompt = f"Below is an instruction that describes a task.\n\n### Instruction:\n{entry['instruction']}"
    if entry.get("input"):
        prompt += f"\n\n### Input:\n{entry['input']}"
    return prompt


# -----------------------------------------
# 3. PyTorch Dataset
# -----------------------------------------
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.encoded_texts = []
        for entry in data:
            full_text = f"{format_input(entry)}\n\n### Response:\n{entry['output']}"
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __len__(self):
        return len(self.encoded_texts)

    def __getitem__(self, index):
        return self.encoded_texts[index]


# -----------------------------------------
# 4. Pad each batch + mask padding in targets
# -----------------------------------------
def make_collate_fn(pad_token_id, ignore_index=-100, max_length=256):
    def collate_fn(batch):
        # Find the longest example in this batch (capped at max_length)
        batch_max_len = min(max(len(item) + 1 for item in batch), max_length)

        inputs_list = []
        targets_list = []

        for item in batch:
            # Add <|endoftext|> so the model learns when to stop answering
            tokens = item + [pad_token_id]
            tokens = tokens[:batch_max_len]

            # Pad shorter sequences in this batch to batch_max_len
            padded = tokens + [pad_token_id] * (batch_max_len - len(tokens))

            x = padded[:-1]
            y = padded[1:]

            # Keep the first <|endoftext|> target, mask extra padding with -100
            # so cross_entropy ignores it when calculating loss
            seen_first_pad = False
            masked_y = []
            for token_id in y:
                if token_id == pad_token_id:
                    if seen_first_pad:
                        masked_y.append(ignore_index)
                    else:
                        masked_y.append(token_id)
                        seen_first_pad = True
                else:
                    masked_y.append(token_id)

            inputs_list.append(torch.tensor(x, dtype=torch.long))
            targets_list.append(torch.tensor(masked_y, dtype=torch.long))

        return torch.stack(inputs_list), torch.stack(targets_list)

    return collate_fn


# -----------------------------------------
# 5. Ask the assistant a question
# -----------------------------------------
def ask_assistant(instruction, model, tokenizer, device, input_text="", max_new_tokens=60):
    model.eval()
    entry = {"instruction": instruction, "input": input_text}
    prompt = format_input(entry) + "\n\n### Response:\n"
    input_ids = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0).to(device)

    output_ids = generate_text(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        max_length=1024,
        temperature=0.7,
        top_k=40,
    )
    full_output = tokenizer.decode(output_ids[0].tolist())
    # Return only the assistant's answer after "### Response:"
    response = full_output.split("### Response:\n", 1)[-1]
    return response.split(END_OF_TEXT)[0].strip()


# -----------------------------------------
# 6. Fine-tune loop
# -----------------------------------------
def train_assistant(model, train_loader, val_loader, optimizer, num_epochs, device):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                ignore_index=-100,
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # Quick validation loss check
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = model(inputs)
                loss = nn.functional.cross_entropy(
                    logits.flatten(0, 1),
                    targets.flatten(),
                    ignore_index=-100,
                )
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. Load and split instruction data (85% train, 10% val, 5% test)
    download_instruction_data()
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    train_end = int(len(data) * 0.85)
    val_end = train_end + int(len(data) * 0.10)
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    print(f"Loaded {len(train_data)} train / {len(val_data)} val examples")

    # 2. Build DataLoaders
    tokenizer = SimpleTokenizer()
    pad_token_id = tokenizer.encode(END_OF_TEXT)[0]
    collate_fn = make_collate_fn(pad_token_id)

    train_loader = DataLoader(
        InstructionDataset(train_data, tokenizer),
        batch_size=8,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        InstructionDataset(val_data, tokenizer),
        batch_size=8,
        collate_fn=collate_fn,
    )

    # 3. Load pretrained GPT-2 (124M) into OUR GPTModel
    print("Loading pretrained GPT-2 (124M) weights...")
    hf_model = GPT2LMHeadModel.from_pretrained("gpt2")
    model = GPTModel(
        vocab_size=50257,
        emb_dim=768,
        max_length=1024,
        num_heads=12,
        num_layers=12,
        dropout=0.0,
        qkv_bias=True,
    )
    load_pretrained_gpt2_weights(model, hf_model)
    del hf_model

    # 4. Freeze early layers and unfreeze last 2 blocks + final_norm + out_head (faster on CPU)
    for param in model.parameters():
        param.requires_grad = False
    for block in model.blocks[-2:]:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True
    for param in model.out_head.parameters():
        param.requires_grad = True

    model.to(device)

    # 5. Train for 2 epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    train_assistant(model, train_loader, val_loader, optimizer, num_epochs=2, device=device)

    # 6. Save weights
    torch.save(model.state_dict(), "gpt2_assistant.pth")
    print("Saved assistant weights to gpt2_assistant.pth\n")

    # 7. Quick test on 2 instructions
    sample_questions = [
        "What is the capital of France?",
        "Rewrite the sentence in past tense: She walks to school.",
    ]
    for q in sample_questions:
        answer = ask_assistant(q, model, tokenizer, device)
        print(f"Q: {q}\nA: {answer}\n")
