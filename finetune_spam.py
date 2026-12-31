import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel

from gpt2 import GPTModel, SimpleTokenizer, END_OF_TEXT
from load_gpt2 import load_pretrained_gpt2_weights
from prepare_dataset import SpamDataset


# -----------------------------------------
# 1. Measure accuracy on a DataLoader
# -----------------------------------------
def calc_accuracy(loader, model, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Use only the last token's logits to classify the whole message
            logits = model(inputs)[:, -1, :]
            predictions = torch.argmax(logits, dim=-1)

            correct += (predictions == labels).sum().item()
            total += labels.numel()

    return correct / total


# -----------------------------------------
# 2. Classify a single text message
# -----------------------------------------
def classify_text(text, model, tokenizer, max_length, device):
    model.eval()
    pad_token_id = tokenizer.encode(END_OF_TEXT)[0]

    ids = tokenizer.encode(text)[:max_length]
    ids = ids + [pad_token_id] * (max_length - len(ids))
    input_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
        label = torch.argmax(logits, dim=-1).item()

    return "SPAM" if label == 1 else "HAM (not spam)"


# -----------------------------------------
# 3. Fine-tune loop
# -----------------------------------------
def train_classifier(model, train_loader, val_loader, optimizer, num_epochs, device):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # Last token's logits -> shape: (batch_size, 2)
            logits = model(inputs)[:, -1, :]
            loss = nn.functional.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_acc = calc_accuracy(val_loader, model, device)
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f} - Val Acc: {val_acc * 100:.1f}%")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. Load datasets
    tokenizer = SimpleTokenizer()
    train_dataset = SpamDataset("train.csv", tokenizer)
    val_dataset = SpamDataset("validation.csv", tokenizer, max_length=train_dataset.max_length)
    test_dataset = SpamDataset("test.csv", tokenizer, max_length=train_dataset.max_length)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=8)
    test_loader = DataLoader(test_dataset, batch_size=8)

    # 2. Load pretrained GPT-2 (124M) into OUR GPTModel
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
    del hf_model  # free memory

    # 3. Freeze all weights first
    for param in model.parameters():
        param.requires_grad = False

    # 4. Replace output head: 50,257 words -> 2 classes (0=ham, 1=spam)
    model.out_head = nn.Linear(768, 2)

    # 5. Unfreeze only the last Transformer block + final LayerNorm (fast + effective)
    for param in model.blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True

    model.to(device)

    # 6. Train for 3 epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    train_classifier(model, train_loader, val_loader, optimizer, num_epochs=3, device=device)

    # 7. Final test accuracy on unseen test.csv
    test_acc = calc_accuracy(test_loader, model, device)
    print(f"\nTest Accuracy: {test_acc * 100:.1f}%")

    # 8. Save fine-tuned weights
    torch.save(model.state_dict(), "gpt2_spam.pth")
    print("Saved fine-tuned model to gpt2_spam.pth\n")

    # 9. Quick demo on 2 new messages
    samples = [
        "WINNER! You have won a FREE £1000 prize! Call 09061701461 now!",
        "Hey, are we still meeting for lunch at 1pm today?",
    ]
    for msg in samples:
        result = classify_text(msg, model, tokenizer, train_dataset.max_length, device)
        print(f"[{result}] {msg}")
