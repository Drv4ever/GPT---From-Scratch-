import csv
import os
import random
import urllib.request
import zipfile

import torch
from torch.utils.data import Dataset, DataLoader

from gpt2 import SimpleTokenizer, END_OF_TEXT


# -----------------------------------------
# 1. Download the SMS Spam dataset (once)
# -----------------------------------------
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_PATH = "sms_spam_collection.zip"
EXTRACT_DIR = "sms_spam_collection"
RAW_FILE = os.path.join(EXTRACT_DIR, "SMSSpamCollection")


def download_dataset():
    if os.path.exists(RAW_FILE):
        return

    print("Downloading SMS Spam dataset...")
    urllib.request.urlretrieve(DATA_URL, ZIP_PATH)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)

    os.remove(ZIP_PATH)
    print(f"Saved dataset to {RAW_FILE}")


# -----------------------------------------
# 2. Load, balance, and split into CSVs
# -----------------------------------------
def prepare_splits(train_frac=0.7, val_frac=0.1, seed=42):
    ham = []
    spam = []

    with open(RAW_FILE, "r", encoding="utf-8") as f:
        for line in f:
            label, text = line.rstrip("\n").split("\t", 1)
            if label == "spam":
                spam.append((1, text))
            else:
                ham.append((0, text))

    print(f"Raw counts -> ham (0): {len(ham)}, spam (1): {len(spam)}")

    # Balance both classes so the model doesn't just guess "ham" every time
    rng = random.Random(seed)
    ham_balanced = rng.sample(ham, len(spam))
    balanced = ham_balanced + spam
    rng.shuffle(balanced)

    print(f"Balanced counts -> {len(ham_balanced)} ham + {len(spam)} spam = {len(balanced)} total")

    # Split: 70% train, 10% validation, 20% test
    train_end = int(len(balanced) * train_frac)
    val_end = train_end + int(len(balanced) * val_frac)

    splits = {
        "train.csv": balanced[:train_end],
        "validation.csv": balanced[train_end:val_end],
        "test.csv": balanced[val_end:],
    }

    for filename, rows in splits.items():
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "text"])
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows to {filename}")


# -----------------------------------------
# 3. PyTorch Dataset (tokenize + pad)
# -----------------------------------------
class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=None):
        if pad_token_id is None:
            pad_token_id = tokenizer.encode(END_OF_TEXT)[0]

        self.labels = []
        self.encoded_texts = []

        # Read rows from CSV and convert each message to token IDs
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.labels.append(int(row["label"]))
                self.encoded_texts.append(tokenizer.encode(row["text"]))

        # If no max_length given, use the longest message in this file
        if max_length is None:
            self.max_length = max(len(t) for t in self.encoded_texts)
        else:
            self.max_length = max_length

        # Truncate long messages and pad short ones with <|endoftext|>
        padded = []
        for tokens in self.encoded_texts:
            tokens = tokens[: self.max_length]
            tokens = tokens + [pad_token_id] * (self.max_length - len(tokens))
            padded.append(tokens)
        self.encoded_texts = padded

    def __len__(self):
        return len(self.encoded_texts)

    def __getitem__(self, index):
        x = torch.tensor(self.encoded_texts[index], dtype=torch.long)
        y = torch.tensor(self.labels[index], dtype=torch.long)
        return x, y


# -----------------------------------------
# Quick test
# -----------------------------------------
if __name__ == "__main__":
    download_dataset()
    prepare_splits()

    tokenizer = SimpleTokenizer()
    train_dataset = SpamDataset("train.csv", tokenizer)
    val_dataset = SpamDataset("validation.csv", tokenizer, max_length=train_dataset.max_length)
    test_dataset = SpamDataset("test.csv", tokenizer, max_length=train_dataset.max_length)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
    inputs, labels = next(iter(train_loader))

    print("\nMax sequence length:", train_dataset.max_length)
    print("Input batch shape:", inputs.shape)
    print("Label batch shape:", labels.shape)
    print("Sample labels:", labels.tolist())
