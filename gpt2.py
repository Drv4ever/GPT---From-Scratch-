import tiktoken
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# -----------------------------------------
# 1. Special tokens + GPT-2 tokenizer setup
# -----------------------------------------
END_OF_TEXT = "<|endoftext|>"
START_OF_SESSION = "<|startofsession|>"
END_OF_SESSION = "<|endofsession|>"

# Load the standard GPT-2 tokenizer
base = tiktoken.get_encoding("gpt2")

# Add our 2 custom session tokens at the end of its vocabulary
special_tokens = dict(base._special_tokens)
special_tokens[START_OF_SESSION] = base.n_vocab
special_tokens[END_OF_SESSION] = base.n_vocab + 1

encoding = tiktoken.Encoding(
    name="gpt2_sessions",
    pat_str=base._pat_str,
    mergeable_ranks=base._mergeable_ranks,
    special_tokens=special_tokens,
)


class SimpleTokenizer:
    def encode(self, text):
        return encoding.encode(text, allowed_special="all")

    def decode(self, ids):
        return encoding.decode(ids)

    def encode_session(self, text):
        return self.encode(START_OF_SESSION + text + END_OF_SESSION)


# -----------------------------------------
# 2. Dataset (sliding window of token IDs)
# -----------------------------------------
class GPTDataset(Dataset):
    def __init__(self, text, max_length, stride):
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be positive")

        tokenizer = SimpleTokenizer()
        token_ids = tokenizer.encode(text)

        self.inputs = []
        self.targets = []

        # Target is the same window shifted 1 token to the right
        for i in range(0, len(token_ids) - max_length, stride):
            x = token_ids[i : i + max_length]
            y = token_ids[i + 1 : i + max_length + 1]
            self.inputs.append(torch.tensor(x, dtype=torch.long))
            self.targets.append(torch.tensor(y, dtype=torch.long))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


# -----------------------------------------
# 3. DataLoader (groups samples into batches)
# -----------------------------------------
def create_dataloader(text, batch_size, max_length, stride):
    dataset = GPTDataset(text, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)


# -----------------------------------------
# 4. Input Embeddings (word + position)
# -----------------------------------------
class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, emb_dim, max_length):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(max_length, emb_dim)

    def forward(self, input_ids):
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device)

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)
        return token_vectors + position_vectors


# -----------------------------------------
# 5. Single-Head Causal Self-Attention
# -----------------------------------------
class SelfAttention(nn.Module):
    # YE RANDOMLY CREATE KARTA HAI WEIGHTED MATRIX OF RANDOM ENTRY
    def __init__(self, emb_dim, head_dim, max_length, dropout=0.1, qkv_bias=False):
        super().__init__()
        # Random weight matrices W_q, W_k, W_v (learned during training)
        self.query = nn.Linear(emb_dim, head_dim, bias=qkv_bias)
        self.key = nn.Linear(emb_dim, head_dim, bias=qkv_bias)
        self.value = nn.Linear(emb_dim, head_dim, bias=qkv_bias)

        # Randomly turns off some weights during training to avoid overfitting
        self.dropout = nn.Dropout(dropout)

        # Causal mask: 1 = can see, 0 = future word (hidden)
        mask = torch.tril(torch.ones(max_length, max_length))
        self.register_buffer("mask", mask)

    def forward(self, x):
        # x shape: (batch_size, seq_len, emb_dim)
        seq_len = x.shape[1]

        # Step 1: Multiply input x by W_q, W_k, W_v
        q = self.query(x)  # (batch_size, seq_len, head_dim)
        k = self.key(x)    # (batch_size, seq_len, head_dim)
        v = self.value(x)  # (batch_size, seq_len, head_dim)

        # Step 2: Attention formula -> Q @ K^T / sqrt(head_dim)
        scores = q @ k.transpose(-2, -1)
        scores = scores / (k.shape[-1] ** 0.5)

        # Step 3: Hide future words (set 0 positions to -inf)
        causal_mask = self.mask[:seq_len, :seq_len]
        scores = scores.masked_fill(causal_mask == 0, float("-inf"))

        # Step 4: Turn scores into percentages (0 to 1)
        weights = torch.softmax(scores, dim=-1)

        # Step 5: Apply dropout mask (active only during training)
        weights = self.dropout(weights)

        # Step 6: Weighted sum of Values
        return weights @ v


# -----------------------------------------
# 6. Multi-Head Attention
# -----------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, max_length, dropout=0.1, qkv_bias=False):
        super().__init__()
        if emb_dim % num_heads != 0:
            raise ValueError("emb_dim must be divisible by num_heads")

        # Split emb_dim equally across all heads
        head_dim = emb_dim // num_heads

        heads = []
        for _ in range(num_heads):
            heads.append(SelfAttention(emb_dim, head_dim, max_length, dropout, qkv_bias))
        self.heads = nn.ModuleList(heads)

        # Final layer to mix all heads together
        self.out_proj = nn.Linear(emb_dim, emb_dim)

    def forward(self, x):
        # Run each head separately
        outputs = []
        for head in self.heads:
            outputs.append(head(x))

        # Concatenate all head outputs side-by-side
        combined = torch.cat(outputs, dim=-1)
        return self.out_proj(combined)


# -----------------------------------------
# 7. Layer Normalization (from scratch)
# -----------------------------------------
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        # Learnable scale and shift (start at 1 and 0)
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        # Find mean and variance across the embedding dimension
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize to mean=0, variance=1, then scale and shift
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


# -----------------------------------------
# 8. FeedForward Network (MLP)
# -----------------------------------------
class FeedForward(nn.Module):
    def __init__(self, emb_dim, dropout=0.1):
        super().__init__()
        # Expand vector size 4x, apply GELU activation, then shrink back
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------------
# 9. Transformer Block
# -----------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, max_length, dropout=0.1, qkv_bias=False):
        super().__init__()
        self.norm1 = LayerNorm(emb_dim)
        self.attention = MultiHeadAttention(emb_dim, num_heads, max_length, dropout, qkv_bias)
        self.norm2 = LayerNorm(emb_dim)
        self.ff = FeedForward(emb_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Block 1: Attention + residual connection (shortcut)
        shortcut = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + shortcut

        # Block 2: FeedForward + residual connection (shortcut)
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x


# -----------------------------------------
# 10. Full GPT Model
# -----------------------------------------
class GPTModel(nn.Module):
    def __init__(
        self, vocab_size, emb_dim, max_length, num_heads, num_layers, dropout=0.1, qkv_bias=False
    ):
        super().__init__()
        self.embedding = InputEmbedding(vocab_size, emb_dim, max_length)
        self.dropout = nn.Dropout(dropout)

        # Stack multiple Transformer blocks one after another
        blocks = []
        for _ in range(num_layers):
            blocks.append(TransformerBlock(emb_dim, num_heads, max_length, dropout, qkv_bias))
        self.blocks = nn.Sequential(*blocks)

        # Final normalization and linear layer to predict next-token scores (logits)
        self.final_norm = LayerNorm(emb_dim)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.dropout(x)
        x = self.blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)  # (batch_size, seq_len, vocab_size)
        return logits


# -----------------------------------------
# 11. Generate Text (greedy decoding)
# -----------------------------------------
# How text generation works:
#   Step 1: Encode text prompt into token IDs (done before calling this)
#   Step 2: Pass token IDs to GPT -> get logits matrix (batch, seq_len, vocab_size)
#   Step 3: Take only the last token's row (the next word to predict)
#   Step 4: Convert logits into probabilities using softmax
#   Step 5: Pick the index of the largest probability (argmax) = next token ID,
#           append it, and later decode all token IDs back into text.
def generate_text(model, token_ids, max_new_tokens, max_length, temperature=0.0, top_k=None):
    for _ in range(max_new_tokens):
        # Keep only the last max_length tokens so it fits the model
        ids_cond = token_ids[:, -max_length:]

        # Step 2: GPT returns logits matrix (no gradient tracking needed)
        with torch.no_grad():
            logits = model(ids_cond)

        # Step 3: Get only the last token's logits (next word to predict)
        logits = logits[:, -1, :]

        # Optional Top-k filter: keep only the k highest-scoring tokens
        if top_k is not None:
            top_values, _ = torch.topk(logits, top_k)
            min_val = top_values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_val, float("-inf"), logits)

        if temperature > 0.0:
            # Lower temperature (<1) = safer, more predictable
            # Higher temperature (>1) = more creative, more random
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            # Step 4: Turn logits into probabilities using softmax
            probs = torch.softmax(logits, dim=-1)
            # Step 5: Pick index of the largest probability -> next token ID
            next_id = torch.argmax(probs, dim=-1, keepdim=True)

        # Append predicted token ID to the sequence and repeat
        token_ids = torch.cat((token_ids, next_id), dim=1)

    return token_ids


# -----------------------------------------
# 12. Text Generation Loss (Cross-Entropy)
# -----------------------------------------
# Measures how wrong the model's next-token predictions are:
#   - High loss  -> model is guessing randomly (untrained)
#   - Low loss   -> model predicts the right next token confidently
def calc_loss_batch(input_batch, target_batch, model):
    logits = model(input_batch)  # (batch_size, seq_len, vocab_size)

    # Flatten batch and sequence dims so cross_entropy can compare every token
    logits_flat = logits.flatten(0, 1)    # (batch_size * seq_len, vocab_size)
    targets_flat = target_batch.flatten() # (batch_size * seq_len,)

    loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
    return loss


# -----------------------------------------
# 13. Training Loop
# -----------------------------------------
def train_model(model, loader, optimizer, num_epochs, tokenizer=None, prompt=None, max_length=None):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for inputs, targets in loader:
            # 1. Clear old gradients from the previous step
            optimizer.zero_grad()

            # 2. Forward pass: compute loss for this batch
            loss = calc_loss_batch(inputs, targets, model)

            # 3. Backward pass: calculate how to adjust each weight
            loss.backward()

            # 4. Update model weights
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f}")

        # Print a sample generation after each epoch to watch it learn
        if tokenizer is not None and prompt is not None and max_length is not None:
            model.eval()
            start_ids = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)
            output_ids = generate_text(
                model,
                start_ids,
                max_new_tokens=15,
                max_length=max_length,
                temperature=0.8,
                top_k=25,
            )
            sample = tokenizer.decode(output_ids[0].tolist()).replace("\n", " ")
            print(f"  Sample: {sample}")


# -----------------------------------------
# 14. Save & Load Model Weights
# -----------------------------------------
def save_model(model, path="gpt2_mini.pth"):
    torch.save(model.state_dict(), path)
    print(f"Saved model weights to {path}")


def load_model(model, path="gpt2_mini.pth"):
    model.load_state_dict(torch.load(path, weights_only=True))
    print(f"Loaded model weights from {path}")
    return model


# -----------------------------------------
# Quick test + training demo
# -----------------------------------------
if __name__ == "__main__":
    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Use a small slice so training finishes quickly on CPU
    train_text = text[:5000]

    batch_size = 16
    max_length = 8
    emb_dim = 128
    num_heads = 4
    num_layers = 2
    num_epochs = 10

    tokenizer = SimpleTokenizer()
    prompt = "First Citizen:"

    loader = create_dataloader(train_text, batch_size=batch_size, max_length=max_length, stride=4)
    inputs, targets = next(iter(loader))

    model = GPTModel(
        vocab_size=encoding.n_vocab,
        emb_dim=emb_dim,
        max_length=max_length,
        num_heads=num_heads,
        num_layers=num_layers,
    )

    print("Initial loss:", calc_loss_batch(inputs, targets, model).item())

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    train_model(
        model,
        loader,
        optimizer,
        num_epochs=num_epochs,
        tokenizer=tokenizer,
        prompt=prompt,
        max_length=max_length,
    )

    save_model(model, "gpt2_mini.pth")


