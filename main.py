# import torch 


# with open('input.txt', 'r', encoding='utf-8') as file:
#     text = file.read()
    

# #building the vocabulary 

# # we need to build a vocabulary so that neural network can understand the text. we will use the unique characters in the text to build the vocabulary.
# char = sorted(list(set(text)))
# vocabulary_size = len(char)
# print(''.join(char))
# print(vocabulary_size)

# stoi = {ch:i for i,ch in enumerate(char)}
# itos = {i:ch for i,ch in enumerate(char)}   


# encode = lambda ss: [stoi[c] for c in ss]
# decode = lambda l: ''.join([itos[i] for i in l])

# print(encode('hello world'))
# print(decode(encode('hello world')))

# #this is character level tokenization . modern gpt use word level tokenization 
 

# #converting regular list to pytorch tensor to feed into neural network. we will use long tensor because we are dealing with integers.
# data = torch.tensor(encode(text), dtype=torch.long)

# print(data.shape, data.type)

# print(data[:1000])

# #now we will split the data into training and validation set. we will use 90% of the data for training and 10% for validation 

# n = int(0.9*len(data))


# train_data = data[:n]
# val_data = data[n:]

# # blocksize -> size of context window 

# #fundamental code for training model 

# block_size = 8

# x = train_data[:block_size]
# y = train_data[1:block_size+1]

# for t in range(block_size):
#     context = x[:t+1]
#     target = y[t]
#     print(f"when input is {context} the target is {target}")


# # batch_size
# # torch.randint()
# # torch.stack()
# # Batch dimension (B)
# # Time dimension (T)

# # Creating Batches — get_batch()
# #
# torch.manual_seed(1337)

# batch_size = 4
# block_size = 8

# def get_batch(split):
#     data = train_data if split == 'train' else val_data   
#     ix = torch.randint(len(data) - block_size, (batch_size,)) #get random indices for the batch
#     x = torch.stack([data[i:i+block_size] for i in ix]) # create a batch of inputs
#     y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # create a batch of targets with a shift of 1
#     return x, y

# xb,yb = get_batch('train') #execute the function to get a batch of data

# print('inputs:')
# print(xb.shape)
# print(xb)

# print('targets:')
# print(yb.shape)
# print(yb)   

# print('---')

# for b in range(batch_size):      #how many batches we have
#     for t in range(block_size):  #no of sequences in each batch to execute parallelly
#         context = xb[b,:t+1]
#         target = yb[b,t]

#         print(f"when input is {context.tolist()} the target is {target.item()}")





import os
import urllib.request
import torch
import torch.nn as nn
from torch.nn import functional as F

# ==============================================================================
# 1. HYPERPARAMETERS (Model ka size aur training settings)
# ==============================================================================
batch_size = 32        # Ek saath kitne sentences (sequences) GPU/CPU par process honge
block_size = 64        # Context window: model ek baar mein kitne pichle characters dekhega
max_iters = 2000       # Total training steps (zyada acche result ke liye 5000 kar sakte ho)
eval_interval = 250    # Har 250 steps baad train aur val loss print hoga
learning_rate = 3e-4   # Optimizer ki learning speed
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # GPU mile toh GPU, warna CPU
eval_iters = 50        # Loss ka accurate average nikalne ke liye kitne batches check karein
n_embd = 128           # Har character ko kitne numbers (vector size) se represent karenge
n_head = 4             # Multi-Head Attention mein kitne parallel heads honge (128 / 4 = 32 per head)
n_layer = 4            # Kitne Transformer Blocks (Nx) ek ke upar ek lagayenge
dropout = 0.2          # Overfitting rokne ke liye 20% neurons randomly off karenge
# ==============================================================================

torch.manual_seed(1337)
print(f"Running on device: {device}")

# ==============================================================================
# 2. DATASET DOWNLOAD AUR TOKENIZER (Characters <-> Numbers)
# ==============================================================================
# Agar 'input.txt' nahi hai toh Tiny Shakespeare dataset download kar lo
if not os.path.exists('input.txt'):
    print("Dataset download ho raha hai...")
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    urllib.request.urlretrieve(url, 'input.txt')

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Dataset ke saare unique characters nikal kar dictionary (vocab) banao
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Character se integer (stoi) aur integer se character (itos) mapping
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]          # String -> List of integers
decode = lambda l: ''.join([itos[i] for i in l]) # List of integers -> String

# Poore text ko tensor mein badal kar 90% Train aur 10% Validation mein baanto
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# ==============================================================================
# 3. DATA LOADER (Random batches banane ke liye)
# ==============================================================================
def get_batch(split):
    # Train ya Val data mein se random chunks uthao
    data_source = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_source) - block_size, (batch_size,))
    x = torch.stack([data_source[i:i+block_size] for i in ix])       # Input context (B, T)
    y = torch.stack([data_source[i+1:i+block_size+1] for i in ix])   # Target agla character (B, T)
    x, y = x.to(device), y.to(device)
    return x, y

# Loss check karne ka helper function (bina gradients calculate kiye)
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()  # Model ko evaluation mode mein daalo (dropout band)
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train() # Wapas training mode on karo
    return out

# ==============================================================================
# 4. SINGLE HEAD OF SELF-ATTENTION (Q, K, V aur Causal Masking)
# ==============================================================================
class Head(nn.Module):
    """ Ek single Self-Attention head """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # Mere paas kya info hai
        self.query = nn.Linear(n_embd, head_size, bias=False)  # Main kya dhoondh raha hoon
        self.value = nn.Linear(n_embd, head_size, bias=False)  # Match hone par kya data dunga
        # Lower triangular matrix (future tokens ko block karne ke liye)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # 1. Attention scores (affinities) nikalo aur sqrt(head_size) se scale karo
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)

        # 2. Future tokens ko -inf se mask karo taaki cheating na ho
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        # 3. PEHLA SOFTMAX: Scores ko percentages (weights) mein badlo
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        wei = self.dropout(wei)

        # 4. Values ke saath weighted aggregation karo
        v = self.value(x)  # (B, T, head_size)
        out = wei @ v      # (B, T, head_size)
        return out

# ==============================================================================
# 5. MULTI-HEAD ATTENTION (Kai saare attention graphs ek saath parallel mein)
# ==============================================================================
class MultiHeadAttention(nn.Module):
    """ Multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)  # Sab heads ka output mix karne ke liye
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Saare heads ke outputs ko side-by-side (last dimension par) jodo
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

# ==============================================================================
# 6. FEED FORWARD NETWORK (Attention ke baad har token ka akele sochna)
# ==============================================================================
class FeedForward(nn.Module):
    """ Simple neural network layer jisme width 4 guna phailti hai """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 7. TRANSFORMER BLOCK (Communication + Computation + Add & Norm)
# ==============================================================================
class Block(nn.Module):
    """ Transformer block: pehle baat-cheet (Attention), phir sochna (FeedForward) """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)  # Communication
        self.ffwd = FeedForward(n_embd)                  # Computation
        self.ln1 = nn.LayerNorm(n_embd)                  # Pre-Norm 1
        self.ln2 = nn.LayerNorm(n_embd)                  # Pre-Norm 2

    def forward(self, x):
        # 'x + ...' Residual Connection (express highway) hai
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# ==============================================================================
# 8. POORA GPT LANGUAGE MODEL
# ==============================================================================
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # Har character aur har position ke liye embedding lookup tables
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # Nx Transformer Blocks ek ke upar ek
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)              # Final LayerNorm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # Final Linear layer (vocab scores ke liye)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Token meaning + Position tag jodo
        tok_emb = self.token_embedding_table(idx)                                # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, C)
        x = tok_emb + pos_emb                                                    # (B, T, C)

        # Saare Transformer blocks se guzaro
        x = self.blocks(x)                                                       # (B, T, C)
        x = self.ln_f(x)                                                         # (B, T, C)
        logits = self.lm_head(x)                                                 # (B, T, vocab_size)

        # Agar targets diye hain (training ke waqt), toh Cross-Entropy Loss nikalo
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # Naya text likhne ka loop (ek-ek character karke)
        for _ in range(max_new_tokens):
            # Context window (block_size) se zyada purana text trim karo
            idx_cond = idx[:, -block_size:]
            # Model se predictions (logits) nikalo
            logits, _ = self(idx_cond)
            # Sirf aakhiri character ke baad kya aayega us par focus karo
            logits = logits[:, -1, :]  # (B, vocab_size)
            # DOOSRA SOFTMAX: Raw scores ko probabilities mein badlo
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)
            # Probability ke hisaab se agla character sample (pick) karo
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # Naye character ko sentence ke end mein jod do
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx

# ==============================================================================
# 9. TRAINING LOOP AUR TEXT GENERATION TEST
# ==============================================================================
model = GPTLanguageModel().to(device)
print(f"Total Model Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

# AdamW Optimizer set karo
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("\nTraining shuru ho rahi hai...")
for iter in range(max_iters):
    # Har eval_interval par progress check karo
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"Step {iter:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}")
   # this is backward propogation step where we calculate the gradients and update the weights of the model
    # Ek batch data lo -> Forward pass -> Loss -> Backpropagation -> Weights update
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Training ke baad model se 400 naye characters generate karwao!
print("\n--- MODEL KA GENERATED OUTPUT ---")
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # Ek blank starting token (0)
generated_indices = model.generate(context, max_new_tokens=400)[0].tolist()
print(decode(generated_indices))

# Feed Forward aur Add & Norm ke baare mein kahane 

#"Transformer block mein Self-Attention ke baad do main components hote hain: 
# Feed Forward aur Add & Norm. 
# Self-Attention mein saare words aapas mein baat karke context share karte hain, 
# jabki Feed Forward layer mein har word independently us context ko process karke patterns nikalta hai
#  — bilkul group discussion ke baad self-study karne jaisa. Aur Add & Norm stability ke liye hai: 
# Add (Residual connection) original data ko seedha aage pass karta hai taaki deep layers mein information lose na ho
# , aur Norm (LayerNorm) values ko ek balanced range mein rakhta hai taaki training stable rahe."
