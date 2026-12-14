# import torch 


# with open('input.txt', 'r', encoding='utf-8') as file:
#     text = file.read()
    

# #building the vocabulary 

# # we need to build a vocabulary so that neural network can understand the text. we will use the unique characters in the text to build the vocabulary.
# char = sorted(list(set(text)))
# vocab_size = len(char)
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






# #=======================================================================================================================

# import torch    #for tensor operations
# import torch.nn as nn   #Neural network layer and model classes
# from torch.nn import functional as F   #functions like softmax and cross enthrophy 

# torch.manual_seed(1337)   #for reproducibility

# class BigramLanguageModel(nn.Module):
#    def __init__(self, vocab_size):
#       super().__init__()
#       # each token directly reads off the logits for the next token from a lookup table
#       # nn.Embedding is a simple lookup table that stores embeddings of a fixed dictionary and size.
#       self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
#       # this is the look up table that will give us the logits for the next token given the current token

    
#  #forward method is used to predicte the next token using B the current token and if T is not none then we will use the targets to calculate the loss using cross enthrophys loss in F 
#  #  idx and target are the ids of the current token and the next token respectively. The shape of idx and target is (B, T) where B is the batch size and T is the time step. The logits are the raw predictions of the model before applying softmax. The loss is calculated using cross entropy loss which measures the difference between the predicted logits and the true targets. If targets is None, then we don't calculate the loss and return None for loss. 
#    def forward(self, idx, targets=None):  #B, T
#       logits = self.token_embedding_table(idx)  #B, T, C    c = vocab size
#       #MODEL YAHA PREDICTION SCORES BANATA HAI 

#       if targets is None:
#          loss = None
#       else:
#          B, T, C = logits.shape
#          logits_flat = logits.view(B * T, C)  # reshape the logits to be 2D
#          targets_flat = targets.view(B * T)
#          loss = F.cross_entropy(logits_flat, targets_flat)

#       return logits, loss

#    def generate(self, idx, max_new_tokens):
#       # idx, max_new_tokens -> (B, T) array of indices in the current context b - BATCH SIZE T - CURRENT SEQUENCE LENGHT 
#       for _ in range(max_new_tokens):

#          logits, loss = self(idx)  #get the logits and loss for the current context
#          # focus only on the last time step
#          logits = logits [:, -1, :]  # becomes (B, C)  #get the logits for the last time step only

#             # apply softmax to get probabilities
#          probs = F.softmax(logits, dim=-1)  # (B, C)  #apply softmax to get probabilities for the next token

#          idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)  #sample the next token from the probabilities
#          idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)  #append the next token to the context

#         return idx

# m = BigramLanguageModel(vocab_size)
# logits, loss = m(xb, yb)

# print(logits.shape)
# print(loss)

# print(decode(m.generate(
#     idx=torch.zeros((1, 1), dtype=torch.long),
#     max_new_tokens=100
# )[0].tolist()))
   

# ============================================================
# 1. IMPORTS AND DATASET LOADING
# ============================================================

from pyexpat import model

import torch
import torch.nn as nn
from torch.nn import functional as F


with open('input.txt', 'r', encoding='utf-8') as file:
    text = file.read()


# ============================================================
# 2. BUILDING THE VOCABULARY
# ============================================================

char = sorted(list(set(text)))
vocab_size = len(char)

print(''.join(char))
print(vocab_size)


# ============================================================
# 3. ENCODING AND DECODING
# ============================================================

stoi = {ch: i for i, ch in enumerate(char)}
itos = {i: ch for i, ch in enumerate(char)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

print(encode('hello world'))
print(decode(encode('hello world')))


# Character-level tokenization
# Modern GPT models commonly use subword tokenization.


# ============================================================
# 4. CONVERTING TEXT INTO PYTORCH TENSOR
# ============================================================

data = torch.tensor(encode(text), dtype=torch.long)

print(data.shape, data.dtype)
print(data[:1000])


# ============================================================
# 5. TRAINING AND VALIDATION SPLIT
# ============================================================

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]


# ============================================================
# 6. BLOCK SIZE AND INPUT-TARGET CREATION
# ============================================================

block_size = 8

x = train_data[:block_size]
y = train_data[1:block_size + 1]

for t in range(block_size):
    context = x[:t + 1]
    target = y[t]

    print(f"when input is {context} the target is {target}")


# ============================================================
# 7. CREATING BATCHES - get_batch()
# ============================================================

torch.manual_seed(1337)

batch_size = 4
block_size = 8


def get_batch(split):

    # Select training or validation data
    data = train_data if split == 'train' else val_data

    # Generate random starting indices
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Create input sequences
    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    # Create shifted target sequences
    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y


# Get a batch of training data
xb, yb = get_batch('train')

print('inputs:')
print(xb.shape)
print(xb)

print('targets:')
print(yb.shape)
print(yb)

print('---')

for b in range(batch_size):
    for t in range(block_size):

        context = xb[b, :t + 1]
        target = yb[b, t]

        print(
            f"when input is {context.tolist()} "
            f"the target is {target.item()}"
        )


# ============================================================
# 8. BIGRAM LANGUAGE MODEL
# ============================================================

torch.manual_seed(1337)


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        # Lookup table for next-token prediction
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def estimate_loss(self):
        out = {}
        self.model.eval()  # Set the model to evaluation mode 
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x,y = get_batch(split)
                logits, loss = self(x,y)    
                losses[k] = loss.item()
            out[split] = losses.mean()
        self.model.train()  # Set the model back to training mode
        return out
    


    # --------------------------------------------------------
    # FORWARD METHOD
    # --------------------------------------------------------

    def forward(self, idx, targets=None):

        # Convert input token IDs into prediction scores
        logits = self.token_embedding_table(idx)

        # If targets are unavailable, skip loss calculation
        if targets is None:
            loss = None

        else:

            B, T, C = logits.shape

            # Flatten logits: (B,T,C) -> (B*T,C)
            logits = logits.view(B * T, C)

            # Flatten targets: (B,T) -> (B*T)
            targets = targets.view(B * T)

            # Calculate cross entropy loss
            loss = F.cross_entropy(logits, targets)

        return logits, loss


    # --------------------------------------------------------
    # TEXT GENERATION
    # --------------------------------------------------------

    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Get predictions
            logits, loss = self(idx)

            # Select the last time step
            logits = logits[:, -1, :]

            # Convert logits into probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample the next token
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Append the new token to the sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ============================================================
# 9. CREATE MODEL AND CHECK INITIAL PREDICTIONS
# ============================================================

m = BigramLanguageModel(vocab_size)

logits, loss = m(xb, yb)  # when we execute this function it automatically calls the forward method of the class and return the logits and loss. The logits are the raw predictions of the model before applying softmax. The loss is calculated using cross entropy loss which measures the difference between the predicted logits and the true targets. If targets is None, then we don't calculate the loss and return None for loss.

print(logits.shape)
print(loss)


# ============================================================
# 10. GENERATE INITIAL TEXT
# ============================================================
 #providing initial context(0 dega) to the model and generating text based on that context.  and data type is in long 
generated = m.generate(
    idx=torch.zeros((1, 1), dtype=torch.long),
    max_new_tokens=100
)

print(decode(generated[0].tolist()))

      
#Create a pytorch optimizer to update the model parameters using stochastic gradient descent. The learning rate is set to 1e-3. The optimizer will adjust the weights of the model based on the computed gradients during backpropagation.
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

batch_size = 32
for steps in range(10000):
    xb,yb = get_batch('train')   # get a batch of training data 
    logits, loss = m(xb,yb)      #get the loss by implemeting forward method of the model
    optimizer.zero_grad(set_to_none=True) #main the previous gradient to zero so that it does not accumulate with the new gradient
    loss.backward()  #so it genrate a graph of loss steps and it go rback and calculate the gradient of loss with respect to the model parameters using backpropagation. This populates the .grad attributes of the model's parameters with the computed gradients.
    optimizer.step() # UPDATE THE MODEL PARAMETERS USING THE GRADIENTS COMPUTED IN THE PREVIOUS STEP. This step adjusts the model's weights based on the gradients calculated during backpropagation, effectively learning from the training data.

print(f"step {steps}: loss {loss.item()}")  


generated = m.generate(
    idx=torch.zeros((1, 1), dtype=torch.long),
    max_new_tokens=700
)

print(decode(generated[0].tolist()))


torch.manual_seed(42)

a = torch.tril(torch.ones(3,3))
a = a / torch.sum(a,dim=1,keepdim=True)
b = torch.randint(0,10,(3,1)).float()

c = a @ b

print('a=')
print(a)
print('--')
print('b=')
print(b)
print('--')
print('c=')
print(c)

torch.manual_seed(1337)
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)  # shape: (4, 8, 2)

# Weights matrix abhi bhi 2D hi banate hain!
wei = torch.tril(torch.ones(T, T))        # shape: (8, 8)
wei = wei / wei.sum(1, keepdim=True)      # shape: (8, 8)

# Seedha 2D matrix ko 3D tensor se multiply karo:
xbow2 = wei @ x  # (8, 8) @ (4, 8, 2) ---> (4, 8, 2)




# this is the code for calculating the mean of the previous time steps for each batch. We will use this to calculate the mean of the previous time steps for each batch. 
# We want x[b,t] = mean_{i<=t} x[b,i]

# xbow = torch.zeros((B,T,C))

# for b in range(B):
#     for t in range(T):
#         xprev = x[b,:t+1] # (t,C)
#         xbow[b,t] = torch.mean(xprev, 0)


#but this metohd is not optimal as O(n^2) so we will use another method called softmax


tril = torch.tril(torch.ones(3,3))
wei = torch.zeros(3,3)
wei = wei.masked_fill(tril==0, float('-inf'))
wei = F.softmax(wei, dim=-1)
xbow = wei @ x

torch.allclose(xbow, xbow2)


# here we basically for create a matric of shape (T,T) where T is the time step and we will fill the lower triangular part of the matrix with 1 and the upper triangular part with 0. then we will apply softmax to the matrix to get the weights for each time step. then we will multiply the weights with the input tensor to get the mean of the previous time steps for each batch.t,t

#VERSION 4

torch.manual_seed(1337)

B, T, C = 4, 8, 32

x = torch.randn(B,T,C)

head_size = 16

key   = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

k = key(x)    # (B, T, 16)
q = query(x)  # (B, T, 16)
wei = q @ k.transpose(-2, -1)  # (B, T, 16) @ (B, 16, T) ---> (B, T, T)

tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)

v = value(x)  # (B, T, 16)
out = wei @ v # (B, T, T) @ (B, T, 16) ---> (B, T, 16)
