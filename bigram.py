"""
Bigram language model, predicts next char given current char.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

device = 'mps' if torch.mps.is_available() else 'cpu'
torch.manual_seed(42)

batch_size = 32 # num seq in parallel
block_size = 8 # max context length
max_iters = 3000
#max_iters = 3
eval_interval = 300
lr = 1e-2
eval_iters = 200


# load data
with open('data/shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}  # TODO: str to int
itos = {i: c for i, c in enumerate(chars)}  # TODO: int to str
encode = lambda s: [stoi[c] for c in s]  # TODO: str -> List[int]
decode = lambda l: "".join([itos[i] for i in l])  # TODO: List[int] -> str
data = torch.tensor(encode(text), dtype=torch.long)

# split into train/val sets
n = int(0.9 * vocab_size)
train_data = data[:n]  # TODO
val_data = data[n:]  # TODO

print(f"Data loaded. Total characters: {len(text)}")
print(f"Vocab size: {vocab_size}")
print(f"First 100 characters: {text[:100]}")


# Data loading function
def get_batch(split):
    # generate small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


class Head(nn.Module):
    """ Single self-attention head """
    
    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(vocab_size, head_size, bias=False)
        self.key = nn.Linear(vocab_size, head_size, bias=False)
        self.value = nn.Linear(vocab_size, head_size, bias=False)
        self.head_size = head_size
        # register buffer for causal mask (constant, not a parameter)
        self.register_buffer('tril', torch.tril(torch.ones(block_size,block_size)))

    def softmax(self, logits, dim=-1):
        # logits shape (B,T,C)
        return torch.exp(logits)/torch.sum(torch.exp(logits), dim=dim, keepdim=True)

    def forward(self, x):
        B,T,C = x.shape
        q = self.query(x)  # (B,T,head_size)
        k = self.key(x)
        v = self.value(x)

        wei = q @ k.transpose(-2,-1)
        wei /= (self.head_size ** .5)
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        # wei = self.softmax(wei, dim=-1)
        wei = F.softmax(wei, dim=-1)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """ Multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, vocab_size)

    def forward(self, x):
        # x shape: (B,T,vocab_size)
        # head(x): (B,T,head_size)
        # out: list[(B,T,head_size) * num_heads]
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        return out


class FeedForward(nn.Module):
    """ MLP: linear -> ReLU -> linear """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        # x: (B,T,n_embd)
        return self.net(x)

class Block(nn.Module):
    """Single MHA transformer block"""

    def __init__(self, n_embd, num_heads):
        super().__init__()
        self.head_size = n_embd // num_heads
        self.attn = MultiHeadAttention(num_heads, self.head_size)
        self.mlp = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class TransformerLangaugeModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        n_embd = vocab_size
        num_heads = 4
        # x ~ (batch_size, block_size, n_embd)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            Block(n_embd, num_heads),
        )
        self.layernorm = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B,T,n_embd)
        pos_emb = self.position_embedding_table(idx)  # (T,n_embd)
        x = tok_emb + pos_emb  # (B,T,n_embd)
        # for block in self.blocks:
        #     x = block(x)
        x = self.blocks(x)
        x = self.layernorm(x)
        logits = self.head(x)

        # loss
        if targets is None:  # inference
            loss = None
        else:
            B,T,C = logits.shape
            logits_flat = logits.view(B*T,C)
            targets_flat = targets.view(B*T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        """generate new tokens autoregressively"""
        # idx ~ (B,T) where T grows each iteration
        for _ in range(max_new_tokens):
            idx_condensed = idx[:, -block_size:]  # (B,min(T,block_size))
            # get preds
            logits, loss = self.forward(idx_condensed)  # (B,min(T,block_size),vocab_size) , None/()
            # focus on only last time step
            logits = logits[:, -1, :]  # (B,1,vocab_size)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B,1)
            # append token
            idx = torch.cat((idx, idx_next), dim=-1)

        return idx








# Simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size, head_size=16):
        super().__init__()
        # create embedding table
        # Each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)  # vocab -> d_model
        # add position embedding table
        self.position_embedding_table = nn.Embedding(block_size, vocab_size)
        # attention
        self.head_size = head_size
        self.query = nn.Linear(vocab_size, self.head_size, bias=False)
        self.key = nn.Linear(vocab_size, self.head_size, bias=False)
        self.value = nn.Linear(vocab_size, self.head_size, bias=False)
        self.proj = nn.Linear(self.head_size, vocab_size)

    def softmax(self, logits, dim=-1):
        return torch.exp(logits)/torch.exp(logits).sum(dim, keepdim=True)

    def forward(self, idx, targets=None):
        # idx is (B, T) tensor of indices
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # TODO: self.token_embedding_table(idx) -> (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T,C)
        # combine (broadcasts pos_emb along along batch dimension)
        x = tok_emb + pos_emb  # (B,T,C)
        # add causal mask
        # wei = torch.tril(torch.ones(T,T).to(device))
        # wei = wei / wei.sum(dim=1, keepdim=True)  # normalize rows for mean
        # x = wei @ x  # (T,T) @ (B, T, C) --> (B, T, C)
        q = self.query(x)  # (B,T,head_size)
        k = self.key(x)   # (B,T,head_size)
        v = self.value(x)  # (B,T,head_size)
        wei = q @ k.transpose(-2, -1)  # (B,T,head_size) @ (B,head_size,T) --> (B,T,T)
        wei /= (self.head_size ** 0.5)
        tril = torch.tril(torch.ones(T,T, device=device))  # (T,T)
        wei = wei.masked_fill(tril == 0, float('-inf'))  # (B,T,T)

        wei = self.softmax(wei, dim=-1)
        out = wei @ v  # (B,T,T) @ (B,T,head_size) --> (B,T,head_size)

        logits = self.proj(out)  # (B,T,C)
        

        if targets is None:  # inference
            loss = None
        else:
            B, T, C = logits.shape
            # logits = logits.reshape(-1, C) 
            # targets = targets.flatten()  # (B*T,)
            logits_flat = logits.view(B*T, C)
            targets_flat = targets.view(B*T,)

            # loss = F.cross_entropy(logits, targets)

            # CE loss: -log(softmax(logits)[target_class])
            probs = self.softmax(logits_flat, dim=-1)  # (B*T, C)
            correct_probs = probs[torch.arange(len(targets_flat)), targets_flat]  # (B*T,)
            loss = -torch.log(correct_probs).mean()  # ()

        return logits, loss


    def generate(self, idx, max_new_tokens):
        # idx is shape (B, T) of indices

        for _ in range(max_new_tokens):
            # get predictions (no targets)
            logits, loss = self.forward(idx)
            # only focus on last time step
            logits = logits[:, -1, :]
            # get probs
            probs = self.softmax(logits)  # (B*T,)
            # sample from distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # append sampled idx to running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx

#model = BigramLanguageModel(vocab_size)
model = TransformerLangaugeModel(vocab_size)
model = model.to(device)

print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')


optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# train
for iter in range(max_iters):

    if iter % eval_interval == 0:
        model.eval()
        losses = {}
        for split in ['train', 'val']:
            total_loss = 0.0
            for k in range(eval_iters):
                xb, yb = get_batch(split)
                with torch.no_grad():
                    logits, loss = model(xb, yb)
                    total_loss += loss.item()
            losses[split] = total_loss / eval_iters
        model.train()

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))

