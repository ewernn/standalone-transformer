"""
Transformer components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """ Single self-attention head """

    #def __init__(self, head_size):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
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

    #def __init__(self, num_heads, head_size):
    def __init__(self, n_embd, num_heads, head_size, block_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd,head_size,block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)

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

    #def __init__(self, n_embd, num_heads):
    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()
        head_size = n_embd // num_heads
        self.attn = MultiHeadAttention(n_embd, num_heads, head_size, block_size)
        self.mlp = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class TransformerLanguageModel(nn.Module):

    #def __init__(self, vocab_size):
    def __init__(self, vocab_size, n_embd, num_heads, num_blocks, block_size, device):
        super().__init__()
        self.block_size = block_size
        self.device = device

        # x ~ (batch_size, block_size, n_embd)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(
            #Block(n_embd, num_heads),
            *[Block(n_embd, num_heads, block_size) for _ in range(num_blocks)]
        )
        self.layernorm = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B,T,n_embd)
        positions = torch.arange(T, device=self.device)
        pos_emb = self.position_embedding_table(positions)  # (T,n_embd)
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
            idx_condensed = idx[:, -self.block_size:]  # (B,min(T,block_size))
            # get preds
            logits, loss = self.forward(idx_condensed)  # (B,min(T,block_size),vocab_size) , None/()
            # focus on only last time step
            logits = logits[:, -1, :]  # (B,1,vocab_size)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B,1)
            # append token
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
