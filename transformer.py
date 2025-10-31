"""
Transformer components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F





### RoPE ################################

def precompute_freqs_cis(dim, seq_len, theta=10000.0):
    """Precompute frequency tensor for complex exponentials (cis = cos + i*sin)"""
    # compute freqs for each pair of dimensions
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2) / dim))  # [0, theta]  \in R^(dim/2)
    # create position indices
    positions = torch.arange(seq_len)
    # outer product
    outer = positions[:, None] * freqs[None, :]  # (seq_len,dim/2)
    # complex exponentials
    freqs_cis = torch.polar(torch.ones_like(outer), outer)
    return freqs_cis  # shape: (seq_len, dim/2), dtype: complex


def apply_rotary_emb(x, freqs_cis):
    """Apply rotary embeddings to input tensor"""
    B,T,head_size = x.shape
    freqs_cis_expanded = freqs_cis[None,:T,:]  # (B,T,dim/2) broadcast for each in batch

    x_reshaped = x.reshape(B,T,head_size//2,2)  # (B,T,[[a,b]*head_size//2])
    x_complex = torch.view_as_complex(x_reshaped)  # to complex (a + ib)
    x_rotated_complex = x_complex * freqs_cis_expanded  # rotate in polar
    x_rotated_real = torch.view_as_real(x_rotated_complex)  # back to real
    x_out = x_rotated_real.reshape(B,T,head_size)  # back to 1d head_size

    return x_out

def normalize_qk(x, eps=1e-6):
    """normalize |q|,|k|=1 for training stability"""
    B,T,head_dim = x.shape
    #norm = torch.sqrt((x ** 2).sum(dim=-1, keepdim=True) + eps)  # (B,T,1)
    norm = torch.linalg.norm(x, dim=-1, keepdim=True) + eps  # (B,T,1)
    return x / norm


##########################################



class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x ~ (B,T,C)
        # rms = x ** 2  # (B, T, C)
        # rms = torch.mean(rms, dim=-1, keepdim=True)  # (B, T, 1)
        # rms += eps  # (B, T, 1)
        # rms = torch.sqrt(rms)  # (B, T, 1) - the RMS value!
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # (B, T, 1)
        x_normalized = x / rms  # (B, T, C) / (B, T, 1) → broadcasts to (B, T, C)
        return self.scale * x_normalized   # (B, T, C) * (C,) → broadcasts to (B, T, C)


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
        # RoPE frequencies
        self.register_buffer('freqs_cis', precompute_freqs_cis(head_size, block_size))

    def softmax(self, logits, dim=-1):
        # logits shape (B,T,C)
        return torch.exp(logits)/torch.sum(torch.exp(logits), dim=dim, keepdim=True)

    def forward(self, x):
        B,T,C = x.shape
        q = self.query(x)  # (B,T,head_size)
        k = self.key(x)
        v = self.value(x)

        # add RoPE to q and k
        q = apply_rotary_emb(q, self.freqs_cis[:T])
        k = apply_rotary_emb(k, self.freqs_cis[:T])
        
        # normalize to prevent large attention scores
        q = normalize_qk(q)
        k = normalize_qk(k)

        wei = q @ k.transpose(-2,-1)
        # wei /= (self.head_size ** .5)  # remove scaling if using qk-norm instead
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        # wei = self.softmax(wei, dim=-1)
        wei = F.softmax(wei, dim=-1)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """ Multiple heads of self-attention in parallel """

    #def __init__(self, num_heads, head_size):
    def __init__(self, n_embd, num_heads, head_size, block_size, dropout=0.1):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd,head_size,block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (B,T,vocab_size)
        # head(x): (B,T,head_size)
        # out: list[(B,T,head_size) * num_heads]
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """ MLP: linear -> ReLU^2 -> linear """
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B,T,n_embd)
        x = self.fc1(x)
        x = F.relu(x)
        x = x.square()  # ReLU² - square the activated values
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Block(nn.Module):
    """Single MHA transformer block"""

    #def __init__(self, n_embd, num_heads):
    def __init__(self, n_embd, num_heads, block_size, dropout=0.1):
        super().__init__()
        head_size = n_embd // num_heads
        self.attn = MultiHeadAttention(n_embd, num_heads, head_size, block_size, dropout)
        self.mlp = FeedForward(n_embd)
        self.norm1 = RMSNorm(n_embd)
        self.norm2 = RMSNorm(n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class TransformerLanguageModel(nn.Module):

    #def __init__(self, vocab_size):
    def __init__(self, vocab_size, n_embd, num_heads, num_blocks, block_size, device, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.device = device
        self.dropout = dropout

        # x ~ (batch_size, block_size, n_embd)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        self.blocks = nn.Sequential(
            #Block(n_embd, num_heads),
            *[Block(n_embd, num_heads, block_size, dropout) for _ in range(num_blocks)]
        )
        self.rmsnorm = RMSNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B,T,n_embd)
        x = tok_emb  # No position embeddings! RoPE handles it in attention
        # for block in self.blocks:
        #     x = block(x)
        x = self.blocks(x)
        x = self.rmsnorm(x)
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
