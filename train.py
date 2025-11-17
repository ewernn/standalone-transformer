import math
import torch
import torch.nn.functional as F
from transformer import TransformerLanguageModel
from tokenizer import BPETokenizer

# tokenizer
def build_tokenizer():
    """Load or train BPE tokenizer"""
    import os
    if os.path.exists('shakespeare_bpe_2k.json'):
        print("Loading existing BPE tokenizer...")
        tokenizer = BPETokenizer()
        tokenizer.load('shakespeare_bpe_2k.json')
    else:
        print("Training new BPE tokenizer...")
        with open('data/shakespeare.txt', 'r') as f:
            text = f.read()
        tokenizer = BPETokenizer(vocab_size=2000)
        tokenizer.train(text)
        tokenizer.save('shakespeare_bpe_2k.json')

    vocab_size = len(tokenizer.vocab)
    encode = tokenizer.encode
    decode = tokenizer.decode
    return encode, decode, vocab_size

# prepare data
def prepare_data(text, encode):
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data

# lr scheduler
def get_lr_scheduler(lr, warmup_iters, lr_decay_iters, min_lr):
    def get_lr(iter):
        """warmup + cosine decay"""
        if iter < warmup_iters:
            return lr * (iter + 1) / warmup_iters  # linear
        if iter > lr_decay_iters:
            return min_lr
        decay_ratio = (iter - warmup_iters) / (lr_decay_iters - warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # in range [0,1]
        return min_lr + coeff * (lr-min_lr)  # decay from lr to min_lr
    return get_lr

# evaluate model
def evaluate_model(model, get_batch_fn, eval_iters):
    model.eval()
    losses = {}
    for split in ['train', 'val']:
        total_loss = 0.0
        for k in range(eval_iters):
            xb, yb = get_batch_fn(split)
            with torch.no_grad():
                logits, loss = model(xb, yb)
                total_loss += loss.item()
        losses[split] = total_loss / eval_iters
    model.train()
    return losses



def main():
    batch_size = 32
    block_size = 64
    max_iters = 10000
    eval_interval = 500
    lr = 3e-4
    warmup_iters = 500
    lr_decay_iters = 10000
    min_lr = 3e-5
    eval_iters = 200
    n_embd = 128
    n_heads = 4
    n_blocks = 4
    device = 'mps' if torch.mps.is_available() else 'cpu'
    dropout = 0.2


        
    # load data
    with open('data/shakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    encode, decode, vocab_size = build_tokenizer()

    train_data, val_data = prepare_data(text, encode)
    
    get_lr = get_lr_scheduler(lr, warmup_iters, lr_decay_iters, min_lr)

    # data loader
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        # (batch_size, block_size)
        start_indices = torch.randint(len(data)-block_size, (batch_size,))  # (batch_size,)
        x = torch.stack([data[i:i+block_size] for i in start_indices])
        y = torch.stack([data[i+1:i+block_size+1] for i in start_indices])
        x, y = x.to(device), y.to(device)
        return x, y

    # create model
    model = TransformerLanguageModel(vocab_size, n_embd, n_heads, n_blocks, block_size, device, dropout)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')

    # create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # train loop
    for iter in range(max_iters):

        if iter % eval_interval == 0:
            # eval on train/val
            losses = evaluate_model(model, get_batch, eval_iters)
            print(f"step {iter}: train {losses['train']:.4f}, val {losses['val']:.4f}")
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # apply lr schedule
        curr_lr = get_lr(iter)
        for param_group in optimizer.param_groups:
            param_group['lr'] = curr_lr
        if iter % 500 == 0:
            print(f"step {iter}: lr {curr_lr:.6f}")
        

    # generate text
    context = torch.zeros((1,1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=500)
    print(decode(generated[0].tolist()))
    





if __name__ == '__main__':
    main()