import torch
import torch.nn.functional as F
from transformer import TransformerLanguageModel






def main():
    batch_size = 32
    block_size = 64
    max_iters = 10000
    eval_interval = 500
    lr = 3e-4
    eval_iters = 200
    n_embd = 128
    n_heads = 4
    n_blocks = 4
    device = 'mps' if torch.mps.is_available() else 'cpu'

    # load data
    with open('data/shakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    # tokenizer
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {c: i for i,c in enumerate(chars)}
    itos = {i: c for i,c in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]  # str -> List[int]
    decode = lambda l: "".join(itos[i] for i in l)  # List[int] -> str
    

    # prepare data
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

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
    model = TransformerLanguageModel(vocab_size, n_embd, n_heads, n_blocks, block_size, device)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')

    # create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # train loop
    for iter in range(max_iters):

        if iter % eval_interval == 0:
            # eval on train/val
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
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            model.train()
        
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        

    # generate text
    context = torch.zeros((1,1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=500)
    print(decode(generated[0].tolist()))
    





if __name__ == '__main__':
    main()