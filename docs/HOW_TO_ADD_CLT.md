# How to Add Cross-Layer Transcoders (CLT) to Your Transformer

**Status:** Future enhancement - for mechanistic interpretability research
**Difficulty:** Advanced (requires understanding SAEs and interpretability)
**When to do this:** After you have a trained model and want to understand its internals

---

## What is CLT?

Cross-Layer Transcoders (CLT) are a sparse autoencoder architecture that decomposes transformer activations into interpretable features that can influence multiple downstream layers.

**Key paper:** Anthropic's "Scaling and evaluating sparse autoencoders" (2024)

**What you get:**
- Sparse feature activations (e.g., feature #3247 = "Shakespearean character names")
- Cross-layer attribution graphs (how features compose across layers)
- Intervention capabilities (turn features on/off to control behavior)
- Mechanistic understanding of your model

---

## Architecture Overview

### Current Transformer (eric/)
```
Input → Embeddings → Block₁ → Block₂ → ... → BlockL → Output
         (opaque hidden states at each layer)
```

### With CLT Added
```
Input → Embeddings → Block₁ → [CLT₁] → Block₂ → [CLT₂] → ... → BlockL → [CLTL] → Output
                               ↓                   ↓                        ↓
                          Features¹          Features²                FeaturesL
                          (sparse)           (sparse)                 (sparse)
```

Each CLT layer:
1. **Encodes** MLP output into sparse features: `a^ℓ = JumpReLU(W_enc^ℓ x^ℓ)`
2. **Decodes** features back to reconstruct MLP output: `ŷ^ℓ = Σ W_dec^{ℓ'→ℓ} a^{ℓ'}`

---

## Mathematics

### 1. CLT Components (Per Layer ℓ)

**Encoder:**
```python
a^ℓ = JumpReLU(W_enc^ℓ x^ℓ)
```
- `W_enc^ℓ ∈ ℝ^(N × d_model)` where N >> d_model (expansion factor ~64-128x)
- `N` = number of features (e.g., 10,000 for d_model=128)
- `JumpReLU(x) = ReLU(x - threshold)` for sparsity

**Cross-Layer Decoder:**
```python
ŷ^ℓ = Σ_{ℓ'=1}^{ℓ} W_dec^{ℓ'→ℓ} a^{ℓ'}
```
- Each feature at layer ℓ' has decoder vectors for ALL layers ℓ ≥ ℓ'
- `W_dec^{ℓ'→ℓ} ∈ ℝ^(d_mlp × N)`
- Enables features to directly influence downstream computation

### 2. Training Loss

**Total Loss:**
```python
L_total = L_MSE + L_sparsity + L_preact
```

**Reconstruction Loss:**
```python
L_MSE = Σ_{ℓ=1}^{L} ||ŷ^ℓ - y^ℓ||²
```
- `y^ℓ` = actual MLP output from frozen transformer

**Sparsity Penalty:**
```python
L_sparsity = λ Σ_{ℓ,i} tanh(c · ||W_dec,i^ℓ|| · a_i^ℓ)
```
- Encourages few active features per token
- `λ ≈ 0.001` (hyperparameter)

**Pre-activation Loss (prevents dead features):**
```python
L_preact = 3e-6 Σ_f ReLU(-h_f)
```
- Penalizes negative pre-activations

---

## Implementation Steps

### Phase 1: Train Your Base Model First

**Do this BEFORE adding CLT:**
```bash
# Finish current pipeline
cd eric
python train.py              # Pretrain
python sft.py                # Supervised fine-tuning
python rl.py                 # Reinforcement learning (optional)
```

**Save checkpoint:**
```python
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab_size': vocab_size,
    'n_embd': n_embd,
    # ... other hyperparams
}, 'models/shakespeare_final.pt')
```

### Phase 2: Implement CLT Architecture

**Create `eric/clt.py`:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class JumpReLU(nn.Module):
    def __init__(self, threshold=0.0):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        return F.relu(x - self.threshold)


class CrossLayerTranscoder(nn.Module):
    """Single CLT layer - encodes to features, decodes to all downstream layers"""

    def __init__(self, layer_idx, n_layers, d_model, d_mlp, n_features):
        """
        Args:
            layer_idx: which layer this CLT is at (0-indexed)
            n_layers: total number of layers
            d_model: model hidden dimension
            d_mlp: MLP hidden dimension (typically 4 * d_model)
            n_features: number of sparse features (typically 64-128x d_model)
        """
        super().__init__()
        self.layer_idx = layer_idx
        self.n_layers = n_layers

        # Encoder: d_model → n_features (sparse)
        self.W_enc = nn.Linear(d_model, n_features, bias=True)
        self.activation = JumpReLU(threshold=0.0)

        # Cross-layer decoders: features → MLP outputs for layers [layer_idx, n_layers)
        self.W_dec = nn.ModuleList([
            nn.Linear(n_features, d_mlp, bias=False)
            for _ in range(layer_idx, n_layers)
        ])

    def encode(self, x):
        """Encode MLP output to sparse features"""
        h = self.W_enc(x)  # (B, T, n_features)
        a = self.activation(h)  # Sparse activations
        return a

    def decode(self, features_dict, target_layer):
        """
        Reconstruct MLP output at target_layer from all previous features.

        Args:
            features_dict: {layer_idx: activations} for all layers ≤ target_layer
            target_layer: which layer to reconstruct

        Returns:
            reconstruction: (B, T, d_mlp)
        """
        reconstruction = 0
        for source_layer_idx, features in features_dict.items():
            if source_layer_idx <= target_layer:
                decoder_idx = target_layer - source_layer_idx
                reconstruction += self.W_dec[decoder_idx](features)
        return reconstruction


class CLTWrapper(nn.Module):
    """Wraps a trained transformer with CLT layers for interpretability"""

    def __init__(self, base_model, n_features_per_layer=10000):
        super().__init__()
        self.base_model = base_model

        # Freeze base model
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Create CLT for each transformer block
        n_layers = len(base_model.blocks)
        d_model = base_model.blocks[0].attn.proj.in_features  # Infer from model
        d_mlp = base_model.blocks[0].mlp.fc1.out_features

        self.clts = nn.ModuleList([
            CrossLayerTranscoder(
                layer_idx=i,
                n_layers=n_layers,
                d_model=d_model,
                d_mlp=d_mlp,
                n_features=n_features_per_layer
            )
            for i in range(n_layers)
        ])

    def forward(self, idx, targets=None, return_features=False):
        """
        Forward pass with CLT reconstruction.

        Returns:
            If return_features=True: (logits, loss, features_dict)
            Else: (logits, loss) compatible with base model
        """
        B, T = idx.shape

        # Get base model activations (need to hook into intermediate layers)
        # This is simplified - you'd need to modify TransformerLanguageModel
        # to expose intermediate MLP outputs
        base_logits, base_loss = self.base_model(idx, targets)

        # For now, return base model output
        # TODO: Implement feature extraction and reconstruction
        if return_features:
            return base_logits, base_loss, {}
        return base_logits, base_loss
```

### Phase 3: Modify Transformer to Expose Activations

**Update `eric/transformer.py`:**

```python
class TransformerLanguageModel(nn.Module):
    # ... existing code ...

    def forward(self, idx, targets=None, return_activations=False):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        x = tok_emb

        # Track activations if needed for CLT
        activations = [] if return_activations else None

        for block in self.blocks:
            x = block(x)
            if return_activations:
                activations.append(x.detach())  # Save residual stream

        x = self.rmsnorm(x)
        logits = self.head(x)

        # Compute loss
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits_flat = logits.view(B*T, C)
            targets_flat = targets.view(B*T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        if return_activations:
            return logits, loss, activations
        return logits, loss
```

### Phase 4: Train CLT (Frozen Transformer)

**Create `eric/train_clt.py`:**

```python
import torch
from transformer import TransformerLanguageModel
from clt import CLTWrapper

def train_clt():
    # Load frozen base model
    checkpoint = torch.load('models/shakespeare_final.pt')
    base_model = TransformerLanguageModel(...)  # Load with saved hyperparams
    base_model.load_state_dict(checkpoint['model_state_dict'])

    # Wrap with CLT
    clt_model = CLTWrapper(base_model, n_features_per_layer=10000)

    # Only train CLT parameters
    optimizer = torch.optim.Adam(clt_model.clts.parameters(), lr=1e-4)

    # Training loop
    for iter in range(max_iters):
        # Get batch
        xb, yb = get_batch('train')

        # Forward through base model to get activations
        with torch.no_grad():
            _, _, activations = base_model(xb, return_activations=True)

        # Encode to features
        features_dict = {}
        for layer_idx, act in enumerate(activations):
            features_dict[layer_idx] = clt_model.clts[layer_idx].encode(act)

        # Reconstruction loss
        total_loss = 0
        for layer_idx in range(len(activations)):
            reconstruction = clt_model.clts[layer_idx].decode(
                features_dict,
                target_layer=layer_idx
            )
            mse_loss = F.mse_loss(reconstruction, activations[layer_idx])

            # Sparsity penalty
            sparsity_loss = compute_sparsity_loss(features_dict[layer_idx])

            total_loss += mse_loss + 0.001 * sparsity_loss

        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if iter % 100 == 0:
            print(f"Iter {iter}: Loss {total_loss.item():.4f}")

def compute_sparsity_loss(features):
    """L1 sparsity penalty"""
    return features.abs().mean()

if __name__ == '__main__':
    train_clt()
```

---

## Usage: Interpreting Features

### Extract Features from Text

```python
from clt import CLTWrapper

# Load trained CLT
clt_model = CLTWrapper.load('models/shakespeare_clt.pt')

# Analyze a prompt
text = "ROMEO: What light through yonder window breaks?"
tokens = encode(text)

with torch.no_grad():
    _, _, activations = clt_model.base_model(tokens, return_activations=True)

    # Get features at each layer
    for layer_idx, act in enumerate(activations):
        features = clt_model.clts[layer_idx].encode(act)

        # Find top active features
        top_k_values, top_k_indices = features[0, -1].topk(10)  # Last token

        print(f"Layer {layer_idx}:")
        for val, idx in zip(top_k_values, top_k_indices):
            if val > 0.1:
                print(f"  Feature {idx}: activation {val:.3f}")
```

### Build Attribution Graph

**See full CLT math spec at top of this doc** for:
- Virtual weight computation: `w_{s→t}`
- Jacobian through frozen attention
- Graph pruning algorithms

### Intervene on Features

```python
# Multiply feature activation by 2x
feature_id = 3247  # "Shakespearean character" feature
layer_idx = 2

# Ablation: set to 0
features[layer_idx][0, :, feature_id] = 0

# Amplification: multiply by 5
features[layer_idx][0, :, feature_id] *= 5

# Generate with modified features
modified_output = clt_model.decode_and_generate(features)
```

---

## Computational Cost

**Parameter count increase:**

For a 4-layer, 128-dim model with 10K features per layer:

```
Base model:     ~1M parameters
CLT encoders:   4 × (128 × 10K) = 5.1M
CLT decoders:   Complex - depends on cross-layer connections
                ~50M parameters total
```

**Training time:**
- CLT training: ~10x slower than base model training
- Need large dataset (same data used for base model pretraining)
- Typical: 100K-1M gradient steps

**Inference time:**
- With CLT: ~2-3x slower (if you compute features)
- Can still use base model normally (CLT is separate)

---

## Resources

**Papers:**
- [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) - Anthropic, 2023
- [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) - Anthropic, 2024
- [Cross-Layer Transcoders](https://transformer-circuits.pub/2024/cross-layer-transcoders) - Anthropic, 2024

**Code:**
- [SAELens](https://github.com/jbloomAus/SAELens) - Library for training SAEs
- [TransformerLens](https://github.com/neelnanda-io/TransformerLens) - Interpretability framework
- [Anthropic's research code](https://github.com/anthropics/sae) - Official SAE implementations

**When to use:**
- ✅ You have a trained model and want to understand it
- ✅ Research project on mechanistic interpretability
- ✅ Debugging model behavior on specific inputs
- ❌ Core training pipeline (not needed for production)
- ❌ Improving model performance (CLT is for analysis, not training)

---

## TL;DR

1. **Train your base transformer first** (finish eric/ pipeline)
2. **Freeze the base model**
3. **Add CLT layers** that learn sparse features
4. **Train CLT to reconstruct** base model activations
5. **Use features for interpretability** (attribution graphs, interventions)

This is an **advanced research tool**, not a core component of LLM training. Add it only when you want to peer inside your trained model!
