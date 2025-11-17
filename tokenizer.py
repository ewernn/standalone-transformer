"""
Byte-Pair Encoding (BPE) Tokenizer from scratch.

References:
- Original paper: https://arxiv.org/abs/1508.07909
- Used in GPT-2, GPT-3, LLaMA, etc.
"""

from collections import Counter

class BPETokenizer:
    def __init__(self, vocab_size=1000, special_tokens=None):
        """
        Args:
            vocab_size: target vocabulary size (number of tokens)
            special_tokens: list of special tokens like ['<|user|>', '<|assistant|>']
        """
        self.vocab_size = vocab_size
        self.vocab = {}  # token_id -> token_string
        self.token_to_id = {}  # token_string -> token_id
        self.merges = []  # list of (pair, merged_token) in order learned
        self.special_tokens = special_tokens or []

    def train(self, text):
        """
        Train the BPE tokenizer on a corpus.

        Steps:
        1. Start with character-level tokens (GPT-2 style: prepend space to words)
        2. Iteratively merge most frequent pairs
        3. Stop when vocab_size is reached
        """
        # Step 1: Split into words and prepend space (GPT-2 style)
        words = text.split()
        # First word has no space, rest have leading space
        tokenized_words = [[c for c in words[0]]]
        for word in words[1:]:
            tokenized_words.append([c for c in ' ' + word])

        # Step 2: Build initial vocab from characters (including space)
        unique_chars = sorted(set(text))
        for i, char in enumerate(unique_chars):
            self.vocab[i] = char
            self.token_to_id[char] = i

        # Step 3: Iterative merging
        while len(self.vocab) < self.vocab_size:
            # Count all adjacent pairs in the corpus
            pairs = self._count_pairs(tokenized_words)
            if not pairs:
                break

            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)

            # Merge this pair throughout the corpus
            tokenized_words = self._merge_pair(tokenized_words, best_pair)

            # Add merged token to vocab
            new_token = best_pair[0] + best_pair[1]
            new_id = len(self.vocab)
            self.vocab[new_id] = new_token
            self.token_to_id[new_token] = new_id
            self.merges.append((best_pair, new_token))

            # Optional: print progress
            if len(self.vocab) % 100 == 0:
                print(f"Vocab size: {len(self.vocab)}, merged: {best_pair} -> {new_token}")

        # Step 4: Add special tokens at the end
        for token in self.special_tokens:
            new_id = len(self.vocab)
            self.vocab[new_id] = token
            self.token_to_id[token] = new_id
        if self.special_tokens:
            print(f"Added {len(self.special_tokens)} special tokens. Final vocab size: {len(self.vocab)}")

    def _count_pairs(self, words):
        """
        Count frequency of adjacent token pairs.

        Args:
            words: list of tokenized sequences, e.g. [['h','e','l','l','o'], ['w','o','r','l','d']]

        Returns:
            Counter of pairs: {('h','e'): 1, ('e','l'): 1, ('l','l'): 1, ...}
        """
        pairs = Counter()
        for word in words:
            for i in range(len(word) - 1):
                pair = (word[i], word[i+1])
                pairs[pair] += 1
        return pairs

    def _merge_pair(self, words, pair):
        """
        Merge all occurrences of a pair in the corpus.

        Args:
            words: list of tokenized sequences
            pair: tuple (token_a, token_b) to merge

        Returns:
            new_words with pair merged
        """
        new_words = []
        merged_token = pair[0] + pair[1]

        for word in words:
            new_word = []
            i = 0
            while i < len(word):
                # Check if current and next token form the pair
                if i < len(word) - 1 and word[i] == pair[0] and word[i+1] == pair[1]:
                    new_word.append(merged_token)
                    i += 2  # Skip both tokens
                else:
                    new_word.append(word[i])
                    i += 1
            new_words.append(new_word)

        return new_words

    def encode(self, text, allowed_special="none"):
        """
        Encode text into token IDs.

        Args:
            text: input text
            allowed_special: "none" | "all" - whether to preserve special tokens

        Apply learned merges in order (GPT-2 style with space prefix).
        """
        # Handle special tokens first
        if allowed_special == "all":
            # Split on special tokens, encode each part separately
            parts = []
            current = text
            for special in self.special_tokens:
                if special in current:
                    split_parts = current.split(special)
                    parts = []
                    for i, part in enumerate(split_parts):
                        if part:  # Non-empty
                            parts.append(('text', part))
                        if i < len(split_parts) - 1:  # Add special token between parts
                            parts.append(('special', special))
                    current = parts
                    break
            if not parts:
                parts = [('text', text)]
        else:
            parts = [('text', text)]

        all_token_ids = []
        for part_type, part_text in parts:
            if part_type == 'special':
                # Encode special token directly
                all_token_ids.append(self.token_to_id[part_text])
            else:
                # Encode regular text with BPE
                words = part_text.split()
                if not words:
                    continue
                # First word no space, rest with leading space
                tokenized_words = [[c for c in words[0]]]
                for word in words[1:]:
                    tokenized_words.append([c for c in ' ' + word])

                # Apply merges
                for pair, merged_token in self.merges:
                    tokenized_words = self._merge_pair(tokenized_words, pair)

                # Flatten and convert to IDs
                for word in tokenized_words:
                    for token in word:
                        all_token_ids.append(self.token_to_id[token])

        return all_token_ids

    def decode(self, token_ids):
        """
        Decode token IDs back to text.
        """
        tokens = [self.vocab[id] for id in token_ids]
        return ''.join(tokens)

    def save(self, filepath):
        """Save vocab and merges to file."""
        import json
        with open(filepath, 'w') as f:
            json.dump({
                'vocab': self.vocab,
                'merges': self.merges,
                'special_tokens': self.special_tokens,
            }, f)

    def load(self, filepath):
        """Load vocab and merges from file."""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.vocab = {int(k): v for k, v in data['vocab'].items()}
            self.token_to_id = {v: int(k) for k, v in data['vocab'].items()}
            self.merges = [tuple(m) if isinstance(m, list) else m for m in data['merges']]
            self.special_tokens = data.get('special_tokens', [])


# Test/example usage
if __name__ == "__main__":
    print("Training BPE tokenizer on Shakespeare with special tokens...")

    # Load Shakespeare
    with open('data/shakespeare.txt', 'r') as f:
        text = f.read()

    print(f"Corpus size: {len(text)} characters")

    # Define special tokens for chat
    special_tokens = ['<|user|>', '<|assistant|>', '<|end|>']

    tokenizer = BPETokenizer(vocab_size=2000, special_tokens=special_tokens)
    tokenizer.train(text)

    # Save it
    tokenizer.save('shakespeare_bpe_2k.json')
    print(f"✓ Saved tokenizer to shakespeare_bpe_2k.json")

    # Test encode/decode with regular text
    test_text = "ROMEO: Hello world"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    print(f"\nTest 1 - Regular text:")
    print(f"Original: {test_text}")
    print(f"Encoded ({len(encoded)} tokens): {encoded[:20]}...")  # Show first 20
    print(f"Decoded: {decoded}")
    print(f"Compression: {len(test_text)} chars → {len(encoded)} tokens")

    # Test with special tokens
    chat_text = "<|user|>What is love?<|assistant|>Baby don't hurt me<|end|>"
    encoded_chat = tokenizer.encode(chat_text, allowed_special="all")
    decoded_chat = tokenizer.decode(encoded_chat)

    print(f"\nTest 2 - Chat format:")
    print(f"Original: {chat_text}")
    print(f"Encoded: {encoded_chat}")
    print(f"Decoded: {decoded_chat}")

    # Show final vocab size
    print(f"\nFinal vocab size: {len(tokenizer.vocab)}")
    print(f"Special tokens: {tokenizer.special_tokens}")
