"""
Phase 4: Mini Transformer
Transformer Architecture Section

This phase covers:
- Positional Encoding (PE)
- Multi-Head Attention (MHA)
- Feed-Forward Network (FFN)
- Layer Normalization & Residual Connections
- Complete Encoder-Decoder Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import numpy as np
import matplotlib.pyplot as plt
import math

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)

# Chinese font support
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 70)
print("PHASE 4: MINI TRANSFORMER (English -> Chinese)")
print("=" * 70)

# ============================================
# STEP 1: Load Tokenizer and Data
# ============================================

print("\n[1/8] Loading tokenizer and data...")

sp = spm.SentencePieceProcessor()
sp.load("enzh_bpe.model")

vocab_size = sp.get_piece_size()
print(f"      Vocabulary size: {vocab_size}")

# Same dataset
data = [
    ("I love you", "我爱你"),
    ("The cat sleeps", "猫在睡觉"),
    ("She reads a book", "她读一本书"),
    ("We eat bread", "我们吃面包"),
    ("They run fast", "他们跑得快"),
    ("He is happy", "他很开心"),
    ("The sun shines", "阳光明媚"),
    ("I drink water", "我喝水"),
    ("Good morning", "早上好"),
    ("Thank you", "谢谢你"),
    ("How are you", "你好吗"),
    ("What is this", "这是什么"),
    ("I am a student", "我是学生"),
    ("The book is interesting", "这本书很有趣"),
    ("Where is the station", "车站在哪里"),
]


class TranslationDataset(Dataset):
    def __init__(self, data, sp, max_len=20):
        self.data = data
        self.sp = sp
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src_text, tgt_text = self.data[idx]
        src_ids = [self.sp.bos_id()] + self.sp.encode_as_ids(src_text) + [self.sp.eos_id()]
        tgt_ids = [self.sp.bos_id()] + self.sp.encode_as_ids(tgt_text) + [self.sp.eos_id()]

        if len(src_ids) < self.max_len:
            src_ids = src_ids + [self.sp.pad_id()] * (self.max_len - len(src_ids))
        else:
            src_ids = src_ids[:self.max_len]

        if len(tgt_ids) < self.max_len:
            tgt_ids = tgt_ids + [self.sp.pad_id()] * (self.max_len - len(tgt_ids))
        else:
            tgt_ids = tgt_ids[:self.max_len]

        return torch.tensor(src_ids), torch.tensor(tgt_ids)


dataset = TranslationDataset(data, sp, max_len=15)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)


# ============================================
# STEP 2: Positional Encoding
# ============================================

class PositionalEncoding(nn.Module):
    """
    Positional Encoding
    Adds position information to input embeddings
    """

    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================
# STEP 3: Multi-Head Attention
# ============================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention
    Runs h parallel attention heads

    Attention(Q, K, V) = softmax(Q·K^T / sqrt(d_k)) · V
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Attention(Q,K,V) = softmax(Q·K^T / sqrt(d_k)) · V
        """
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        output = torch.matmul(attention_weights, V)
        return output, attention_weights

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        Q = self.W_q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask)

        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        return self.W_o(attn_output), attn_weights


# ============================================
# STEP 4: Feed-Forward Network
# ============================================

class FeedForward(nn.Module):
    """
    Feed-Forward Network
    FFN(x) = max(0, x·W1 + b1)·W2 + b2
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================
# STEP 5: Encoder Layer
# ============================================

class EncoderLayer(nn.Module):
    """
    Single Encoder Layer
    Self-Attention -> Add & Norm -> FFN -> Add & Norm
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x


# ============================================
# STEP 6: Decoder Layer
# ============================================

class DecoderLayer(nn.Module):
    """
    Single Decoder Layer
    Self-Attention -> Add & Norm -> Cross-Attention -> Add & Norm -> FFN -> Add & Norm
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        cross_output, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_output))

        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x


# ============================================
# STEP 7: Complete Transformer
# ============================================

class MiniTransformer(nn.Module):
    """
    Complete Transformer Model
    Encoder-Decoder architecture with Multi-Head Attention
    """

    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=512,
                 n_layers=3, max_len=50, dropout=0.1, pad_idx=0):
        super().__init__()

        self.d_model = d_model
        self.pad_idx = pad_idx

        self.encoder_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.decoder_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.fc_out = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def create_pad_mask(self, x):
        """Mask padding tokens (1 for valid, 0 for padding)"""
        return (x != self.pad_idx).unsqueeze(1).unsqueeze(2).float()

    def create_causal_mask(self, sz):
        """Create causal mask for decoder self-attention"""
        mask = torch.tril(torch.ones(sz, sz))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, src, tgt):
        src_mask = self.create_pad_mask(src)

        pad_mask = self.create_pad_mask(tgt)
        causal_mask = self.create_causal_mask(tgt.size(1)).to(tgt.device)
        tgt_mask = pad_mask * causal_mask

        src_embedded = self.dropout(self.encoder_embedding(src)) * math.sqrt(self.d_model)
        src_embedded = self.positional_encoding(src_embedded)

        encoder_output = src_embedded
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, src_mask)

        tgt_embedded = self.dropout(self.decoder_embedding(tgt)) * math.sqrt(self.d_model)
        tgt_embedded = self.positional_encoding(tgt_embedded)

        decoder_output = tgt_embedded
        for layer in self.decoder_layers:
            decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)

        return self.fc_out(decoder_output)


# ============================================
# STEP 8: Training Function
# ============================================

def train_transformer(model, dataloader, epochs=200, lr=0.001, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=sp.pad_id())

    losses = []

    print("\n[2/8] Training Transformer...")
    print("=" * 70)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            optimizer.zero_grad()

            output = model(src, tgt_input)

            output = output.reshape(-1, output.shape[-1])
            tgt_output = tgt_output.reshape(-1)

            loss = criterion(output, tgt_output)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)

        if epoch % 40 == 0:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")

    print(f"Epoch {epochs:3d}/{epochs} | Loss: {losses[-1]:.4f}")
    print("=" * 70)

    return losses


# ============================================
# STEP 9: Translation Function
# ============================================

def translate_transformer(model, sentence, sp, max_len=15, device='cpu'):
    model.eval()

    src_ids = [sp.bos_id()] + sp.encode_as_ids(sentence) + [sp.eos_id()]
    src = torch.tensor(src_ids).unsqueeze(0).to(device)

    with torch.no_grad():
        src_mask = model.create_pad_mask(src)

        src_embedded = model.dropout(model.encoder_embedding(src)) * math.sqrt(model.d_model)
        src_embedded = model.positional_encoding(src_embedded)

        encoder_output = src_embedded
        for layer in model.encoder_layers:
            encoder_output = layer(encoder_output, src_mask)

        tgt_ids = [sp.bos_id()]

        for _ in range(max_len):
            tgt = torch.tensor(tgt_ids).unsqueeze(0).to(device)

            pad_mask = model.create_pad_mask(tgt)
            causal_mask = model.create_causal_mask(tgt.size(1)).to(device)
            tgt_mask = pad_mask * causal_mask

            tgt_embedded = model.dropout(model.decoder_embedding(tgt)) * math.sqrt(model.d_model)
            tgt_embedded = model.positional_encoding(tgt_embedded)

            decoder_output = tgt_embedded
            for layer in model.decoder_layers:
                decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)

            output = model.fc_out(decoder_output)
            next_token = output[0, -1, :].argmax().item()

            if next_token == sp.eos_id():
                break

            tgt_ids.append(next_token)

    return sp.decode(tgt_ids[1:])


# ============================================
# STEP 10: Initialize and Train
# ============================================

print("\n[3/8] Initializing Transformer...")

D_MODEL = 128
N_HEADS = 4
D_FF = 512
N_LAYERS = 3
DROPOUT = 0.1
EPOCHS = 200

model = MiniTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    n_heads=N_HEADS,
    d_ff=D_FF,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    pad_idx=sp.pad_id()
)

total_params = sum(p.numel() for p in model.parameters())
print(f"      d_model: {D_MODEL}")
print(f"      n_heads: {N_HEADS}")
print(f"      d_ff: {D_FF}")
print(f"      n_layers: {N_LAYERS}")
print(f"      Total parameters: {total_params:,}")

losses = train_transformer(model, dataloader, epochs=EPOCHS, device='cpu')

# ============================================
# STEP 11: Plot Training Loss
# ============================================

print("\n[4/8] Plotting training loss...")

plt.figure(figsize=(10, 5))
plt.plot(losses, color='darkred', linewidth=2, label='Transformer')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Transformer Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('transformer_training_loss.png', dpi=150)
print("      Saved as 'transformer_training_loss.png'")

# ============================================
# STEP 12: Test Translations
# ============================================

print("\n[5/8] Testing translations...")
print("=" * 70)

test_sentences = [
    "I love you",
    "The cat sleeps",
    "Good morning",
    "Thank you",
]

print("\nTransformer Translations:")
print("-" * 50)
for sentence in test_sentences:
    translation = translate_transformer(model, sentence, sp, device='cpu')
    print(f"  '{sentence}' -> '{translation}'")

print("\nExpected (Ground Truth):")
print("-" * 50)
for en, zh in data:
    if en in test_sentences:
        print(f"  '{en}' -> '{zh}'")

# ============================================
# STEP 13: Save Model
# ============================================

print("\n[6/8] Saving model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab_size': vocab_size,
    'd_model': D_MODEL,
    'n_heads': N_HEADS,
    'd_ff': D_FF,
    'n_layers': N_LAYERS,
}, 'transformer_model.pt')
print("      Saved as 'transformer_model.pt'")

# ============================================
# STEP 14: Architecture Comparison
# ============================================

print("\n[7/8] Comparing all three architectures...")
print("=" * 70)

print("\nArchitecture Comparison:")
print("-" * 70)

architectures = [
    ("RNN/LSTM", "Sequential", "Vanishing gradients, slow"),
    ("LSTM + Attention", "Sequential with alignment", "Still sequential bottleneck"),
    ("Transformer", "Parallel", "State-of-the-art, scales well"),
]

print(f"{'Architecture':<25} {'Processing':<20} {'Limitation':<30}")
print("-" * 70)
for name, proc, limit in architectures:
    print(f"{name:<25} {proc:<20} {limit:<30}")

# ============================================
# STEP 15: Summary
# ============================================

print("\n[8/8] Phase 4 Summary")
print("=" * 70)

print("\n[OK] Positional Encoding implemented (sinusoidal)")
print("[OK] Multi-Head Attention implemented")
print("[OK] Encoder-Decoder Transformer trained")
print("[OK] All concepts applied")

print("\n" + "=" * 70)
print("ALL PHASES COMPLETE!")
print("=" * 70)

print("\nFiles Created Across All Phases:")
print("   Phase 1: enzh_bpe.model, embeddings_viz.png")
print("   Phase 2: lstm_training_loss.png, seq2seq_lstm_model.pt")
print("   Phase 3: attention_training_loss.png, attention_viz_*.png, seq2seq_attention_model.pt")
print("   Phase 4: transformer_training_loss.png, transformer_model.pt")

print("\nTopics Covered:")
print("   - NLP Tasks Overview")
print("   - Tokenization (BPE)")
print("   - Word Representations / Embeddings")
print("   - RNN and LSTM")
print("   - Attention Mechanism (Q, K, V)")
print("   - Transformer Architecture")
print("   - End-to-End Translation Example")

print("\n" + "=" * 70)