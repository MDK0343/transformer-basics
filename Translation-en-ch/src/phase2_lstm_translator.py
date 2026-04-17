"""
Phase 2: Seq2Seq with LSTM
RNN and LSTM Sections

This phase covers:
- Recurrent Neural Networks (RNNs) - sequential processing
- Long Short-Term Memory (LSTM) - gates to handle vanishing gradients
- Encoder-Decoder architecture for machine translation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import numpy as np
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("=" * 70)
print("PHASE 2: Seq2Seq LSTM TRANSLATOR (English -> Chinese)")
print("=" * 70)

# ============================================
# STEP 1: Load Tokenizer and Prepare Data
# ============================================

print("\n[1/6] Loading tokenizer and preparing data...")

sp = spm.SentencePieceProcessor()
sp.load("enzh_bpe.model")

vocab_size = sp.get_piece_size()
print(f"      Vocabulary size: {vocab_size}")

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

print(f"      Training examples: {len(data)}")


# ============================================
# STEP 2: Create Dataset Class
# ============================================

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

        src_ids = src_ids[:self.max_len] + [self.sp.pad_id()] * (self.max_len - len(src_ids))
        tgt_ids = tgt_ids[:self.max_len] + [self.sp.pad_id()] * (self.max_len - len(tgt_ids))

        return torch.tensor(src_ids), torch.tensor(tgt_ids)


dataset = TranslationDataset(data, sp, max_len=15)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

print(f"      Batch size: 4")
print(f"      Max sequence length: 15")

sample_src, sample_tgt = next(iter(dataloader))
print(f"\n      Sample batch shapes:")
print(f"      Source (English): {sample_src.shape}")
print(f"      Target (Chinese): {sample_tgt.shape}")


# ============================================
# STEP 3: Define Encoder LSTM
# ============================================

class EncoderLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=sp.pad_id())
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        outputs, (hidden, cell) = self.lstm(embedded)
        return outputs, hidden, cell


# ============================================
# STEP 4: Define Decoder LSTM
# ============================================

class DecoderLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=sp.pad_id())
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, cell):
        embedded = self.dropout(self.embedding(x))
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell


# ============================================
# STEP 5: Complete Seq2Seq Model
# ============================================

class Seq2SeqLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = EncoderLSTM(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        self.decoder = DecoderLSTM(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        self.vocab_size = vocab_size

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = tgt.shape
        device = src.device

        outputs = torch.zeros(batch_size, tgt_len, self.vocab_size).to(device)

        encoder_outputs, hidden, cell = self.encoder(src)

        input_token = tgt[:, 0].unsqueeze(1)

        for t in range(1, tgt_len):
            output, hidden, cell = self.decoder(input_token, hidden, cell)
            outputs[:, t, :] = output

            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input_token = tgt[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)

        return outputs


# ============================================
# STEP 6: Training Function
# ============================================

def train_model(model, dataloader, epochs=150, lr=0.001, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=sp.pad_id())

    losses = []

    print("\n[2/6] Starting training...")
    print("=" * 70)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)

            optimizer.zero_grad()

            output = model(src, tgt, teacher_forcing_ratio=0.5)

            output = output[:, 1:].reshape(-1, output.shape[-1])
            tgt_flat = tgt[:, 1:].reshape(-1)

            loss = criterion(output, tgt_flat)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)

        if epoch % 30 == 0:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")

    print(f"Epoch {epochs:3d}/{epochs} | Loss: {losses[-1]:.4f}")
    print("=" * 70)

    return losses


# ============================================
# STEP 7: Translation Function
# ============================================

def translate(model, sentence, sp, max_len=15, device='cpu'):
    model.eval()

    src_ids = [sp.bos_id()] + sp.encode_as_ids(sentence) + [sp.eos_id()]
    src = torch.tensor(src_ids).unsqueeze(0).to(device)

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src)

        input_token = torch.tensor([[sp.bos_id()]]).to(device)
        output_ids = []

        for _ in range(max_len):
            output, hidden, cell = model.decoder(input_token, hidden, cell)
            pred_token = output.argmax(1).item()

            if pred_token == sp.eos_id():
                break

            output_ids.append(pred_token)
            input_token = torch.tensor([[pred_token]]).to(device)

    return sp.decode(output_ids)


# ============================================
# STEP 8: Initialize and Train Model
# ============================================

print("\n[3/6] Initializing model...")

EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
EPOCHS = 150

model = Seq2SeqLSTM(
    vocab_size=vocab_size,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"      Embedding dimension: {EMBED_DIM}")
print(f"      Hidden dimension: {HIDDEN_DIM}")
print(f"      LSTM layers: {NUM_LAYERS}")
print(f"      Total parameters: {total_params:,}")
print(f"      Trainable parameters: {trainable_params:,}")

losses = train_model(model, dataloader, epochs=EPOCHS, device='cpu')

# ============================================
# STEP 9: Plot Training Loss
# ============================================

print("\n[4/6] Plotting training loss...")

plt.figure(figsize=(10, 5))
plt.plot(losses, color='steelblue', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Seq2Seq LSTM Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lstm_training_loss.png', dpi=150)
print("      Saved as 'lstm_training_loss.png'")

# ============================================
# STEP 10: Test Translations
# ============================================

print("\n[5/6] Testing translations...")
print("=" * 70)

test_sentences = [
    "I love you",
    "The cat sleeps",
    "Good morning",
    "Thank you",
]

print("\nTrained Translations:")
print("-" * 50)
for sentence in test_sentences:
    translation = translate(model, sentence, sp, device='cpu')
    print(f"  '{sentence}' -> '{translation}'")

print("\nExpected Translations (Ground Truth):")
print("-" * 50)
for en, zh in data:
    if en in test_sentences:
        print(f"  '{en}' -> '{zh}'")

# ============================================
# STEP 11: Save Model
# ============================================

print("\n[6/6] Saving model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab_size': vocab_size,
    'embed_dim': EMBED_DIM,
    'hidden_dim': HIDDEN_DIM,
    'num_layers': NUM_LAYERS,
}, 'seq2seq_lstm_model.pt')
print("      Saved as 'seq2seq_lstm_model.pt'")

# ============================================
# SUMMARY
# ============================================

print("\n" + "=" * 70)
print("PHASE 2 COMPLETE!")
print("=" * 70)
print("\n[OK] LSTM Encoder-Decoder model trained")
print("[OK] Training loss plot saved")
print("[OK] Model checkpoint saved")
print("\nKey Concepts Applied:")
print("  * RNN/LSTM sequential processing")
print("  * Encoder-Decoder architecture")
print("  * Teacher forcing for training")
print("  * Autoregressive generation")
print("\nLimitations Observed:")
print("  * Sequential bottleneck - generation is slow")
print("  * Fixed-length context vector loses information")
print("\nNext: Phase 3 - Adding Attention Mechanism")
print("\n" + "=" * 70)