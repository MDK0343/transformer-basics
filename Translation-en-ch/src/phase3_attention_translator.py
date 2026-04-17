"""
Phase 3: Seq2Seq with Attention Mechanism
Attention Mechanism Section

This phase covers:
- Concept of Query, Key, Value (Q, K, V)
- Scaled Dot-Product Attention
- Bahdanau Attention for Seq2Seq
- Attention alignment visualization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import numpy as np
import matplotlib.pyplot as plt

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)

# Chinese font support
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 70)
print("PHASE 3: ATTENTION MECHANISM (English -> Chinese)")
print("=" * 70)

# ============================================
# STEP 1: Load Tokenizer and Data
# ============================================

print("\n[1/7] Loading tokenizer and data...")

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

        src_ids = src_ids[:self.max_len] + [self.sp.pad_id()] * (self.max_len - len(src_ids))
        tgt_ids = tgt_ids[:self.max_len] + [self.sp.pad_id()] * (self.max_len - len(tgt_ids))

        return torch.tensor(src_ids), torch.tensor(tgt_ids)


dataset = TranslationDataset(data, sp, max_len=15)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)


# ============================================
# STEP 2: Define Encoder (Same as Phase 2)
# ============================================

class EncoderLSTM(nn.Module):
    """Encoder LSTM - same as Phase 2"""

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
# STEP 3: Define Attention Mechanism
# ============================================

class Attention(nn.Module):
    """
    Bahdanau Attention Mechanism

    Attention(Q, K, V) = softmax(score(Q, K)) · V

    Where:
    - Q (Query): Decoder's current hidden state
    - K (Key): Encoder outputs at each timestep
    - V (Value): Same encoder outputs
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Parameter(torch.rand(hidden_dim))

    def forward(self, hidden, encoder_outputs, mask=None):
        """
        hidden: Decoder hidden state (Query) - shape: (batch, hidden_dim)
        encoder_outputs: All encoder outputs (Keys/Values) - shape: (batch, src_len, hidden_dim)

        Returns: attention weights and context vector
        """
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        # Repeat hidden state for each encoder output position
        hidden_repeated = hidden.unsqueeze(1).repeat(1, src_len, 1)

        # Concatenate hidden with each encoder output
        energy_input = torch.cat((hidden_repeated, encoder_outputs), dim=2)

        # Compute energy scores
        energy = torch.tanh(self.attn(energy_input))

        # Multiply by learnable vector v to get scalar scores
        energy = energy.permute(0, 2, 1)
        v_batched = self.v.repeat(batch_size, 1).unsqueeze(1)
        attention_scores = torch.bmm(v_batched, energy).squeeze(1)

        # Apply mask to ignore padding tokens
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)

        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=1)

        # Compute context vector as weighted sum of encoder outputs
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        context = context.squeeze(1)

        return attention_weights, context


# ============================================
# STEP 4: Define Decoder with Attention
# ============================================

class AttnDecoderLSTM(nn.Module):
    """
    Decoder LSTM with Attention Mechanism
    Uses context vector from attention to inform generation
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=sp.pad_id())
        self.attention = Attention(hidden_dim)

        # LSTM input: embedding + context vector
        self.lstm = nn.LSTM(embed_dim + hidden_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout)

        self.fc_out = nn.Linear(hidden_dim * 2, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, cell, encoder_outputs, mask=None):
        """
        x: input token (batch, 1)
        hidden, cell: decoder states
        encoder_outputs: from encoder (batch, src_len, hidden_dim)
        """
        embedded = self.dropout(self.embedding(x))

        # Compute attention using last hidden layer state as Query
        query = hidden[-1]
        attention_weights, context = self.attention(query, encoder_outputs, mask)

        # Concatenate embedding and context vector
        context = context.unsqueeze(1)
        lstm_input = torch.cat((embedded, context), dim=2)

        # Pass through LSTM
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))

        # Concatenate LSTM output with context for final prediction
        output = output.squeeze(1)
        prediction_input = torch.cat((output, context.squeeze(1)), dim=1)
        prediction = self.fc_out(prediction_input)

        return prediction, hidden, cell, attention_weights


# ============================================
# STEP 5: Complete Seq2Seq with Attention
# ============================================

class Seq2SeqAttention(nn.Module):
    """
    Complete Seq2Seq model with Attention Mechanism
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = EncoderLSTM(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        self.decoder = AttnDecoderLSTM(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        self.vocab_size = vocab_size

    def create_mask(self, src):
        """Create mask to ignore padding tokens in attention"""
        mask = (src != sp.pad_id()).float()
        return mask

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = tgt.shape
        device = src.device

        outputs = torch.zeros(batch_size, tgt_len, self.vocab_size).to(device)
        attentions = torch.zeros(batch_size, tgt_len, src.shape[1]).to(device)

        # Create mask for attention (ignore padding)
        mask = self.create_mask(src)

        # Encode source
        encoder_outputs, hidden, cell = self.encoder(src)

        # First decoder input is BOS token
        input_token = tgt[:, 0].unsqueeze(1)

        for t in range(1, tgt_len):
            output, hidden, cell, attn_weights = self.decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )

            outputs[:, t, :] = output
            attentions[:, t, :] = attn_weights

            # Teacher forcing
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input_token = tgt[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)

        return outputs, attentions


# ============================================
# STEP 6: Training Function
# ============================================

def train_model(model, dataloader, epochs=150, lr=0.001, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=sp.pad_id())

    losses = []

    print("\n[2/7] Training with Attention...")
    print("=" * 70)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)

            optimizer.zero_grad()

            output, _ = model(src, tgt, teacher_forcing_ratio=0.5)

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
# STEP 7: Translation with Attention
# ============================================

def translate_with_attention(model, sentence, sp, max_len=15, device='cpu'):
    """
    Translate and return both translation and attention weights
    """
    model.eval()

    src_ids = [sp.bos_id()] + sp.encode_as_ids(sentence) + [sp.eos_id()]
    src = torch.tensor(src_ids).unsqueeze(0).to(device)
    mask = (src != sp.pad_id()).float()

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src)

        input_token = torch.tensor([[sp.bos_id()]]).to(device)

        output_ids = []
        all_attentions = []

        for _ in range(max_len):
            output, hidden, cell, attn_weights = model.decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )

            pred_token = output.argmax(1).item()

            if pred_token == sp.eos_id():
                break

            output_ids.append(pred_token)
            all_attentions.append(attn_weights.squeeze(0).cpu().numpy())
            input_token = torch.tensor([[pred_token]]).to(device)

    translation = sp.decode(output_ids)

    if all_attentions:
        attention_matrix = np.stack(all_attentions)
    else:
        attention_matrix = np.array([])

    return translation, attention_matrix, src_ids, output_ids


# ============================================
# STEP 8: Visualize Attention Alignment
# ============================================

def visualize_attention(sentence, translation, attention_matrix, src_ids, tgt_ids, sp, save_name):
    """
    Create attention alignment heatmap
    """
    if attention_matrix.size == 0:
        print("      No attention to visualize")
        return

    src_tokens = [sp.id_to_piece(id) for id in src_ids if id != sp.pad_id()]
    tgt_tokens = [sp.id_to_piece(id) for id in tgt_ids]

    src_tokens = src_tokens[:attention_matrix.shape[1]]
    attention_matrix = attention_matrix[:len(tgt_tokens), :len(src_tokens)]

    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.imshow(attention_matrix, cmap='Blues', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(range(len(src_tokens)))
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(tgt_tokens, fontsize=10)

    ax.set_xlabel('Source (English)', fontsize=12)
    ax.set_ylabel('Target (Chinese)', fontsize=12)
    ax.set_title(f'Attention Alignment Matrix\n"{sentence}" -> "{translation}"',
                 fontsize=12)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    print(f"      Saved attention visualization: '{save_name}'")


# ============================================
# STEP 9: Initialize and Train
# ============================================

print("\n[3/7] Initializing model with Attention...")

EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
EPOCHS = 150

model = Seq2SeqAttention(
    vocab_size=vocab_size,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
)

total_params = sum(p.numel() for p in model.parameters())
print(f"      Total parameters: {total_params:,}")

# Train
losses = train_model(model, dataloader, epochs=EPOCHS, device='cpu')

# ============================================
# STEP 10: Plot Loss
# ============================================

print("\n[4/7] Plotting training loss...")

plt.figure(figsize=(10, 5))
plt.plot(losses, color='darkgreen', linewidth=2, label='With Attention')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Seq2Seq with Attention Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('attention_training_loss.png', dpi=150)
print("      Saved as 'attention_training_loss.png'")

# ============================================
# STEP 11: Test Translations
# ============================================

print("\n[5/7] Testing translations...")
print("=" * 70)

test_sentences = [
    "I love you",
    "The cat sleeps",
    "Good morning",
    "Thank you",
]

print("\nTranslations with Attention:")
print("-" * 50)

for sentence in test_sentences:
    translation, attn_matrix, src_ids, tgt_ids = translate_with_attention(
        model, sentence, sp, device='cpu'
    )
    print(f"  '{sentence}' -> '{translation}'")

print("\nExpected (Ground Truth):")
print("-" * 50)
for en, zh in data:
    if en in test_sentences:
        print(f"  '{en}' -> '{zh}'")

# ============================================
# STEP 12: Visualize Attention for Example
# ============================================

print("\n[6/7] Creating attention visualizations...")
print("-" * 50)

example_sentence = "I love you"
translation, attn_matrix, src_ids, tgt_ids = translate_with_attention(
    model, example_sentence, sp, device='cpu'
)

if attn_matrix.size > 0:
    visualize_attention(
        example_sentence, translation, attn_matrix,
        src_ids, tgt_ids, sp, 'attention_viz_i_love_you.png'
    )

example_sentence = "The cat sleeps"
translation, attn_matrix, src_ids, tgt_ids = translate_with_attention(
    model, example_sentence, sp, device='cpu'
)

if attn_matrix.size > 0:
    visualize_attention(
        example_sentence, translation, attn_matrix,
        src_ids, tgt_ids, sp, 'attention_viz_cat_sleeps.png'
    )

# ============================================
# STEP 13: Save Model
# ============================================

print("\n[7/7] Saving model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab_size': vocab_size,
    'embed_dim': EMBED_DIM,
    'hidden_dim': HIDDEN_DIM,
    'num_layers': NUM_LAYERS,
}, 'seq2seq_attention_model.pt')
print("      Saved as 'seq2seq_attention_model.pt'")

# ============================================
# SUMMARY
# ============================================

print("\n" + "=" * 70)
print("PHASE 3 COMPLETE!")
print("=" * 70)
print("\n[OK] Attention Mechanism implemented")
print("[OK] Q, K, V concept applied (Query, Key, Value)")
print("[OK] Attention alignment visualized")
print("[OK] Model saved")
print("\nKey Concepts Applied:")
print("  * Attention(Q,K,V) = softmax(score(Q,K)) · V")
print("  * Context vector = weighted sum of encoder outputs")
print("  * Alignment shows which source words influence each target word")
print("\nNext: Phase 4 - Mini Transformer")
print("\n" + "=" * 70)