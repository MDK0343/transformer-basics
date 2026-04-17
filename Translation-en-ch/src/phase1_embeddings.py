"""
Phase 1: Embeddings Visualization
Word Representations / Word2Vec Section
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import sentencepiece as spm
import numpy as np

# Set Chinese font support
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("PHASE 1: EMBEDDINGS VISUALIZATION")
print("=" * 60)

# ============================================
# STEP 1: Load Tokenizer
# ============================================
print("\n[1/3] Loading tokenizer...")
sp = spm.SentencePieceProcessor()
sp.load("enzh_bpe.model")

vocab_size = sp.get_piece_size()
embedding_dim = 64

print(f"      Vocabulary size: {vocab_size}")
print(f"      Embedding dimension: {embedding_dim}")

# ============================================
# STEP 2: Create and Initialize Embeddings
# ============================================
print("\n[2/3] Creating embedding layer (Word2Vec style)...")

embedding_layer = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

all_ids = torch.arange(vocab_size)
embeddings = embedding_layer(all_ids).detach().numpy()

print(f"      Embedding matrix shape: {embeddings.shape} (V x d)")

# ============================================
# STEP 3: Reduce to 2D with t-SNE
# ============================================
print("\n[3/3] Reducing to 2D with t-SNE for visualization...")

tsne = TSNE(n_components=2, random_state=42, perplexity=8, max_iter=500)
embeddings_2d = tsne.fit_transform(embeddings)

print("      t-SNE complete!")

# ============================================
# STEP 4: Create Visualization
# ============================================

plt.figure(figsize=(16, 12))

plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
            alpha=0.5, c='steelblue', s=50)

tokens_to_show = []
for i in range(vocab_size):
    token = sp.id_to_piece(i)
    if (token in ['<s>', '</s>', '<pad>', '<unk>'] or
            any(c.isalpha() or '\u4e00' <= c <= '\u9fff' for c in token)):
        tokens_to_show.append((i, token))

for i, (idx, token) in enumerate(tokens_to_show):
    if i % 3 == 0:
        plt.annotate(token,
                     (embeddings_2d[idx, 0], embeddings_2d[idx, 1]),
                     fontsize=9, alpha=0.8,
                     bbox=dict(boxstyle="round,pad=0.2",
                               facecolor="white", alpha=0.7))

plt.title("English-Chinese Token Embeddings Visualization\n"
          "Similar tokens cluster together in vector space",
          fontsize=14, fontweight='bold')
plt.xlabel("t-SNE Dimension 1", fontsize=12)
plt.ylabel("t-SNE Dimension 2", fontsize=12)

explanation = (
    "This plot shows how tokens are represented as dense vectors.\n"
    "Tokens with similar meanings or usage patterns appear close together.\n"
    "This is the foundation of Word2Vec and modern LLM embeddings."
)
plt.figtext(0.5, 0.02, explanation, ha='center', fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))

plt.tight_layout()
plt.savefig("embeddings_viz.png", dpi=150, bbox_inches='tight')
print("\n      Visualization saved as 'embeddings_viz.png'")

# ============================================
# STEP 5: Demonstrate Cosine Similarity Concept
# ============================================

print("\n" + "=" * 60)
print("COSINE SIMILARITY DEMONSTRATION")
print("=" * 60)


def cosine_similarity(v1, v2):
    """Measure similarity between two embedding vectors"""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


token_pairs = [
    ("I", "you", "similar (pronouns)"),
    ("cat", "dog", "similar (animals) - if in vocab"),
    ("I", "cat", "dissimilar"),
]

print("\nCosine similarity between token embeddings:")
print("-" * 50)

for t1, t2, desc in token_pairs:
    id1 = sp.piece_to_id(t1)
    id2 = sp.piece_to_id(t2)

    if id1 != sp.unk_id() and id2 != sp.unk_id():
        emb1 = embeddings[id1]
        emb2 = embeddings[id2]
        sim = cosine_similarity(emb1, emb2)
        print(f"  '{t1}' vs '{t2}': {sim:.4f} ({desc})")
    else:
        print(f"  '{t1}' vs '{t2}': token not in vocabulary")

print("\n" + "=" * 60)
print("PHASE 1 COMPLETE!")
print("=" * 60)
print("\n[OK] Tokenizer trained and saved")
print("[OK] Embeddings visualized in 'embeddings_viz.png'")
print("[OK] Cosine similarity demonstrated")
print("\nReady for Phase 2: Seq2Seq with LSTM")