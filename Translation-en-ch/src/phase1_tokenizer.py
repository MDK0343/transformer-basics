"""
Phase 1: Tokenization and Embeddings
Tokenization Section
"""

import sentencepiece as spm
import os

# ============================================
# STEP 1: Create Training Data
# ============================================

# English-Chinese parallel corpus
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

print("=" * 60)
print("PHASE 1: TOKENIZATION")
print("=" * 60)

# Write English corpus
print("\n[1/4] Creating English corpus file...")
with open("corpus.en", "w", encoding="utf-8") as f:
    for en, _ in data:
        f.write(en + "\n")
print(f"      Wrote {len(data)} English sentences to corpus.en")

# Write Chinese corpus
print("\n[2/4] Creating Chinese corpus file...")
with open("corpus.zh", "w", encoding="utf-8") as f:
    for _, zh in data:
        f.write(zh + "\n")
print(f"      Wrote {len(data)} Chinese sentences to corpus.zh")

# ============================================
# STEP 2: Train BPE Tokenizer
# ============================================

print("\n[3/4] Training BPE tokenizer (Subword-level)...")

spm.SentencePieceTrainer.train(
    input=["corpus.en", "corpus.zh"],
    model_prefix="enzh_bpe",
    vocab_size=300,
    model_type="bpe",
    character_coverage=1.0,
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
)

print("      Tokenizer trained and saved as 'enzh_bpe.model'")

# ============================================
# STEP 3: Load and Test Tokenizer
# ============================================

print("\n[4/4] Loading and testing tokenizer...")

sp = spm.SentencePieceProcessor()
sp.load("enzh_bpe.model")

print(f"      Vocabulary size: {sp.get_piece_size()}")

# ============================================
# STEP 4: Demonstrate Tokenization
# ============================================

print("\n" + "=" * 60)
print("TOKENIZATION DEMONSTRATION")
print("=" * 60)

test_pairs = [
    ("I love you", "我爱你"),
    ("The cat sleeps", "猫在睡觉"),
]

for en, zh in test_pairs:
    print(f"\n--- English: '{en}' ---")
    en_pieces = sp.encode_as_pieces(en)
    en_ids = sp.encode_as_ids(en)
    print(f"    Tokens: {en_pieces}")
    print(f"    IDs:    {en_ids}")
    print(f"    Count:  {len(en_pieces)} tokens")

    print(f"\n--- Chinese: '{zh}' ---")
    zh_pieces = sp.encode_as_pieces(zh)
    zh_ids = sp.encode_as_ids(zh)
    print(f"    Tokens: {zh_pieces}")
    print(f"    IDs:    {zh_ids}")
    print(f"    Count:  {len(zh_pieces)} tokens")

# ============================================
# STEP 5: Show Special Tokens
# ============================================

print("\n" + "=" * 60)
print("SPECIAL TOKENS")
print("=" * 60)

print(f"<pad> (Padding):     ID = {sp.pad_id()}")
print(f"<unk> (Unknown):     ID = {sp.unk_id()}")
print(f"<s>   (BOS - Start): ID = {sp.bos_id()}")
print(f"</s>  (EOS - End):   ID = {sp.eos_id()}")

sample = "Hello"
wrapped_ids = [sp.bos_id()] + sp.encode_as_ids(sample) + [sp.eos_id()]
print(f"\nExample: '{sample}' with BOS/EOS wrapping:")
print(f"    IDs: {wrapped_ids}")
print(f"    Decoded: {sp.decode(wrapped_ids)}")

print("\n" + "=" * 60)
print("PHASE 1 TOKENIZATION COMPLETE!")
print("=" * 60)
print("\nNext: Run phase1_embeddings.py to visualize embeddings")