import os
import argparse
from pathlib import Path

def check_leakage(train_path, val_path):
    train_path = Path(train_path)
    val_path = Path(val_path)

    if not train_path.exists() or not val_path.exists():
        print(f"Error: Cache files not found at {train_path} or {val_path}")
        print("Make sure you provide the correct paths to the .txt files in your Google Drive.")
        return

    print(f"Loading {train_path}...")
    with open(train_path, 'r', encoding='utf-8') as f:
        # Split by double newline to get individual Context/Question/Answer blocks
        train_examples = set(f.read().split("\n\n"))
    
    print(f"Loading {val_path}...")
    with open(val_path, 'r', encoding='utf-8') as f:
        val_examples = f.read().split("\n\n")

    print(f"--- Dataset Sizes ---")
    print(f"Train examples: {len(train_examples)}")
    print(f"Val examples:   {len(val_examples)}")

    overlap = []
    # Check every validation example against the training set
    for i, ex in enumerate(val_examples):
        if not ex.strip(): continue
        if ex in train_examples:
            overlap.append(ex)
    
    print(f"\n--- Leakage Audit Results ---")
    if overlap:
        print(f"CRITICAL: Found {len(overlap)} overlapping examples!")
        print(f"Overlap Percentage: {(len(overlap)/len(val_examples))*100:.2f}%")
        print("\nFirst overlapping example found:")
        print("-" * 40)
        print(overlap[0][:500] + "...")
        print("-" * 40)
    else:
        print("SUCCESS: No exact-string overlap found between Train and Val splits.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit SQuAD cache files for data leakage.")
    parser.add_argument("--train", type=str, default="/content/drive/MyDrive/skip_gate_transformer_data/squad_train_processed.txt", help="Path to train cache")
    parser.add_argument("--val", type=str, default="/content/drive/MyDrive/skip_gate_transformer_data/squad_val_processed.txt", help="Path to val cache")
    args = parser.parse_args()

    check_leakage(args.train, args.val)
