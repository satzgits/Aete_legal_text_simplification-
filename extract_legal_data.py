"""
Extract and Process Indian Legal Text Archive
Converts Constitution, IPC, and CrPC Q&A data into training pairs
"""

import json
import pandas as pd
from tqdm import tqdm

print("="*80)
print("📚 PROCESSING INDIAN LEGAL TEXT ARCHIVE")
print("="*80)

# Load all three legal JSON files
files = {
    'constitution': 'archive_legal_indian_text/constitution_qa.json',
    'ipc': 'archive_legal_indian_text/ipc_qa.json',
    'crpc': 'archive_legal_indian_text/crpc_qa.json'
}

all_texts = []

print("\n📂 Loading legal documents...")

for name, filepath in files.items():
    print(f"\nLoading {name.upper()}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ {name.upper()}: {len(data)} Q&A pairs")
    
    # Extract complex legal text from questions and answers
    for item in data:
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()
        
        # Use questions as complex text (they're more formal/legal)
        if question and len(question) > 50:  # Filter short questions
            all_texts.append(question)
        
        # Use answers as complex text if they're substantial
        if answer and len(answer) > 50 and len(answer) < 500:  # Not too long
            all_texts.append(answer)

print(f"\n{'='*80}")
print(f"📊 EXTRACTION SUMMARY")
print("="*80)
print(f"Total complex legal texts extracted: {len(all_texts)}")
print(f"Average length: {sum(len(t) for t in all_texts) / len(all_texts):.0f} characters")

# Remove duplicates
all_texts = list(set(all_texts))
print(f"After removing duplicates: {len(all_texts)}")

# Filter to reasonable length (50-400 chars for better training)
filtered_texts = [t for t in all_texts if 50 <= len(t) <= 400]
print(f"After length filtering (50-400 chars): {len(filtered_texts)}")

# Sample for manageable training (take best 500 examples)
# Sort by length to get diverse examples
filtered_texts.sort(key=len)
sample_size = min(500, len(filtered_texts))
sampled_texts = filtered_texts[:sample_size]

print(f"\n✅ Selected {len(sampled_texts)} legal texts for training")

# Save extracted texts
output_file = "legal_complex_texts.txt"
with open(output_file, 'w', encoding='utf-8') as f:
    for text in sampled_texts:
        f.write(text + '\n')

print(f"\n✅ Saved to: {output_file}")

# Show samples
print(f"\n{'='*80}")
print("📋 SAMPLE LEGAL TEXTS")
print("="*80)

for i, text in enumerate(sampled_texts[:5], 1):
    print(f"\n{i}. ({len(text)} chars)")
    print(f"   {text[:150]}...")

print(f"\n{'='*80}")
print("✅ EXTRACTION COMPLETE!")
print("="*80)
print(f"\nNext step: Generate simplified versions of {len(sampled_texts)} legal texts")
print("="*80)
