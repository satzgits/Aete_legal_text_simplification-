"""
Generate simplified versions of 500 legal texts
Uses improved model to create training pairs
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🤖 GENERATING SIMPLIFIED LEGAL TEXTS")
print("="*80)

# Load improved model
print("\n📂 Loading improved model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model_path = "./aete_improved_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
model.eval()

print("✅ Model loaded successfully!")

# Load legal texts
print("\n📂 Loading legal texts...")
with open("legal_complex_texts.txt", "r", encoding="utf-8") as f:
    legal_texts = [line.strip() for line in f if line.strip()]

print(f"✅ Loaded {len(legal_texts)} legal texts")

# Simplification function
def simplify_text(complex_text):
    inputs = tokenizer(
        "simplify: " + complex_text,
        return_tensors="pt",
        max_length=256,
        truncation=True,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            num_beams=4,
            early_stopping=True,
            length_penalty=0.6
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Generate simplifications
print(f"\n🤖 Generating {len(legal_texts)} simplifications...")
print("⏱️  Estimated time: ~3 minutes on GPU...\n")

legal_data = []
for idx, complex_text in enumerate(tqdm(legal_texts, desc="Simplifying legal texts")):
    try:
        simple_text = simplify_text(complex_text)
        legal_data.append({
            'complex_text': complex_text,
            'simple_text': simple_text
        })
    except Exception as e:
        print(f"\n⚠️  Error on text {idx+1}: {str(e)}")
        legal_data.append({
            'complex_text': complex_text,
            'simple_text': complex_text
        })

print(f"\n✅ Generated {len(legal_data)} simplified versions!")

# Load existing expanded data
print("\n📂 Loading existing training data...")
existing_df = pd.read_csv("aete_training_data_expanded.csv")
print(f"✅ Existing data: {len(existing_df)} pairs")

# Combine datasets
legal_df = pd.DataFrame(legal_data)
combined_df = pd.concat([existing_df, legal_df], ignore_index=True)

print(f"\n📊 Combined dataset: {len(combined_df)} pairs")
print(f"   - Previous: {len(existing_df)} pairs")
print(f"   - Legal texts: {len(legal_df)} pairs")

# Save final dataset
output_file = "aete_training_data_final.csv"
combined_df.to_csv(output_file, index=False)

print(f"\n✅ Saved final dataset to: {output_file}")

# Show samples
print(f"\n{'='*80}")
print("📋 SAMPLE LEGAL TRAINING PAIRS")
print("="*80)

for i in range(min(5, len(legal_df))):
    print(f"\n{'-'*80}")
    print(f"Example {i+1}:")
    print(f"{'-'*80}")
    print(f"\n📝 COMPLEX LEGAL TEXT:")
    print(f"{legal_data[i]['complex_text']}")
    print(f"\n✨ SIMPLIFIED:")
    print(f"{legal_data[i]['simple_text']}")

print(f"\n{'='*80}")
print("✅ DATA GENERATION COMPLETE!")
print("="*80)
print(f"\nFinal dataset ready: {len(combined_df)} training pairs")
print(f"Next step: Train model on comprehensive {len(combined_df)}-pair dataset")
print("="*80)
