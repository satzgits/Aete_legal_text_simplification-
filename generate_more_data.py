"""
Generate simplified versions of 200 new complex sentences
Uses the existing trained model to create training pairs
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🤖 GENERATING SIMPLIFIED VERSIONS")
print("="*80)

# Load trained model
print("\n📂 Loading trained model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model_path = "./aete_final_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
model.eval()

print("✅ Model loaded successfully!")

# Load new complex sentences
print("\n📂 Loading new complex sentences...")
with open("new_complex_data.txt", "r", encoding="utf-8") as f:
    complex_sentences = [line.strip() for line in f if line.strip()]

print(f"✅ Loaded {len(complex_sentences)} complex sentences")

# Simplification function
def simplify_text(complex_text):
    inputs = tokenizer(
        "simplify: " + complex_text,
        return_tensors="pt",
        max_length=256,  # Increased for longer sentences
        truncation=True,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            num_beams=4,
            early_stopping=True,
            length_penalty=0.6  # Encourage slightly shorter outputs
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Generate simplifications
print(f"\n🤖 Generating {len(complex_sentences)} simplifications...")
print("This will take ~3-4 minutes on GPU...\n")

new_data = []
for idx, complex_text in enumerate(tqdm(complex_sentences, desc="Simplifying")):
    try:
        simple_text = simplify_text(complex_text)
        new_data.append({
            'complex_text': complex_text,
            'simple_text': simple_text
        })
    except Exception as e:
        print(f"\n⚠️  Error on sentence {idx+1}: {str(e)}")
        # Use a basic simplification as fallback
        new_data.append({
            'complex_text': complex_text,
            'simple_text': complex_text  # Keep original if error
        })

print(f"\n✅ Generated {len(new_data)} simplified versions!")

# Load existing training data
print("\n📂 Loading existing training data...")
existing_df = pd.read_csv("aete_training_data.csv")
print(f"✅ Existing data: {len(existing_df)} pairs")

# Combine datasets
new_df = pd.DataFrame(new_data)
combined_df = pd.concat([existing_df, new_df], ignore_index=True)

print(f"\n📊 Combined dataset: {len(combined_df)} pairs")
print(f"   - Original: {len(existing_df)} pairs")
print(f"   - New: {len(new_df)} pairs")

# Save combined dataset
output_file = "aete_training_data_expanded.csv"
combined_df.to_csv(output_file, index=False)

print(f"\n✅ Saved expanded dataset to: {output_file}")

# Show sample
print(f"\n{'='*80}")
print("📋 SAMPLE OF NEW TRAINING PAIRS")
print("="*80)

for i in range(min(3, len(new_df))):
    print(f"\n{'-'*80}")
    print(f"Example {i+1}:")
    print(f"{'-'*80}")
    print(f"\n📝 COMPLEX ({len(new_data[i]['complex_text'])} chars):")
    print(f"{new_data[i]['complex_text']}")
    print(f"\n✨ SIMPLIFIED ({len(new_data[i]['simple_text'])} chars):")
    print(f"{new_data[i]['simple_text']}")

print(f"\n{'='*80}")
print("✅ DATA GENERATION COMPLETE!")
print("="*80)
print(f"\nNext step: Continue training with {len(combined_df)} pairs")
print("="*80)
