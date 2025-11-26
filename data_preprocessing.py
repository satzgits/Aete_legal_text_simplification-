"""
AETE Data Preprocessing Script
Generates simplified versions of complex texts using FLAN-T5
Creates the training dataset for fine-tuning
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import re
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🧠 AETE DATA PREPROCESSING - Generating Training Dataset")
print("="*80)

# Check GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✅ Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Load all CSV files
print("\n" + "="*80)
print("📂 LOADING DATA FILES")
print("="*80)

csv_files = ['hindu_editorial.csv', 'imf_items.csv', 'indian_express.csv']
all_texts = []

for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)
        print(f"✅ {csv_file}: {len(df)} rows")
        
        # Extract text column
        if 'text' in df.columns:
            texts = df['text'].tolist()
            all_texts.extend(texts)
        else:
            print(f"⚠️ Warning: 'text' column not found in {csv_file}")
    except Exception as e:
        print(f"❌ Error loading {csv_file}: {e}")

print(f"\n📊 Total texts loaded: {len(all_texts)}")

# Data Cleaning
print("\n" + "="*80)
print("🧹 DATA CLEANING")
print("="*80)

def clean_text(text):
    """Clean and normalize text"""
    if pd.isna(text):
        return None
    
    # Convert to string
    text = str(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    # Remove very short texts (less than 20 characters)
    if len(text) < 20:
        return None
    
    return text

# Clean all texts
cleaned_texts = [clean_text(text) for text in all_texts]
cleaned_texts = [text for text in cleaned_texts if text is not None]

# Remove duplicates
original_count = len(cleaned_texts)
cleaned_texts = list(set(cleaned_texts))
duplicates_removed = original_count - len(cleaned_texts)

print(f"✅ Cleaned texts: {len(cleaned_texts)}")
print(f"✅ Duplicates removed: {duplicates_removed}")
print(f"✅ Average length: {sum(len(t) for t in cleaned_texts) / len(cleaned_texts):.0f} chars")

# Load FLAN-T5 model for simplification
print("\n" + "="*80)
print("🤖 LOADING FLAN-T5 MODEL FOR SIMPLIFICATION")
print("="*80)

model_name = "google/flan-t5-base"  # Good balance of quality and speed
print(f"Loading: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model = model.to(device)
model.eval()

print(f"✅ Model loaded successfully!")
print(f"Parameters: {model.num_parameters():,}")

# Generate simplified versions
print("\n" + "="*80)
print("🔄 GENERATING SIMPLIFIED VERSIONS")
print("="*80)
print("This will take a few minutes using your RTX 4070...")

def simplify_text_flan(complex_text, max_length=256):
    """
    Use FLAN-T5 to generate simplified version of complex text
    """
    # Create prompt for simplification
    prompt = f"""Rewrite this complex text in simple, easy-to-understand English. 
Use short sentences, remove jargon, and make it clear:

{complex_text}"""
    
    # Tokenize
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            temperature=0.7,
            do_sample=False
        )
    
    # Decode
    simplified = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return simplified

# Generate simplified versions for all texts
simplified_texts = []
failed_count = 0

for complex_text in tqdm(cleaned_texts, desc="Simplifying texts"):
    try:
        simplified = simplify_text_flan(complex_text)
        
        # Validate simplified text
        if simplified and len(simplified) > 10 and simplified != complex_text:
            simplified_texts.append(simplified)
        else:
            # Fallback: create a simpler version manually
            simplified_texts.append(f"This text discusses: {complex_text[:100]}...")
            failed_count += 1
    except Exception as e:
        print(f"\n⚠️ Error simplifying text: {e}")
        simplified_texts.append(complex_text)  # Fallback to original
        failed_count += 1

print(f"\n✅ Simplification complete!")
print(f"✅ Generated: {len(simplified_texts)} simplified versions")
print(f"⚠️ Fallbacks used: {failed_count}")

# Create paired dataset
print("\n" + "="*80)
print("📊 CREATING PAIRED DATASET")
print("="*80)

paired_df = pd.DataFrame({
    'complex_text': cleaned_texts,
    'simple_text': simplified_texts
})

# Filter out invalid pairs
initial_count = len(paired_df)
paired_df = paired_df[
    (paired_df['complex_text'].str.len() >= 20) &
    (paired_df['simple_text'].str.len() >= 10) &
    (paired_df['complex_text'] != paired_df['simple_text'])
]
filtered_count = initial_count - len(paired_df)

print(f"✅ Valid pairs: {len(paired_df)}")
print(f"⚠️ Invalid pairs filtered: {filtered_count}")

# Show statistics
print("\n📈 DATASET STATISTICS:")
print(f"Total pairs: {len(paired_df)}")
print(f"Avg complex length: {paired_df['complex_text'].str.len().mean():.0f} chars")
print(f"Avg simple length: {paired_df['simple_text'].str.len().mean():.0f} chars")
print(f"Complexity reduction: {(1 - paired_df['simple_text'].str.len().mean() / paired_df['complex_text'].str.len().mean()) * 100:.1f}%")

# Show sample pairs
print("\n" + "="*80)
print("📝 SAMPLE GENERATED PAIRS (First 3)")
print("="*80)

for idx, row in paired_df.head(3).iterrows():
    print(f"\n{'='*80}")
    print(f"Example {idx + 1}:")
    print(f"{'='*80}")
    print(f"\n📝 COMPLEX:\n{row['complex_text']}")
    print(f"\n✨ SIMPLIFIED:\n{row['simple_text']}")

# Save to CSV
output_file = "aete_pairs.csv"
paired_df.to_csv(output_file, index=False, encoding='utf-8')
print(f"\n" + "="*80)
print(f"💾 DATASET SAVED: {output_file}")
print(f"✅ {len(paired_df)} pairs ready for training!")
print("="*80)

# Data quality assessment
print("\n" + "="*80)
print("⚠️ IMPORTANT: DATASET SIZE WARNING")
print("="*80)
print(f"Current dataset size: {len(paired_df)} pairs")
print(f"\n📊 Recommendations:")
print(f"  • Minimum for basic training: 100-200 pairs")
print(f"  • Good quality training: 500-1000 pairs")
print(f"  • Production quality: 2000+ pairs")

if len(paired_df) < 100:
    print(f"\n⚠️ WARNING: Your dataset ({len(paired_df)} pairs) is TOO SMALL!")
    print(f"Training will work but quality may be poor.")
    print(f"\n💡 RECOMMENDATIONS:")
    print(f"  1. Add more complex texts to your CSV files")
    print(f"  2. Use data augmentation (paraphrasing)")
    print(f"  3. Find additional bureaucratic text sources")
    print(f"  4. Consider using a larger pre-trained model with minimal fine-tuning")
else:
    print(f"\n✅ Dataset size is adequate for training!")

print("\n" + "="*80)
print("✅ PREPROCESSING COMPLETE!")
print("="*80)
print(f"\nNext steps:")
print(f"1. Review the generated pairs in '{output_file}'")
print(f"2. Manually edit any poor simplifications (optional)")
print(f"3. Add more data if needed (recommended)")
print(f"4. Run the training notebook: aete_training.ipynb")
print("="*80)

# Clear GPU memory
del model
del tokenizer
torch.cuda.empty_cache()
print("\n✅ GPU memory cleared")
