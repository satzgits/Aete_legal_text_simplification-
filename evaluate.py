"""
AETE Model Evaluation Script
Calculates BLEU, ROUGE, and Readability metrics
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu.metrics import BLEU
from rouge_score import rouge_scorer
import textstat
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("📊 AETE MODEL EVALUATION")
print("="*80)

# Load model
print("\n📂 Loading model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model_path = "./aete_legal_model"  # Updated to use final legal model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
model.eval()

print("✅ Final legal model loaded successfully!")

# Load test data
print("\n📂 Loading test data...")
df = pd.read_csv("aete_training_data_final.csv")  # Updated to use final dataset
# Use last 148 examples as test set (20% of 738)
test_df = df.tail(148).reset_index(drop=True)
print(f"✅ Loaded {len(test_df)} test examples")

# Simplification function
def simplify_text(complex_text):
    inputs = tokenizer(
        "simplify: " + complex_text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=128,
            num_beams=4,
            early_stopping=True
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Generate predictions
print("\n🤖 Generating predictions...")
predictions = []
references = []
complex_texts = []

for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    pred = simplify_text(row['complex_text'])
    predictions.append(pred)
    references.append(row['simple_text'])
    complex_texts.append(row['complex_text'])

print("✅ Predictions generated!")

# Calculate BLEU Score
print(f"\n{'='*80}")
print("📈 CALCULATING BLEU SCORE")
print("="*80)

bleu = BLEU()
bleu_score = bleu.corpus_score(predictions, [references])
print(f"\n✅ BLEU Score: {bleu_score.score:.2f}/100")
print(f"   (Measures similarity to reference translations)")
print(f"   - Score > 40: Excellent")
print(f"   - Score 30-40: Good")
print(f"   - Score 20-30: Acceptable")
print(f"   - Score < 20: Needs improvement")

# Calculate ROUGE Scores
print(f"\n{'='*80}")
print("📈 CALCULATING ROUGE SCORES")
print("="*80)

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}

for pred, ref in zip(predictions, references):
    scores = scorer.score(ref, pred)
    rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
    rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
    rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)

print(f"\n✅ ROUGE-1 (Unigram overlap): {np.mean(rouge_scores['rouge1']):.3f}")
print(f"✅ ROUGE-2 (Bigram overlap):  {np.mean(rouge_scores['rouge2']):.3f}")
print(f"✅ ROUGE-L (Longest common):  {np.mean(rouge_scores['rougeL']):.3f}")
print(f"\n   (ROUGE scores range 0-1, higher is better)")
print(f"   - Score > 0.5: Excellent")
print(f"   - Score 0.3-0.5: Good")
print(f"   - Score < 0.3: Needs improvement")

# Calculate Readability Improvement
print(f"\n{'='*80}")
print("📈 CALCULATING READABILITY (FLESCH-KINCAID)")
print("="*80)

complex_readability = []
simple_readability = []

for complex_text, pred in zip(complex_texts, predictions):
    # Flesch Reading Ease (higher = easier to read)
    complex_score = textstat.flesch_reading_ease(complex_text)
    simple_score = textstat.flesch_reading_ease(pred)
    
    complex_readability.append(complex_score)
    simple_readability.append(simple_score)

avg_complex = np.mean(complex_readability)
avg_simple = np.mean(simple_readability)
improvement = avg_simple - avg_complex

print(f"\n✅ Complex Text Readability:    {avg_complex:.1f}")
print(f"✅ Simplified Text Readability: {avg_simple:.1f}")
print(f"✅ Improvement:                 {improvement:+.1f} points")

print(f"\n   Flesch Reading Ease Scale:")
print(f"   - 90-100: Very Easy (5th grade)")
print(f"   - 80-90:  Easy (6th grade)")
print(f"   - 70-80:  Fairly Easy (7th grade)")
print(f"   - 60-70:  Standard (8th-9th grade)")
print(f"   - 50-60:  Fairly Difficult (10th-12th grade)")
print(f"   - 30-50:  Difficult (College)")
print(f"   - 0-30:   Very Difficult (College graduate)")

# Summary
print(f"\n{'='*80}")
print("📋 EVALUATION SUMMARY")
print("="*80)
print(f"\n{'Metric':<25} {'Score':<15} {'Status'}")
print("-"*80)
print(f"{'BLEU Score':<25} {bleu_score.score:.2f}/100{' '*7} {'✅ ' + ('Excellent' if bleu_score.score > 40 else 'Good' if bleu_score.score > 30 else 'Acceptable' if bleu_score.score > 20 else 'Needs Work')}")
print(f"{'ROUGE-1 (F1)':<25} {np.mean(rouge_scores['rouge1']):.3f}{' '*11} {'✅ ' + ('Excellent' if np.mean(rouge_scores['rouge1']) > 0.5 else 'Good' if np.mean(rouge_scores['rouge1']) > 0.3 else 'Needs Work')}")
print(f"{'ROUGE-2 (F1)':<25} {np.mean(rouge_scores['rouge2']):.3f}{' '*11} {'✅ ' + ('Excellent' if np.mean(rouge_scores['rouge2']) > 0.5 else 'Good' if np.mean(rouge_scores['rouge2']) > 0.3 else 'Needs Work')}")
print(f"{'ROUGE-L (F1)':<25} {np.mean(rouge_scores['rougeL']):.3f}{' '*11} {'✅ ' + ('Excellent' if np.mean(rouge_scores['rougeL']) > 0.5 else 'Good' if np.mean(rouge_scores['rougeL']) > 0.3 else 'Needs Work')}")
print(f"{'Readability Improvement':<25} {improvement:+.1f} points{' '*5} {'✅ Easier to read' if improvement > 0 else '⚠️  No improvement'}")

# Show examples
print(f"\n{'='*80}")
print("🧪 SAMPLE PREDICTIONS")
print("="*80)

for i in range(min(3, len(test_df))):
    print(f"\n{'-'*80}")
    print(f"Example {i+1}:")
    print(f"{'-'*80}")
    print(f"\n📝 COMPLEX ({textstat.flesch_reading_ease(complex_texts[i]):.1f} readability):")
    print(f"{complex_texts[i]}")
    print(f"\n✅ EXPECTED:")
    print(f"{references[i]}")
    print(f"\n🤖 PREDICTED ({textstat.flesch_reading_ease(predictions[i]):.1f} readability):")
    print(f"{predictions[i]}")
    
    # Individual scores
    scores = scorer.score(references[i], predictions[i])
    print(f"\n   ROUGE-L: {scores['rougeL'].fmeasure:.3f}")

print(f"\n{'='*80}")
print("✅ EVALUATION COMPLETE!")
print("="*80)
