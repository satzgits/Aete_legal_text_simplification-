"""
AETE Final Training Script
Trains on comprehensive 738-pair dataset (bureaucratic + legal texts)
"""

import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
import time
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🚀 AETE FINAL TRAINING - Comprehensive Legal + Bureaucratic Dataset")
print("="*80)

# GPU Check
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✅ Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Load final training data
print(f"\n{'='*80}")
print("📂 LOADING FINAL TRAINING DATA")
print("="*80)

df = pd.read_csv("aete_training_data_final.csv")
print(f"✅ Loaded {len(df)} training pairs")
print(f"   - Original bureaucratic: 38 pairs")
print(f"   - Policy documents: 200 pairs")
print(f"   - Indian legal texts: 500 pairs")
print(f"\nAvg complex length: {df['complex_text'].str.len().mean():.0f} chars")
print(f"Avg simple length: {df['simple_text'].str.len().mean():.0f} chars")

# Split data (80/20)
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"\n✅ Training set: {len(train_df)} pairs")
print(f"✅ Validation set: {len(val_df)} pairs")

# Load previous model (continue training)
print(f"\n{'='*80}")
print("📂 LOADING IMPROVED MODEL")
print("="*80)

model_path = "./aete_improved_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)

print(f"✅ Model loaded from: {model_path}")
print(f"Model parameters: {model.num_parameters():,}")

# Tokenization
max_input_length = 256
max_target_length = 256

def preprocess_data(examples):
    # Handle both single and batch inputs
    if isinstance(examples['complex_text'], str):
        inputs = ["simplify: " + examples['complex_text']]
        targets = [examples['simple_text']]
    else:
        inputs = ["simplify: " + str(text) for text in examples['complex_text']]
        targets = [str(text) for text in examples['simple_text']]
    
    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding='max_length')
    labels = tokenizer(targets, max_length=max_target_length, truncation=True, padding='max_length')
    model_inputs["labels"] = labels["input_ids"]
    
    return model_inputs

print(f"\n{'='*80}")
print("🔄 TOKENIZING DATA")
print("="*80)

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

train_dataset = train_dataset.map(preprocess_data, batched=True, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(preprocess_data, batched=True, remove_columns=val_dataset.column_names)

print("✅ Tokenization complete!")

# Training arguments - optimized for larger dataset
training_args = TrainingArguments(
    output_dir="./aete_checkpoints_final",
    num_train_epochs=25,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1.5e-4,  # Slightly lower for stability
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=150,
    save_strategy="steps",
    save_steps=300,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=True,
    max_steps=600,  # 600 steps for comprehensive training
    report_to="none",
    remove_unused_columns=False,
)

# Data collator
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# Training
print(f"\n{'='*80}")
print("🏋️  FINAL COMPREHENSIVE TRAINING")
print("="*80)
print(f"\nTraining Configuration:")
print(f"  - Batch size: 4 (effective: 16 with gradient accumulation)")
print(f"  - Learning rate: 1.5e-4")
print(f"  - Max steps: 600")
print(f"  - Epochs: 25")
print(f"  - Dataset: 738 pairs (590 train, 148 val)")
print(f"  - Data: Bureaucratic + Policy + Legal texts")
print(f"\n⏱️  Estimated time: 5-6 minutes on RTX 4070")
print("="*80)

try:
    start_time = time.time()
    
    train_result = trainer.train()
    
    end_time = time.time()
    training_time = (end_time - start_time) / 60
    
    print(f"\n{'='*80}")
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"Training time: {training_time:.2f} minutes")
    print(f"Training loss: {train_result.training_loss:.4f}")
    print(f"Steps completed: {train_result.global_step}")
    
    # Evaluate
    print(f"\n{'='*80}")
    print("📊 EVALUATING FINAL MODEL")
    print("="*80)
    
    eval_results = trainer.evaluate()
    print(f"Validation loss: {eval_results['eval_loss']:.4f}")
    
    # Save final model
    print(f"\n{'='*80}")
    print("💾 SAVING FINAL MODEL")
    print("="*80)
    
    output_dir = "./aete_legal_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"✅ Model saved to: {output_dir}")
    
    # Test with examples
    print(f"\n{'='*80}")
    print("🧪 TESTING FINAL MODEL")
    print("="*80)
    
    def simplify_text(complex_text):
        inputs = tokenizer(
            "simplify: " + complex_text,
            return_tensors="pt",
            max_length=max_input_length,
            truncation=True
        ).to(device)
        
        outputs = model.generate(
            **inputs,
            max_length=max_target_length,
            num_beams=4,
            early_stopping=True
        )
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Test with diverse examples
    test_examples = val_df.sample(5)
    
    for idx, (_, row) in enumerate(test_examples.iterrows(), 1):
        print(f"\n{'-'*80}")
        print(f"Example {idx}:")
        print(f"{'-'*80}")
        print(f"\n📝 COMPLEX:\n{row['complex_text'][:200]}")
        
        predicted = simplify_text(row['complex_text'])
        print(f"\n🤖 SIMPLIFIED:\n{predicted}")
    
    print(f"\n{'='*80}")
    print("✅ FINAL MODEL READY!")
    print("="*80)
    print(f"\nModel trained on:")
    print(f"  - 738 total training pairs (3x larger than before)")
    print(f"  - Bureaucratic texts (38 pairs)")
    print(f"  - Policy documents (200 pairs)")
    print(f"  - Indian legal texts (500 pairs)")
    print(f"\nCapabilities:")
    print(f"  - Simplifies complex legal language")
    print(f"  - Handles bureaucratic policy documents")
    print(f"  - Processes Indian Constitution, IPC, CrPC texts")
    print(f"  - Works on sentences 50-400 characters")
    print("="*80)

except KeyboardInterrupt:
    print(f"\n\n{'='*80}")
    print("⚠️  TRAINING INTERRUPTED")
    print("="*80)

except Exception as e:
    print(f"\n\n{'='*80}")
    print("❌ ERROR DURING TRAINING")
    print("="*80)
    print(f"Error: {str(e)}")
    print("="*80)

finally:
    torch.cuda.empty_cache()
    print(f"\n✅ GPU memory cleared")
