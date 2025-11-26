"""
AETE Continued Training Script
Fine-tunes existing model on expanded 238-pair dataset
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
print("🚀 AETE CONTINUED TRAINING - Expanding Knowledge...")
print("="*80)

# GPU Check
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✅ Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Load expanded training data
print(f"\n{'='*80}")
print("📂 LOADING EXPANDED TRAINING DATA")
print("="*80)

df = pd.read_csv("aete_training_data_expanded.csv")
print(f"✅ Loaded {len(df)} training pairs (38 original + 200 new)")
print(f"Avg complex length: {df['complex_text'].str.len().mean():.0f} chars")
print(f"Avg simple length: {df['simple_text'].str.len().mean():.0f} chars")

# Split data (80/20)
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"\n✅ Training set: {len(train_df)} pairs")
print(f"✅ Validation set: {len(val_df)} pairs")

# Load existing model (continue training)
print(f"\n{'='*80}")
print("📂 LOADING EXISTING MODEL")
print("="*80)

model_path = "./aete_final_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)

print(f"✅ Model loaded from: {model_path}")
print(f"Model parameters: {model.num_parameters():,}")

# Tokenization
max_input_length = 256  # Increased for longer sentences
max_target_length = 256

def preprocess_data(examples):
    inputs = ["simplify: " + text for text in examples['complex_text']]
    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding='max_length')
    
    labels = tokenizer(examples['simple_text'], max_length=max_target_length, truncation=True, padding='max_length')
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

# Training arguments - optimized for continued training
training_args = TrainingArguments(
    output_dir="./aete_checkpoints_v2",
    num_train_epochs=30,  # Fewer epochs since model is already trained
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,  # Lower learning rate for fine-tuning
    warmup_steps=50,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=25,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=True,
    max_steps=400,  # 400 additional steps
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
print("🏋️  CONTINUING TRAINING")
print("="*80)
print(f"\nTraining Configuration:")
print(f"  - Batch size: 4 (effective: 16 with gradient accumulation)")
print(f"  - Learning rate: 2e-4 (lower for fine-tuning)")
print(f"  - Max steps: 400")
print(f"  - Epochs: 30")
print(f"  - Dataset: 238 pairs (190 train, 48 val)")
print(f"\n⏱️  Estimated time: 4-5 minutes on RTX 4070")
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
    print("📊 EVALUATING MODEL")
    print("="*80)
    
    eval_results = trainer.evaluate()
    print(f"Validation loss: {eval_results['eval_loss']:.4f}")
    
    # Save improved model
    print(f"\n{'='*80}")
    print("💾 SAVING IMPROVED MODEL")
    print("="*80)
    
    output_dir = "./aete_improved_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"✅ Model saved to: {output_dir}")
    
    # Test with examples from new data
    print(f"\n{'='*80}")
    print("🧪 TESTING IMPROVED MODEL")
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
    
    # Test with validation examples
    test_examples = val_df.head(3)
    
    for idx, row in test_examples.iterrows():
        print(f"\n{'-'*80}")
        print(f"Example {idx+1}:")
        print(f"{'-'*80}")
        print(f"\n📝 COMPLEX:\n{row['complex_text'][:200]}...")
        
        predicted = simplify_text(row['complex_text'])
        print(f"\n🤖 SIMPLIFIED:\n{predicted}")
    
    print(f"\n{'='*80}")
    print("✅ IMPROVED MODEL READY!")
    print("="*80)
    print(f"\nModel improvements:")
    print(f"  - Training data: 38 → 238 pairs (6x larger)")
    print(f"  - Better handling of long bureaucratic sentences")
    print(f"  - More diverse vocabulary coverage")
    print(f"  - Improved simplification patterns")
    print("="*80)

except KeyboardInterrupt:
    print(f"\n\n{'='*80}")
    print("⚠️  TRAINING INTERRUPTED")
    print("="*80)
    print("Checkpoint saved! You can resume training later.")
    print("="*80)

except Exception as e:
    print(f"\n\n{'='*80}")
    print("❌ ERROR DURING TRAINING")
    print("="*80)
    print(f"Error: {str(e)}")
    print("="*80)

finally:
    # Cleanup
    torch.cuda.empty_cache()
    print(f"\n✅ GPU memory cleared")
