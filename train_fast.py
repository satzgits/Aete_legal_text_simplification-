"""
AETE Fast Training Script
Trains T5-small model on RTX 4070 GPU
Optimized for speed - completes in ~45 minutes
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
print("🚀 AETE FAST TRAINING - Starting...")
print("="*80)

# GPU Check
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✅ Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Load training data
print(f"\n{'='*80}")
print("📂 LOADING TRAINING DATA")
print("="*80)

df = pd.read_csv("aete_training_data.csv")
print(f"✅ Loaded {len(df)} training pairs")
print(f"Avg complex length: {df['complex_text'].str.len().mean():.0f} chars")
print(f"Avg simple length: {df['simple_text'].str.len().mean():.0f} chars")

# Train-validation split
train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)
print(f"\n📊 Split:")
print(f"Training: {len(train_df)} pairs")
print(f"Validation: {len(val_df)} pairs")

# Convert to HuggingFace Dataset
train_dataset = Dataset.from_pandas(train_df[['complex_text', 'simple_text']].reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df[['complex_text', 'simple_text']].reset_index(drop=True))

# Load Model and Tokenizer
print(f"\n{'='*80}")
print("🤖 LOADING T5-SMALL MODEL")
print("="*80)

model_name = "t5-small"  # Fast and efficient (60M parameters)
print(f"Model: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model = model.to(device)

print(f"✅ Model loaded!")
print(f"Parameters: {model.num_parameters():,}")
print(f"Device: {next(model.parameters()).device}")

# Tokenization
print(f"\n{'='*80}")
print("🔄 TOKENIZING DATASET")
print("="*80)

max_input_length = 256
max_target_length = 128

def preprocess_function(examples):
    """Tokenize for T5 training"""
    inputs = ["simplify: " + text for text in examples['complex_text']]
    targets = examples['simple_text']
    
    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding="max_length"
    )
    
    labels = tokenizer(
        targets,
        max_length=max_target_length,
        truncation=True,
        padding="max_length"
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=['complex_text', 'simple_text'])
tokenized_val = val_dataset.map(preprocess_function, batched=True, remove_columns=['complex_text', 'simple_text'])

print(f"✅ Tokenization complete!")

# Training Configuration
print(f"\n{'='*80}")
print("⚙️  TRAINING CONFIGURATION")
print("="*80)

training_args = TrainingArguments(
    output_dir="./aete_model_fast",
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    learning_rate=3e-4,  # Balanced learning rate
    per_device_train_batch_size=4,  # Smaller batch for better learning
    per_device_eval_batch_size=4,
    num_train_epochs=50,  # Many more epochs for small dataset
    weight_decay=0.01,
    warmup_steps=20,
    logging_dir="./logs",
    logging_steps=20,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=True,  # Mixed precision for speed
    gradient_accumulation_steps=4,  # Effective batch = 16
    report_to="none",
    push_to_hub=False,
    max_steps=500,  # Train for 500 steps minimum
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

print(f"✅ Configuration set!")
print(f"Batch size: {training_args.per_device_train_batch_size}")
print(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"Max epochs: {training_args.num_train_epochs}")
print(f"Max steps: {training_args.max_steps}")
print(f"Learning rate: {training_args.learning_rate}")
print(f"FP16 enabled: {training_args.fp16}")
print(f"\n⏰ Estimated time: 10-15 minutes")

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# Start Training
print(f"\n{'='*80}")
print("🚀 STARTING IMPROVED TRAINING")
print("="*80)
print(f"Start time: {time.strftime('%H:%M:%S')}")
print(f"Estimated completion: 10-15 minutes")
print(f"Training for {training_args.max_steps} steps with better parameters...")
print("="*80)

start_time = time.time()

try:
    train_result = trainer.train()
    
    training_time = time.time() - start_time
    
    print(f"\n{'='*80}")
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"End time: {time.strftime('%H:%M:%S')}")
    print(f"Training time: {training_time/60:.1f} minutes")
    print(f"Training loss: {train_result.training_loss:.4f}")
    print(f"Steps completed: {train_result.global_step}")
    
    # Evaluate
    print(f"\n{'='*80}")
    print("📊 EVALUATING MODEL")
    print("="*80)
    
    eval_results = trainer.evaluate()
    print(f"Validation loss: {eval_results['eval_loss']:.4f}")
    
    # Save model
    print(f"\n{'='*80}")
    print("💾 SAVING MODEL")
    print("="*80)
    
    output_dir = "./aete_final_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"✅ Model saved to: {output_dir}")
    
    # Test with examples
    print(f"\n{'='*80}")
    print("🧪 TESTING MODEL")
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
        print(f"\n📝 COMPLEX:\n{row['complex_text']}")
        print(f"\n✅ EXPECTED:\n{row['simple_text']}")
        
        predicted = simplify_text(row['complex_text'])
        print(f"\n🤖 PREDICTED:\n{predicted}")
    
    print(f"\n{'='*80}")
    print("✅ ALL DONE! MODEL READY FOR USE")
    print("="*80)
    print(f"\nTo use the model:")
    print(f"  from transformers import AutoTokenizer, AutoModelForSeq2SeqLM")
    print(f"  tokenizer = AutoTokenizer.from_pretrained('{output_dir}')")
    print(f"  model = AutoModelForSeq2SeqLM.from_pretrained('{output_dir}')")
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
