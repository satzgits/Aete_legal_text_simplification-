"""
Quick Status Check Script
"""
import os
import time

print("="*80)
print("📊 AETE TRAINING STATUS")
print("="*80)
print(f"Time: {time.strftime('%H:%M:%S')}\n")

# Check if training data exists
if os.path.exists("aete_training_data.csv"):
    print("✅ Training data: Ready (38 pairs)")
else:
    print("❌ Training data: Not found")

# Check if training started
if os.path.exists("aete_model_fast"):
    checkpoints = [d for d in os.listdir("aete_model_fast") if d.startswith("checkpoint")]
    if checkpoints:
        print(f"✅ Training: In progress ({len(checkpoints)} checkpoints saved)")
        print(f"   Latest: {max(checkpoints)}")
    else:
        print("⏳ Training: Starting...")
else:
    print("⏳ Training: Not started yet")

# Check if final model exists
if os.path.exists("aete_final_model"):
    print("✅ Final model: COMPLETE!")
    print("\n🎉 Training finished! Run: python demo.py")
else:
    print("⏳ Final model: Training in progress...")

print("\n" + "="*80)
print("💡 NEXT STEPS:")
print("="*80)
if os.path.exists("aete_final_model"):
    print("1. Run: python demo.py")
    print("2. Open browser to http://localhost:7860")
    print("3. Test simplification with complex texts!")
else:
    print("1. Wait for training to complete (~45 minutes)")
    print("2. Check status with: python status.py")
    print("3. Model will auto-save to ./aete_final_model")

print("="*80)
