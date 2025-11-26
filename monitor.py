"""
Real-time Training Monitor
Shows live training progress
"""
import os
import time
from datetime import datetime

print("\n" + "="*80)
print("📊 AETE TRAINING MONITOR - Live Progress")
print("="*80)
print("Refreshing every 30 seconds... (Press Ctrl+C to stop monitoring)")
print("="*80 + "\n")

start_time = time.time()

while True:
    try:
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print("\n" + "="*80)
        print(f"📊 TRAINING STATUS - {datetime.now().strftime('%H:%M:%S')}")
        print("="*80)
        
        elapsed = time.time() - start_time
        print(f"\n⏱️  Monitoring for: {elapsed/60:.1f} minutes")
        
        # Check model directory
        if os.path.exists("aete_model_fast"):
            checkpoints = [d for d in os.listdir("aete_model_fast") if d.startswith("checkpoint-")]
            if checkpoints:
                latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[1]))
                step_num = int(latest_checkpoint.split('-')[1])
                progress = (step_num / 500) * 100
                
                print(f"\n✅ Training Status: IN PROGRESS")
                print(f"   Current Step: {step_num}/500")
                print(f"   Progress: {progress:.1f}%")
                print(f"   Latest Checkpoint: {latest_checkpoint}")
                
                # Progress bar
                bar_length = 50
                filled = int(bar_length * step_num / 500)
                bar = '█' * filled + '░' * (bar_length - filled)
                print(f"\n   [{bar}] {progress:.1f}%")
                
                # Time estimate
                if step_num > 20:
                    time_per_step = elapsed / step_num
                    remaining_steps = 500 - step_num
                    eta_seconds = time_per_step * remaining_steps
                    eta_minutes = eta_seconds / 60
                    print(f"\n   ⏰ Estimated time remaining: {eta_minutes:.1f} minutes")
            else:
                print(f"\n⏳ Training Status: INITIALIZING...")
                print(f"   Loading model and preparing data...")
        else:
            print(f"\n⏳ Training Status: STARTING...")
            print(f"   Setting up training environment...")
        
        # Check if final model exists
        if os.path.exists("aete_final_model"):
            print(f"\n🎉 TRAINING COMPLETE!")
            print(f"   Final model saved!")
            print(f"\n   Next step: Run 'python demo.py' to test the model")
            break
        
        print("\n" + "="*80)
        print("ℹ️  Training in background...")
        print("   You can continue using VS Code normally")
        print("   The model will auto-save every 100 steps")
        print("="*80)
        
        time.sleep(30)  # Update every 30 seconds
        
    except KeyboardInterrupt:
        print("\n\n" + "="*80)
        print("👋 Monitoring stopped")
        print("="*80)
        print("Training continues in background!")
        print("Run this script again to check progress.")
        print("="*80)
        break

print("\n✅ Monitor closed\n")
