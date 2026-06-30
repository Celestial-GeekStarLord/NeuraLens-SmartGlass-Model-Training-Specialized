import torch
from ultralytics import YOLO
import os

def on_train_epoch_end(trainer):
    """
    Triggers at the end of each epoch to back up metrics safely.
    """
    epoch = trainer.epoch + 1
    metrics = getattr(trainer, 'metrics', {})
    map50 = metrics.get('metrics/mAP50(B)', metrics.get('metrics/mAP50', 0.0))
    map95 = metrics.get('metrics/mAP50-95(B)', metrics.get('metrics/mAP50-95', 0.0))
    
    print(f"\n📢 [CALLBACK] Epoch {epoch} complete! Current mAP50: {map50:.4f}")
    
    log_file_path = r"C:\Users\Lucas Dev\Downloads\neuralens_generalized\training_status.txt"
    try:
        with open(log_file_path, "a") as f:
            f.write(f"Epoch {epoch}: mAP50={map50:.4f}, mAP50-95={map95:.4f}\n")
    except Exception as e:
        print(f"⚠️ Could not write to log file: {e}")


def main():
    torch.backends.cudnn.benchmark = True 
    torch.cuda.empty_cache()
    DATA_YAML = r"C:\Users\Lucas Dev\Downloads\neuralens.v2-v2.yolov8\data.yaml"
    # 🎯 HARDCODED TARGET PATH TO YOUR 12-EPOCH CHECKPOINT
    checkpoint_path = r"C:\Users\Lucas Dev\Downloads\neuralens.v2-v2.yolov8\runs\detect\runs\detect\NeuraLens_Nano\pi_optimized_run\weights\last.pt"
    
    print(f"--- Resuming YOLO26 Training on {torch.cuda.get_device_name(0)} ---")
    
    if os.path.exists(checkpoint_path):
        print(f"🔄 Checkpoint found! Resuming seamlessly from: {checkpoint_path}")
        # Load the checkpoint directly as the model
        model = YOLO(checkpoint_path) 
    else:
        raise FileNotFoundError(f"❌ Could not find your checkpoint at: {checkpoint_path}\nPlease double-check the path folder names!")

    # Register the callback tracker
    model.add_callback("on_train_epoch_end", on_train_epoch_end)

    # Hardware & Dataset Constraints for 48k Images
    IMG_SIZE = 640        
    BATCH_SIZE = 16  
    EPOCHS = 30       
    DEVICE = 0       

    model.train(
        data=DATA_YAML,
        resume=True,    # ✅ FIX 2: Dynamically swaps between True/False depending on existence
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=4,             
        patience=5,            
        cache=False,           
        amp=True,              
        plots=True,         
        
        # Saves explicitly under your custom directory hierarchy
        project="runs/detect/NeuraLens_Nano", 
        name="pi_optimized_run",  
        
        optimizer="MuSGD",     
        lr0=0.01,              
        lrf=0.01,           
        cos_lr=True,            
        
        # Edge Optimizations
        mosaic=0.4,            
        mixup=0.0,              
        copy_paste=0.0,     
        degrees=0.0,        
        scale=0.5,
        translate=0.1,     
        hsv_h=0.015,
        hsv_s=0.5,              
        hsv_v=0.3,
        close_mosaic=3          
    )

if __name__ == "__main__":
    main()