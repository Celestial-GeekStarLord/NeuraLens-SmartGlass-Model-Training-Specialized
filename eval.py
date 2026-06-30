import os
import torch
from ultralytics import YOLO

def count_dataset_components(data_yaml_path):
    """
    Parses data.yaml manually to extract layout paths safely.
    """
    print("\n🔍 Analyzing Specialized Dataset Distributions...")
    try:
        data = {}
        with open(data_yaml_path, 'r', errors='ignore') as f:
            for line in f:
                if ':' in line and not line.strip().startswith('#'):
                    key, value = line.split(':', 1)
                    data[key.strip()] = value.split('#')[0].strip().strip("'").strip('"')

        path_root = data.get('path', '')
        if path_root == '.' or path_root == '':
            path_root = os.path.dirname(data_yaml_path)
            
        splits = ['train', 'val', 'test']
        counts = {}
        
        for split in splits:
            if split in data:
                split_path = data[split]
                img_dir = os.path.normpath(split_path if os.path.isabs(split_path) else os.path.join(path_root, split_path))
                lbl_dir = img_dir.replace("images", "labels")
                
                if os.path.exists(img_dir):
                    images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
                    img_count = len(images)
                    
                    instance_count = 0
                    if os.path.exists(lbl_dir):
                        for lbl_file in os.listdir(lbl_dir):
                            if lbl_file.lower().endswith('.txt'):
                                try:
                                    with open(os.path.join(lbl_dir, lbl_file), 'r') as f:
                                        instance_count += sum(1 for line in f if line.strip())
                                except Exception:
                                    pass
                                    
                    counts[split] = {"images": img_count, "instances": instance_count}
                    print(f" 📂 Match Found [{split.upper()}]: {img_count} Images | {instance_count} Instances")
                else:
                    counts[split] = {"images": 0, "instances": 0}
        return counts
    except Exception as e:
        print(f"⚠️ Could not parse dataset folder counts: {e}")
        return None

def get_file_size_mb(path):
    """Calculates disk footprint in MB safely."""
    try:
        return f"{os.path.getsize(path) / (1024 * 1024):.2f} MB"
    except Exception:
        return "N/A"

def main():
    # PATH CONFIGURATIONS TRACKING YOUR CURRENT SPECIALIZED DIRECTORY
    weights_path = r"C:\Users\Lucas Dev\Downloads\neuralens.v2-v2.yolov8\runs\neuralens\weights\best.pt"
    data_yaml_path = r"C:\Users\Lucas Dev\Downloads\neuralens.v2-v2.yolov8\data.yaml"

    if not os.path.exists(weights_path):
        print(f"❌ Target weights file not found at: {weights_path}")
        return

    # 1. Gather Dataset Metrics Safely
    dataset_profile = count_dataset_components(data_yaml_path)

    try:
        # Explicitly declare task type for ONNX runtime processing
        model = YOLO(weights_path, task="detect")

        # Get the actual model file size on disk
        model_disk_size = get_file_size_mb(weights_path)

        # 2. Extract Complexity Values (Only works if analyzing a standard PyTorch .pt weight file)
        layers, params, gflops = "N/A", "N/A", "N/A"
        if weights_path.lower().endswith('.pt'):
            print("\n=== Architectural Complexity Metrics ===")
            try:
                info = model.info(detailed=False, verbose=False)
                layers = info[0]
                params = f"{info[1] / 1e6:.2f}M"
                gflops = f"{info[3]:.1f}"
            except Exception:
                pass
        else:
            print("\n📊 Model Format: ONNX Deployment Engine (Skipping deep PyTorch structural parsing)")

        # 3. Run validation split
        print("\n=== Running Dataset Validation Loop ===")
        metrics = model.val(
            data=data_yaml_path,
            split="val",
            imgsz=640,
            device=0,      # Force CUDA GPU processing
            verbose=False
        )

        # 4. Print Summary Table
        print("\n" + "="*80)
        print("📊 ISOLATED SPECIALIZED MODEL PERFORMANCE METRICS")
        print("="*80)
        print(f"• Model File Target:   {os.path.basename(weights_path)}")
        print(f"• Model Disk Size:     {model_disk_size}")  # Added size metric here
        print(f"• mAP50:               {metrics.box.map50:.4f}")
        print(f"• mAP50-95:            {metrics.box.map:.4f}")
        if dataset_profile:
            print("-" * 80)
            print(f"• Train Split Count:   {dataset_profile.get('train', {}).get('images', 0)} images")
            print(f"• Valid Split Count:   {dataset_profile.get('val', {}).get('images', 0)} images")
        print("="*80)

    except Exception as e:
        print(f"\n❌ Execution interrupted during verification: {e}")

if __name__ == "__main__":
    main()