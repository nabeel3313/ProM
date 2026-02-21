"""
Face Emotion Detection Model Training using YOLOv8
Trains a YOLOv8 model to detect and classify facial emotions
"""

import os
import yaml
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

def create_dataset_yaml(data_path='face_emotion_dataset'):
    """Create dataset configuration file for YOLOv8"""
    
    # Emotion classes (7 basic emotions)
    classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    # Create YAML configuration
    dataset_config = {
        'path': str(Path(data_path).absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(classes),
        'names': {i: name for i, name in enumerate(classes)}
    }
    
    # Save YAML file
    with open('face_emotion_dataset.yaml', 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print("Dataset configuration saved as 'face_emotion_dataset.yaml'")
    return dataset_config

def prepare_dataset_structure(base_path='face_emotion_dataset'):
    """Create the required directory structure for YOLOv8 training"""
    
    directories = [
        'train/images',
        'train/labels',
        'val/images', 
        'val/labels',
        'test/images',
        'test/labels'
    ]
    
    for directory in directories:
        full_path = os.path.join(base_path, directory)
        os.makedirs(full_path, exist_ok=True)
        print(f"Created directory: {full_path}")
    
    print("\nDataset structure created. Please organize your data as follows:")
    print(f"{base_path}/")
    print("  ├── train/")
    print("  │   ├── images/  (training images)")
    print("  │   └── labels/  (YOLO format .txt files)")
    print("  ├── val/")
    print("  │   ├── images/  (validation images)")
    print("  │   └── labels/  (YOLO format .txt files)")
    print("  └── test/")
    print("      ├── images/  (test images)")
    print("      └── labels/  (YOLO format .txt files)")
    print("\nLabel format: class_id center_x center_y width height (normalized 0-1)")

def convert_to_yolo_format(annotation_file, image_width, image_height, class_mapping):
    """
    Convert bounding box annotations to YOLO format
    
    Args:
        annotation_file: Path to annotation file (CSV, JSON, etc.)
        image_width: Width of the image
        image_height: Height of the image  
        class_mapping: Dictionary mapping emotion names to class IDs
    
    Returns:
        YOLO format string: "class_id center_x center_y width height"
    """
    # This is a template function - implement based on your annotation format
    # Example for CSV format: emotion,x,y,width,height
    
    yolo_annotations = []
    
    # Example implementation (modify based on your data format):
    # with open(annotation_file, 'r') as f:
    #     for line in f:
    #         parts = line.strip().split(',')
    #         emotion = parts[0]
    #         x, y, w, h = map(int, parts[1:5])
    #         
    #         # Convert to YOLO format (normalized)
    #         center_x = (x + w/2) / image_width
    #         center_y = (y + h/2) / image_height
    #         norm_width = w / image_width
    #         norm_height = h / image_height
    #         
    #         class_id = class_mapping.get(emotion, 0)
    #         yolo_line = f"{class_id} {center_x} {center_y} {norm_width} {norm_height}"
    #         yolo_annotations.append(yolo_line)
    
    return yolo_annotations

def train_face_emotion_model(dataset_yaml='face_emotion_dataset.yaml', epochs=100):
    """Train YOLOv8 model for face emotion detection"""
    
    # Check if dataset configuration exists
    if not os.path.exists(dataset_yaml):
        print(f"Dataset configuration {dataset_yaml} not found!")
        print("Creating default configuration...")
        create_dataset_yaml()
        prepare_dataset_structure()
        print("Please prepare your dataset and run again.")
        return None
    
    # Load pre-trained YOLOv8 model
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')  # Use nano version for faster training
    
    # Train the model
    print("Starting training...")
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=640,
        batch=16,
        name='face_emotion_detection',
        patience=20,
        save=True,
        plots=True,
        val=True
    )
    
    # Export the trained model
    model_path = model.export(format='pt')
    print(f"Model exported to: {model_path}")
    
    # Copy to project directory
    import shutil
    shutil.copy(model_path, 'face_emotion_model.pt')
    print("Model saved as 'face_emotion_model.pt'")
    
    return model

def test_model(model_path='face_emotion_model.pt', test_image=None):
    """Test the trained model on a sample image"""
    
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found!")
        return
    
    # Load trained model
    model = YOLO(model_path)
    
    if test_image and os.path.exists(test_image):
        # Test on provided image
        results = model(test_image)
        
        # Display results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    emotion = model.names[class_id]
                    print(f"Detected: {emotion} (confidence: {confidence:.2f})")
            else:
                print("No faces detected")
    else:
        print("No test image provided or image not found")
        print("Model loaded successfully and ready for inference")

def create_sample_training_script():
    """Create a sample training script with data preparation"""
    
    script_content = '''
# Sample Face Emotion Training Script
# 1. Download FER2013 or similar face emotion dataset
# 2. Organize data in YOLO format
# 3. Run this script

from face_emotion_training import *

# Step 1: Create dataset structure
prepare_dataset_structure('face_emotion_dataset')

# Step 2: Create dataset configuration
create_dataset_yaml('face_emotion_dataset')

# Step 3: Prepare your data (implement data conversion)
# - Convert your annotations to YOLO format
# - Split data into train/val/test sets
# - Place images and labels in respective folders

# Step 4: Train the model
model = train_face_emotion_model('face_emotion_dataset.yaml', epochs=50)

# Step 5: Test the model
test_model('face_emotion_model.pt', 'test_image.jpg')
'''
    
    with open('train_face_emotion.py', 'w') as f:
        f.write(script_content)
    
    print("Sample training script created: 'train_face_emotion.py'")

if __name__ == "__main__":
    print("Face Emotion Detection Model Training")
    print("=====================================")
    
    # Create sample training script
    create_sample_training_script()
    
    # Check if dataset exists
    if os.path.exists('face_emotion_dataset'):
        print("Dataset found. Starting training...")
        model = train_face_emotion_model(epochs=50)
    else:
        print("Dataset not found. Creating structure...")
        prepare_dataset_structure()
        create_dataset_yaml()
        
        print("\nDataset structure created!")
        print("Please:")
        print("1. Download a face emotion dataset (e.g., FER2013)")
        print("2. Convert annotations to YOLO format")
        print("3. Place images and labels in the created directories")
        print("4. Run this script again to start training")
        
        # Create example data preparation script
        example_script = '''
# Example data preparation for FER2013 dataset
import pandas as pd
import numpy as np
from PIL import Image
import os

def prepare_fer2013_data():
    """Convert FER2013 CSV to YOLO format"""
    # Load FER2013 data
    df = pd.read_csv('fer2013.csv')
    
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    for idx, row in df.iterrows():
        # Convert pixel string to image
        pixels = np.array(row['pixels'].split(), dtype=int)
        image = pixels.reshape(48, 48)
        
        # Save image
        emotion = emotions[row['emotion']]
        usage = row['Usage'].lower()  # Training, PublicTest, PrivateTest
        
        if usage == 'training':
            split = 'train'
        elif usage == 'publictest':
            split = 'val'
        else:
            split = 'test'
        
        # Save image
        img_path = f'face_emotion_dataset/{split}/images/{idx:05d}.jpg'
        Image.fromarray(image).convert('RGB').save(img_path)
        
        # Create YOLO label (full face detection)
        label_path = f'face_emotion_dataset/{split}/labels/{idx:05d}.txt'
        with open(label_path, 'w') as f:
            # Full image face detection: class_id center_x center_y width height
            f.write(f"{row['emotion']} 0.5 0.5 1.0 1.0\\n")

# Run data preparation
# prepare_fer2013_data()
'''
        
        with open('prepare_fer2013_data.py', 'w') as f:
            f.write(example_script)
        
        print("Example data preparation script created: 'prepare_fer2013_data.py'")