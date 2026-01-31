"""
Script to convert YOLO format annotations to COCO format for DEIMv2 training.
Converts clear_cityscapes_YOLO to clear_cityscapes_COCO format.

YOLO format: <class_id> <x_center> <y_center> <width> <height> (normalized)
COCO format: JSON with images, annotations, categories

Classes mapping:
- 0: person
- 1: car
"""

import os
import json
import shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from datetime import datetime


def yolo_to_coco_bbox(yolo_bbox, img_width, img_height):
    """
    Convert YOLO bbox (x_center, y_center, width, height) normalized to 
    COCO bbox (x_min, y_min, width, height) in absolute pixels.
    """
    x_center, y_center, width, height = yolo_bbox
    
    # Convert from normalized to absolute
    x_center_abs = x_center * img_width
    y_center_abs = y_center * img_height
    width_abs = width * img_width
    height_abs = height * img_height
    
    # Convert from center to top-left corner
    x_min = x_center_abs - (width_abs / 2)
    y_min = y_center_abs - (height_abs / 2)
    
    return [x_min, y_min, width_abs, height_abs]


def create_coco_categories():
    """
    Create COCO categories for person and car.
    Category IDs are 0-indexed to match model expectations.
    """
    categories = [
        {
            "id": 0,
            "name": "person",
            "supercategory": "human"
        },
        {
            "id": 1,
            "name": "car",
            "supercategory": "vehicle"
        }
    ]
    return categories


def create_coco_info():
    """Create COCO dataset info."""
    return {
        "description": "Clear Cityscapes Dataset for DEIMv2",
        "url": "",
        "version": "1.0",
        "year": 2026,
        "contributor": "",
        "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


def convert_split(yolo_images_dir, yolo_labels_dir, coco_images_dir, coco_ann_file, split_name):
    """
    Convert a split (train/val) from YOLO to COCO format.
    
    Args:
        yolo_images_dir: Path to YOLO images folder
        yolo_labels_dir: Path to YOLO labels folder
        coco_images_dir: Path to COCO images output folder
        coco_ann_file: Path to COCO annotation JSON file
        split_name: Name of split (train/val)
    """
    # Create output directories
    os.makedirs(coco_images_dir, exist_ok=True)
    os.makedirs(os.path.dirname(coco_ann_file), exist_ok=True)
    
    # Initialize COCO structure
    coco_data = {
        "info": create_coco_info(),
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": create_coco_categories()
    }
    
    # YOLO class id to COCO category id mapping
    # YOLO: person=0, car=1
    # COCO: person=0, car=1 (0-indexed, same as YOLO)
    class_id_mapping = {0: 0, 1: 1}
    
    # Get all image files
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(Path(yolo_images_dir).glob(f'*{ext}')))
    
    image_files = sorted(image_files)
    
    annotation_id = 1
    
    print(f"\nProcessing {split_name} split: {len(image_files)} images")
    
    for image_id, image_path in enumerate(tqdm(image_files, desc=f"Converting {split_name}"), start=1):
        # Read image to get dimensions
        try:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
        except Exception as e:
            print(f"Error reading image {image_path}: {e}")
            continue
        
        # Image info for COCO
        image_info = {
            "id": image_id,
            "file_name": image_path.name,
            "width": img_width,
            "height": img_height,
            "license": 0,
            "flickr_url": "",
            "coco_url": "",
            "date_captured": ""
        }
        coco_data["images"].append(image_info)
        
        # Copy image to COCO directory
        dest_image_path = os.path.join(coco_images_dir, image_path.name)
        if not os.path.exists(dest_image_path):
            shutil.copy2(image_path, dest_image_path)
        
        # Find corresponding label file
        label_filename = image_path.stem + '.txt'
        label_path = os.path.join(yolo_labels_dir, label_filename)
        
        if not os.path.exists(label_path):
            # No annotations for this image
            continue
        
        # Parse YOLO annotations
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            # Skip if class_id is not in our mapping
            if class_id not in class_id_mapping:
                print(f"Warning: Unknown class_id {class_id} in {label_path}")
                continue
            
            # Convert to COCO format
            coco_bbox = yolo_to_coco_bbox(
                (x_center, y_center, width, height),
                img_width, img_height
            )
            
            # Calculate area
            area = coco_bbox[2] * coco_bbox[3]
            
            # Create annotation
            annotation = {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": class_id_mapping[class_id],
                "bbox": coco_bbox,
                "area": area,
                "iscrowd": 0,
                "segmentation": []
            }
            coco_data["annotations"].append(annotation)
            annotation_id += 1
    
    # Save COCO annotation file
    with open(coco_ann_file, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"Saved {split_name} annotations to: {coco_ann_file}")
    print(f"  - Images: {len(coco_data['images'])}")
    print(f"  - Annotations: {len(coco_data['annotations'])}")
    
    return coco_data


def main():
    # Define paths
    base_dir = Path(__file__).resolve().parent.parent.parent
    
    # Source YOLO dataset
    yolo_base = base_dir / "datasets" / "clear_cityscapes_YOLO"
    
    # Destination COCO dataset
    coco_base = base_dir / "datasets" / "clear_cityscapes_COCO"
    
    print("=" * 60)
    print("YOLO to COCO Conversion for Clear Cityscapes Dataset")
    print("=" * 60)
    print(f"Source YOLO: {yolo_base}")
    print(f"Destination COCO: {coco_base}")
    print(f"\nClasses: person (0), car (1) - 0-indexed for model compatibility")
    print("=" * 60)
    
    # Convert train split
    train_stats = convert_split(
        yolo_images_dir=yolo_base / "train" / "images",
        yolo_labels_dir=yolo_base / "train" / "labels",
        coco_images_dir=coco_base / "leftImg8bit" / "train",
        coco_ann_file=coco_base / "annotations" / "instances_train.json",
        split_name="train"
    )
    
    # Convert val split
    val_stats = convert_split(
        yolo_images_dir=yolo_base / "val" / "images",
        yolo_labels_dir=yolo_base / "val" / "labels",
        coco_images_dir=coco_base / "leftImg8bit" / "val",
        coco_ann_file=coco_base / "annotations" / "instances_val.json",
        split_name="val"
    )
    
    print("\n" + "=" * 60)
    print("Conversion completed!")
    print("=" * 60)
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"  Train images: {len(train_stats['images'])}")
    print(f"  Train annotations: {len(train_stats['annotations'])}")
    print(f"  Val images: {len(val_stats['images'])}")
    print(f"  Val annotations: {len(val_stats['annotations'])}")
    
    # Count annotations per category
    for split_name, stats in [("Train", train_stats), ("Val", val_stats)]:
        person_count = sum(1 for ann in stats['annotations'] if ann['category_id'] == 0)
        car_count = sum(1 for ann in stats['annotations'] if ann['category_id'] == 1)
        print(f"\n  {split_name} - person: {person_count}, car: {car_count}")
    
    print("\n" + "=" * 60)
    print("COCO dataset structure:")
    print(f"  {coco_base}/")
    print(f"    ├── annotations/")
    print(f"    │   ├── instances_train.json")
    print(f"    │   └── instances_val.json")
    print(f"    └── leftImg8bit/")
    print(f"        ├── train/")
    print(f"        └── val/")
    print("=" * 60)


if __name__ == "__main__":
    main()
