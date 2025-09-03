# ===== main.py =====
import os
import json
import cv2
import torch
import torchvision
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ===== Dataset Class =====
class YOLODataset(Dataset):
    def __init__(self, img_dir, label_dir):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.imgs = [f for f in os.listdir(img_dir) if f.endswith(".jpg") or f.endswith(".png")]
        self.valid_samples = self._filter_valid_samples()

    def _filter_valid_samples(self):
        valid = []
        for img_name in self.imgs:
            label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + ".txt")
            if not os.path.exists(label_path):
                continue
            try:
                with open(label_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
            except UnicodeDecodeError:
                with open(label_path, 'r', encoding='latin-1') as f:
                    lines = f.readlines()
            valid_lines = [line for line in lines if len(line.strip().split()) >= 5]
            if valid_lines:
                valid.append(img_name)
        return valid

    def __len__(self):
        return len(self.valid_samples)

    def __getitem__(self, idx):
        img_name = self.valid_samples[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Image not found or unreadable: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        boxes = []
        try:
            with open(label_path, encoding='utf-8') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            with open(label_path, encoding='latin-1') as f:
                lines = f.readlines()

        for line in lines:
            parts = list(map(float, line.strip().split()))
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = parts[1:5]
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes.append([x1, y1, x2, y2, cls])

        boxes = torch.tensor(boxes, dtype=torch.float32)
        if boxes.ndim == 1:
            boxes = boxes.unsqueeze(0)

        img = torch.from_numpy(img).float() / 255.0
        img = img.permute(2, 0, 1).contiguous()  # [C, H, W]
        return img, boxes

# ===== COCO Conversion Utility =====
def convert_yolo_to_coco(image_dir, label_dir, output_path):
    images = []
    annotations = []
    categories = []
    class_set = set()
    ann_id = 1
    image_id = 0

    for filename in sorted(os.listdir(image_dir)):
        if not (filename.endswith(".jpg") or filename.endswith(".png")):
            continue

        img_path = os.path.join(image_dir, filename)
        label_path = os.path.join(label_dir, os.path.splitext(filename)[0] + ".txt")

        if not os.path.exists(label_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        height, width, _ = img.shape

        images.append({
            "file_name": filename,
            "id": image_id,
            "height": height,
            "width": width
        })

        with open(label_path) as f:
            lines = f.readlines()

        for line in lines:
            parts = list(map(float, line.strip().split()))
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = parts[1:5]
            x = (cx - bw / 2) * width
            y = (cy - bh / 2) * height
            w = bw * width
            h = bh * height

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": cls,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0
            })
            class_set.add(cls)
            ann_id += 1

        image_id += 1

    for cls_id in sorted(class_set):
        categories.append({"id": cls_id, "name": f"class_{cls_id}"})

    coco_dict = {
        "info": {
            "description": "Mine detection dataset",
            "version": "1.0"
        },
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(output_path, "w") as f:
        json.dump(coco_dict, f, indent=2)
    print(f"✅ COCO annotations saved to {output_path}")

# ===== Model Loader =====
def get_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def get_max_class_id(label_dir):
    max_id = 0
    for label_file in os.listdir(label_dir):
        if not label_file.endswith(".txt"):
            continue
        path = os.path.join(label_dir, label_file)
        try:
            with open(path, encoding='utf-8') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            with open(path, encoding='latin-1') as f:
                lines = f.readlines()
        for line in lines:
            if line.strip():
                try:
                    cls = int(float(line.strip().split()[0]))
                    max_id = max(max_id, cls)
                except:
                    continue
    return max_id

def collate_fn(batch):
    images, targets = list(zip(*batch))
    images = [img for img in images]
    targets = [target for target in targets]
    return images, targets


# ===== Training Loop =====
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_ds = YOLODataset("dataset/images/train", "dataset/labels/train")

    if len(train_ds) == 0:
        print("❌ No training samples found. Check dataset path or annotation formatting.")
        return

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=collate_fn)


    max_class_id = get_max_class_id("dataset/labels/train")
    model = get_model(num_classes=max_class_id + 1)
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(10):
        print(f"Epoch {epoch+1}/10")
        for imgs, targets in train_loader:
            imgs = list(img.to(device) for img in imgs)

            boxes = []
            new_imgs = []
            for img, t in zip(imgs, targets):
                if t.numel() == 0:
                    continue
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                new_imgs.append(img)
                d = {
                    'boxes': t[:, :4].to(device),
                    'labels': t[:, 4].long().to(device)
                }
                boxes.append(d)

            if not boxes:
                continue

            loss_dict = model(new_imgs, boxes)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

        print(f"Loss: {losses.item():.4f}")

    torch.save(model.state_dict(), "detector.pth")
    print("✅ Model saved as detector.pth")

# ===== Inference & Visualization =====
def test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    test_ds = YOLODataset("dataset/images/val", "dataset/labels/val")
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    max_class_id = get_max_class_id("dataset/labels/train")  # Use train max class id
    model = get_model(num_classes=max_class_id + 1)
    model.load_state_dict(torch.load("detector.pth", map_location=device))
    model.to(device)
    model.eval()

    print("✅ Model loaded. Running inference...")

    with torch.no_grad():
        for idx, (imgs, _) in enumerate(test_loader):
            img = imgs[0].to(device)
            output = model([img])[0]

            # Convert tensor image to NumPy
            np_img = img.permute(1, 2, 0).cpu().numpy()
            np_img = (np_img * 255).astype('uint8')

            # Plot
            fig, ax = plt.subplots(1)
            ax.imshow(np_img)

            for box, label, score in zip(output['boxes'], output['labels'], output['scores']):
                if score < 0.5:
                    continue
                x1, y1, x2, y2 = box.cpu().numpy()
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='r', facecolor='none')
                ax.add_patch(rect)
                ax.text(x1, y1 - 5, f"Class {label.item()} ({score:.2f})", color='white',
                        bbox=dict(facecolor='red', alpha=0.5))

            plt.title(f"Prediction {idx+1}")
            plt.axis('off')
            plt.show()

def evaluate_mAP():
    print("📊 Starting COCO-style evaluation...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load validation data
    val_ds = YOLODataset("dataset/images/val", "dataset/labels/val")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # Load model
    max_class_id = get_max_class_id("dataset/labels/train")
    model = get_model(num_classes=max_class_id + 1)
    model.load_state_dict(torch.load("detector.pth", map_location=device))
    model.to(device)
    model.eval()

    print("🔍 Running manual sanity check on first validation image...")

    img, _ = val_ds[0]
    img = img.to(device)

    model.eval()
    with torch.no_grad():
        output = model([img])[0]

    print("Predicted boxes:", output['boxes'])
    print("Predicted scores:", output['scores'])
    print("Predicted labels:", output['labels'])


    # Load COCO-style ground truth annotations
    coco_gt = COCO("dataset/val_coco.json")  # <- make sure this file exists

    results = []
    image_id_map = {os.path.splitext(f)[0]: i for i, f in enumerate(val_ds.valid_samples)}

    with torch.no_grad():
        for idx, (imgs, _) in enumerate(tqdm(val_loader)):
            img = imgs[0].to(device)
            outputs = model([img])[0]

            fname = os.path.splitext(val_ds.valid_samples[idx])[0]
            image_id = image_id_map.get(fname, idx)

            for box, label, score in zip(outputs['boxes'], outputs['labels'], outputs['scores']):
                if score < 0.0001:  # only keep confident predictions
                    continue
                x1, y1, x2, y2 = box.cpu().numpy()
                width, height = x2 - x1, y2 - y1
                results.append({
                    "image_id": int(image_id),
                    "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(width), float(height)],
                    "score": float(score)
                })


    # Save predictions to JSON file
    with open("val_predictions.json", "w") as f:
        json.dump(results, f)
    print("✅ Saved predictions to val_predictions.json")

    # Evaluate with COCO API
    coco_dt = coco_gt.loadRes("val_predictions.json")
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


# ===== Run =====
if __name__ == "__main__":
    #train()
    test()
    convert_yolo_to_coco("dataset/images/val", "dataset/labels/val", "dataset/val_coco.json")
    evaluate_mAP()