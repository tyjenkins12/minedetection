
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
        img = img.permute(2, 0, 1).contiguous()
        return img, boxes

# ===== Model Loader =====
def get_model(num_classes):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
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

# ===== Validation Inference =====
def test_model_on_validation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_class_id = get_max_class_id("dataset/labels/train")
    model = get_model(num_classes=max_class_id + 1)
    model.load_state_dict(torch.load("detector.pth", map_location=device))
    model.to(device)
    model.eval()

    val_ds = YOLODataset("dataset/images/val", "dataset/labels/val")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    coco_results = []
    img_id = 0
    for imgs, _ in tqdm(val_loader):
        img = imgs[0].to(device)
        with torch.no_grad():
            outputs = model([img])[0]

        for box, score, label in zip(outputs['boxes'], outputs['scores'], outputs['labels']):
            x1, y1, x2, y2 = box.tolist()
            coco_results.append({
                "image_id": img_id,
                "category_id": int(label),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(score)
            })
        img_id += 1

    with open("val_predictions.json", "w") as f:
        json.dump(coco_results, f)
    print("✅ Saved validation predictions to val_predictions.json")

def convert_yolo_to_coco(img_dir, label_dir, output_json, class_name="FM-1 Butterfly Mine"):
    images = []
    annotations = []
    categories = [{"id": 0, "name": class_name}]
    ann_id = 0

    img_files = [f for f in os.listdir(img_dir) if f.endswith(".jpg") or f.endswith(".png")]
    for img_id, img_name in enumerate(img_files):
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            continue
        height, width = img.shape[:2]

        images.append({
            "id": img_id,
            "file_name": img_name,
            "height": height,
            "width": width
        })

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
            cls, cx, cy, bw, bh = parts
            x = (cx - bw / 2) * width
            y = (cy - bh / 2) * height
            w = bw * width
            h = bh * height

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 0,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0
            })
            ann_id += 1

    coco_dict = {
    "info": {
        "description": "Validation Dataset",
        "version": "1.0",
        "year": 2025
    },
    "licenses": [],
    "images": images,
    "annotations": annotations,
    "categories": categories
    }

    with open(output_json, "w") as f:
        json.dump(coco_dict, f)
    print(f"✅ Created COCO annotations at {output_json}")


# ===== Evaluation =====
def evaluate_mAP():
    coco_gt = COCO("dataset/val_coco.json")
    coco_dt = coco_gt.loadRes("val_predictions.json")
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

# ===== Run =====
if __name__ == "__main__":
    # train()
    test_model_on_validation()
    convert_yolo_to_coco(
        img_dir="dataset/images/val",
        label_dir="dataset/labels/val",
        output_json="dataset/val_coco.json",
        class_name="FM-1 Butterfly Mine"
    )
    evaluate_mAP()
