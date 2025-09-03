import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==== Change these paths to point to your data ====
img_dir = "dataset/images/train"      # or "dataset/images/val"
label_dir = "dataset/labels/train"    # or "dataset/labels/val"

# ==== Preview N images ====
preview_count = 5

# ==== Visualize ====
images = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]

for idx, img_name in enumerate(images[:preview_count]):
    img_path = os.path.join(img_dir, img_name)
    label_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")

    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Failed to load image {img_path}")
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    # Load labels
    try:
        with open(label_path, encoding='utf-8') as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        with open(label_path, encoding='latin-1') as f:
            lines = f.readlines()

    # Plot image and boxes
    fig, ax = plt.subplots(1)
    ax.imshow(img)

    for line in lines:
        parts = list(map(float, line.strip().split()))
        if len(parts) < 5:
            continue
        cls, cx, cy, bw, bh = parts
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        width = bw * w
        height = bh * h
        rect = patches.Rectangle((x1, y1), width, height, linewidth=2, edgecolor='red', facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"Class {int(cls)}", color='white',
                bbox=dict(facecolor='red', alpha=0.5))

    plt.title(f"{img_name}")
    plt.axis("off")
    plt.show()
