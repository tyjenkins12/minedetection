import os
import torch
import clip
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# -------------------------------
# CONFIGURATION
# -------------------------------
REFERENCE_DIR = "dataset/reference_mines"
CANDIDATE_DIR = "dataset/images_google"
OUTPUT_DIR = "dataset/images_filtered"
SIMILARITY_THRESHOLD = 0.68
CLIP_MODEL_NAME = "ViT-B/32"

# Create output directory if needed
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------
# LOAD CLIP MODEL
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load(CLIP_MODEL_NAME, device=device)

# -------------------------------
# LOAD AND ENCODE REFERENCE IMAGES
# -------------------------------
print("📦 Encoding reference images...")
reference_embeddings = {}

for mine_type in os.listdir(REFERENCE_DIR):
    mine_path = os.path.join(REFERENCE_DIR, mine_type)
    if not os.path.isdir(mine_path):
        continue

    embeddings = []
    for fname in os.listdir(mine_path):
        try:
            img = Image.open(os.path.join(mine_path, fname)).convert("RGB")
            img_tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(img_tensor)
                emb /= emb.norm(dim=-1, keepdim=True)
                embeddings.append(emb.cpu().numpy())
        except Exception as e:
            print(f"❌ Skipping bad reference image {fname}: {e}")
    if embeddings:
        reference_embeddings[mine_type] = np.vstack(embeddings)

# -------------------------------
# FILTER CANDIDATE IMAGES
# -------------------------------
print("🧠 Filtering candidate images...")
log = []

for fname in tqdm(os.listdir(CANDIDATE_DIR), desc="🔍 Evaluating images"):
    fpath = os.path.join(CANDIDATE_DIR, fname)
    try:
        img = Image.open(fpath).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            cand_emb = model.encode_image(img_tensor)
            cand_emb /= cand_emb.norm(dim=-1, keepdim=True)
            cand_np = cand_emb.cpu().numpy()
    except Exception as e:
        print(f"❌ Could not process image {fname}: {e}")
        continue

    best_score = 0.0
    best_label = None

    for mine_type, ref_embs in reference_embeddings.items():
        sim = cosine_similarity(cand_np, ref_embs).max()
        if sim > best_score:
            best_score = sim
            best_label = mine_type

    if best_score >= SIMILARITY_THRESHOLD:
        try:
            output_path = os.path.join(OUTPUT_DIR, fname)
            img.save(output_path)
            log.append((fname, best_label, best_score))
        except Exception as e:
            print(f"❌ Could not save matched image {fname}: {e}")

# -------------------------------
# LOG RESULTS
# -------------------------------
log_df = pd.DataFrame(log, columns=["filename", "mine_type", "similarity_score"])
log_path = os.path.join(OUTPUT_DIR, "filter_log.csv")
log_df.to_csv(log_path, index=False)
print(f"✅ Filtering complete. {len(log)} images saved.")
print(f"📝 Log saved to: {log_path}")
