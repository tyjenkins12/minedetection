import os
import cv2
from pytube import YouTube
from icrawler.builtin import GoogleImageCrawler
from PIL import Image
import torch
import clip
from tqdm import tqdm

# ---- CONFIG ----
'''
mine_types = [
    "PFM-1 butterfly mine",
    "TM-62 anti-tank mine",
    "MON-50 directional mine",
    "PMN-2 anti-personnel mine",
    "OZM-72 bounding mine",
    "TM-83 mine",
    "POM-3 mine",
    "VS-50 mine"
]

contexts = [
    "clearly visible on ground Ukraine",
    "visible in battlefield debris Ukraine",
    "partially buried in dirt Ukraine",
    "detected by drone Ukraine",
    "real photo not diagram Ukraine"
]

# Exclude stock & artificial content
exclusions = (
    "-site:gettyimages.com -site:shutterstock.com -site:alamy.com "
    "-diagram -illustration -render -stock -3d -model"
)

# Working YouTube links (drone footage, HALO Trust, etc.)
youtube_urls = [
    "https://www.youtube.com/watch?v=uS0zSdjFwHw",
    "https://www.youtube.com/watch?v=eh7lp9umG2I"
]
'''
# Output folders
image_dir = "dataset/images_google"
video_dir = "dataset/videos"
frame_dir = "dataset/frames"
filtered_dir = "dataset/images_filtered"
'''
# Create folders
os.makedirs(image_dir, exist_ok=True)
os.makedirs(video_dir, exist_ok=True)
os.makedirs(frame_dir, exist_ok=True)
os.makedirs(filtered_dir, exist_ok=True)

# ---- GOOGLE IMAGE SCRAPING ----

def filter_func(info):
    if not info.get('title'):
        return False
    title = info['title'].lower()
    return all(excl not in title for excl in ['diagram', 'illustration', 'svg', 'gif', '3d', 'model'])

def scrape_google_images():
    google_crawler = GoogleImageCrawler(storage={'root_dir': image_dir})
    google_crawler.feeder.filter = filter_func  # set the filter here

    for mine in mine_types:
        for context in contexts:
            query = f"{mine} {context} {exclusions}"
            print(f"🔍 Searching: {query}")
            try:
                google_crawler.crawl(keyword=query, max_num=20, file_idx_offset='auto')
            except Exception as e:
                print(f"⚠️ Failed search '{query}': {e}")

# ---- YOUTUBE VIDEO FRAME EXTRACTION ----

def extract_frames_from_youtube(url, interval=30):
    try:
        yt = YouTube(url)
        title = yt.title.replace(" ", "_").replace("/", "_")[:50]
        video_path = os.path.join(video_dir, f"{title}.mp4")
        output_path = os.path.join(frame_dir, title)
        os.makedirs(output_path, exist_ok=True)

        print(f"⬇️ Downloading: {title}")
        stream = yt.streams.filter(file_extension="mp4").first()
        stream.download(filename=video_path)

        print(f"🎞️ Extracting frames from: {video_path}")
        cap = cv2.VideoCapture(video_path)
        count, saved = 0, 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if count % interval == 0:
                frame_path = os.path.join(output_path, f"frame_{saved:04d}.jpg")
                cv2.imwrite(frame_path, frame)
                saved += 1
            count += 1

        cap.release()
        print(f"✅ Extracted {saved} frames to {output_path}")

    except Exception as e:
        print(f"❌ Video processing failed for {url}: {e}")

def extract_all_video_frames():
    for url in youtube_urls:
        extract_frames_from_youtube(url)
'''
# ---- CLIP CLASSIFIER FILTER ----

def classify_images_with_clip(input_folder, output_folder, threshold=0.01):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    labels = [
    "a photo showing a landmine on the ground in a battlefield",
    "a normal outdoor scene with no explosive devices"
    ]

    text_tokens = clip.tokenize(labels).to(device)

    print(f"🧠 Classifying images in {input_folder}...")
    for fname in tqdm(os.listdir(input_folder)):
        try:
            fpath = os.path.join(input_folder, fname)
            image = preprocess(Image.open(fpath).convert("RGB")).unsqueeze(0).to(device)

            with torch.no_grad():
                img_features = model.encode_image(image)
                text_features = model.encode_text(text_tokens)
                probs = (img_features @ text_features.T).softmax(dim=-1)

            mine_prob = probs[0][0].item()
            print(f"{fname} ➜ landmine_prob: {mine_prob:.2f}")
            if mine_prob >= threshold:
                os.rename(fpath, os.path.join(output_folder, fname))
        except Exception as e:
            print(f"❌ Error classifying {fname}: {e}")

# ---- MAIN ----

if __name__ == "__main__":
    '''
    print("📸 Starting Google Image Scraper...")
    scrape_google_images()

    print("\n🎥 Extracting YouTube Video Frames...")
    extract_all_video_frames()
    '''
    print("\n🧠 Filtering Images with CLIP Classifier...")
    classify_images_with_clip(image_dir, filtered_dir, threshold=0.45)

    print("\n✅ All done. Filtered images saved to:", filtered_dir)
