import os
import faiss
import pickle
import numpy as np
import cv2

from PIL import Image
from fastapi import FastAPI, HTTPException, Query
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles # New Import

# ------------------------
# FastAPI Init
# ------------------------
app = FastAPI(title="Image + Video RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. MOUNT STATIC FILES
# This allows you to access C:\Users\vishn\CondaProjects\ImageSearchV1\videos\file.mp4
# via http://localhost:8000/media/videos/file.mp4
PROJECT_ROOT = r"C:\Users\vishn\CondaProjects\ImageSearchV1"
app.mount("/media", StaticFiles(directory=PROJECT_ROOT), name="media")

# ------------------------
# Load CLIP Model
# ------------------------
model = SentenceTransformer("clip-ViT-B-32")

# ------------------------
# Constants
# ------------------------
DIMENSION = 512
IMAGE_INDEX = "vector_db.index"
IMAGE_DB = "image_paths.pkl"
VIDEO_INDEX = "video_vector_db.index"
VIDEO_DB = "video_frames.pkl"

# ------------------------
# Utilities
# ------------------------
def get_relative_path(absolute_path):
    """
    Converts C:\\Users\\...\\ImageSearchV1\\videos\\file.mp4 
    to /videos/file.mp4
    """
    try:
        # Splits the path at your project folder name and takes the right side
        relative = absolute_path.split("ImageSearchV1")[-1]
        # Ensure it uses forward slashes for URLs
        return relative.replace("\\", "/")
    except:
        return absolute_path

def load_index(index_file, db_file):
    if os.path.exists(index_file):
        index = faiss.read_index(index_file)
        with open(db_file, "rb") as f:
            paths = pickle.load(f)
    else:
        index = faiss.IndexFlatL2(DIMENSION)
        paths = []
    return index, paths

def save_index(index, paths, index_file, db_file):
    faiss.write_index(index, index_file)
    with open(db_file, "wb") as f:
        pickle.dump(paths, f)

# ------------------------
# Build Image Index (Updated with Path Logging)
# ------------------------
class ImageIndexRequest(BaseModel):
    directory_path: str

@app.post("/build-image-index")
async def build_image_index(request: ImageIndexRequest):
    if not os.path.isdir(request.directory_path):
        raise HTTPException(status_code=400, detail="Invalid directory")

    valid_ext = (".png", ".jpg", ".jpeg", ".webp")
    index, paths = load_index(IMAGE_INDEX, IMAGE_DB)

    embeddings = []
    new_paths = []

    for root, dirs, files in os.walk(request.directory_path):
        for file in files:
            if file.lower().endswith(valid_ext):
                full_path = os.path.join(root, file)
                try:
                    img = Image.open(full_path)
                    emb = model.encode(img)
                    embeddings.append(emb)
                    new_paths.append(full_path)
                except Exception as e:
                    print(f"Skipping {file}: {e}")

    if len(embeddings) == 0:
        return {"message": "No images found"}

    embeddings = np.array(embeddings).astype("float32")
    index.add(embeddings)
    paths.extend(new_paths)
    save_index(index, paths, IMAGE_INDEX, IMAGE_DB)

    return {"message": f"{len(new_paths)} images indexed", "total": len(paths)}

# ------------------------
# Search Images (Updated with Path Conversion)
# ------------------------
@app.get("/search-images")
async def search_images(q: str = Query(...), top_k: int = 20, score_threshold: float = 100):
    if not os.path.exists(IMAGE_INDEX):
        raise HTTPException(status_code=404, detail="Image index missing")

    index = faiss.read_index(IMAGE_INDEX)
    with open(IMAGE_DB, "rb") as f:
        paths = pickle.load(f)

    query_vector = model.encode([q]).astype("float32")
    distances, indices = index.search(query_vector, top_k)

    results = []
    for rank, i in enumerate(indices[0]):
        if i == -1 or i >= len(paths): continue
        score = float(distances[0][rank])

        if score <= score_threshold:
            full_path = paths[i]
            results.append({
                "image_path": full_path,
                "web_path": get_relative_path(full_path), # Cleaned Path
                "score": score
            })

    return {"query": q, "results": results}

@app.post("/build-video-index")
async def build_video_index(request: VideoIndexRequest):

    if not os.path.exists(request.video_path):
        raise HTTPException(status_code=400, detail="Video directory not found")

    index, paths = load_index(VIDEO_INDEX, VIDEO_DB)

    embeddings = []
    frame_data = []

    valid_ext = (".mp4", ".avi", ".mov", ".mkv")

    video_files = []

    # Scan directory for videos
    for root, dirs, files in os.walk(request.video_path):

        for file in files:

            if file.lower().endswith(valid_ext):

                video_files.append(os.path.join(root, file))

    if len(video_files) == 0:
        return {"message": "No videos found in directory"}

    print("Videos found:", len(video_files))

    for video in video_files:

        print("Processing video:", video)

        cap = cv2.VideoCapture(video)

        frame_count = 0

        # Fix frame interval if user sends 0
        frame_interval = request.frame_interval if request.frame_interval > 0 else 30

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_count % frame_interval == 0:

                try:

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    img = Image.fromarray(frame_rgb).convert("RGB")

                    emb = model.encode(img)

                    embeddings.append(emb)

                    frame_info = {
                        "video": video,
                        "frame": frame_count
                    }

                    frame_data.append(frame_info)

                    print("Indexed frame:", frame_count)

                except Exception as e:

                    print("Frame skipped:", e)

            frame_count += 1

        cap.release()

    if len(embeddings) == 0:
        return {"message": "No frames extracted"}

    embeddings = np.array(embeddings).astype("float32")

    index.add(embeddings)

    paths.extend(frame_data)

    save_index(index, paths, VIDEO_INDEX, VIDEO_DB)

    return {
        "message": f"{len(frame_data)} frames indexed from {len(video_files)} videos",
        "total_index_size": len(paths)
    }

# ------------------------
# Search Videos (Updated with Path Conversion)
# ------------------------
@app.get("/search-videos")
async def search_videos(q: str = Query(...), top_k: int = 20, score_threshold: float = 100):

    if not os.path.exists(VIDEO_INDEX):
        raise HTTPException(status_code=404, detail="Video index missing")

    index = faiss.read_index(VIDEO_INDEX)

    with open(VIDEO_DB, "rb") as f:
        paths = pickle.load(f)

    query_vector = model.encode([q]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    video_best = {}

    for rank, i in enumerate(indices[0]):

        if i == -1 or i >= len(paths):
            continue

        score = float(distances[0][rank])

        if score > score_threshold:
            continue

        full_video_path = paths[i]["video"]
        web_path = get_relative_path(full_video_path)
        frame = paths[i]["frame"]

        # Keep only the lowest score for each video
        if web_path not in video_best or score < video_best[web_path]["score"]:

            video_best[web_path] = {
                "video_path": full_video_path,
                "web_path": web_path,
                "frame": frame,
                "score": score
            }

    # Convert dictionary to list
    results = list(video_best.values())

    # Sort by score
    results.sort(key=lambda x: x["score"])

    return {
        "query": q,
        "results": results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)