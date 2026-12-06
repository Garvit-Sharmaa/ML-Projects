from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from .faiss_index import RecommenderIndex

app = FastAPI(title="Million Songs Recommender API")
index_manager = RecommenderIndex()

class RecommendationResult(BaseModel):
    song_id: str
    score: float

@app.get("/health")
async def health():
    return {"status": "ok", "index_loaded": index_manager.index is not None}

@app.get("/similar/{song_id}", response_model=List[RecommendationResult])
async def similar_songs(song_id: str, top_k: int = 10):
    """Returns top_k similar songs given a song_id."""
    # Note: Using str for song_id as the dataset might have alphanumeric hashes
    try:
        # Fallback to int if the dummy dataset is used
        song_id = int(song_id) 
    except ValueError:
        pass
        
    results = index_manager.get_similar_songs(song_id, top_k)
    if not results:
        raise HTTPException(status_code=404, detail="Song not found or no similar items.")
    return results

@app.get("/recommend/{user_id}", response_model=List[RecommendationResult])
async def recommend_for_user(user_id: str, top_k: int = 10):
    """Returns top_k recommended songs for a given user_id."""
    try:
        # Fallback to int if the dummy dataset is used
        user_id = int(user_id) 
    except ValueError:
        pass
        
    results = index_manager.get_user_recommendations(user_id, top_k)
    if not results:
        raise HTTPException(status_code=404, detail="User not found or no recommendations available.")
    return results
