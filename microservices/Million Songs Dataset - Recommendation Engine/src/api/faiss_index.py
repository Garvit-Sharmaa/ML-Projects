import os
import faiss
import numpy as np
import pickle
import pathlib

BASE_DIR = pathlib.Path(__file__).parent.parent.parent
DATA_DIR = os.path.join(BASE_DIR, "data")

class RecommenderIndex:
    def __init__(self):
        self.item_factors = None
        self.user_factors = None
        self.song_mapping = None
        self.user_mapping = None
        self.rev_song_mapping = None
        self.rev_user_mapping = None
        self.index = None
        self.load_data()

    def load_data(self):
        try:
            print("Loading embeddings and mappings...")
            self.item_factors = np.load(os.path.join(DATA_DIR, "item_factors.npy"))
            self.user_factors = np.load(os.path.join(DATA_DIR, "user_factors.npy"))
            
            with open(os.path.join(DATA_DIR, "song_mapping.pkl"), "rb") as f:
                raw_song_mapping = pickle.load(f)
                self.song_mapping = {k: str(v) for k, v in raw_song_mapping.items()}
            with open(os.path.join(DATA_DIR, "user_mapping.pkl"), "rb") as f:
                self.user_mapping = pickle.load(f)
                
            # Create reverse mappings
            self.rev_song_mapping = {str(v): k for k, v in self.song_mapping.items()}
            self.rev_user_mapping = {v: k for k, v in self.user_mapping.items()}
            
            self._build_faiss_index()
        except FileNotFoundError:
            print("Warning: Model data not found. Run train.py first.")

    def _build_faiss_index(self):
        print("Building FAISS Index...")
        dimension = self.item_factors.shape[1]
        
        # Normalize item factors for cosine similarity using Inner Product index
        normalized_items = np.ascontiguousarray(self.item_factors, dtype=np.float32).copy()
        faiss.normalize_L2(normalized_items)
        self.index = faiss.IndexFlatIP(dimension)
        
        # Add items to the index
        self.index.add(normalized_items)
        print(f"FAISS index built with {self.index.ntotal} items.")

    def get_similar_songs(self, song_id, top_k=10):
        if self.index is None:
            return []
            
        song_key = str(song_id)
        if song_key not in self.rev_song_mapping:
            return []
            
        song_idx = self.rev_song_mapping[song_key]
        query_vector = np.ascontiguousarray(
            self.item_factors[song_idx].reshape(1, -1), dtype=np.float32
        ).copy()
        faiss.normalize_L2(query_vector)
        
        distances, indices = self.index.search(query_vector, top_k + 1)
        
        results = []
        for i in range(len(indices[0])):
            idx = int(indices[0][i])
            if idx == -1 or idx == song_idx:
                continue
            results.append({
                "song_id": str(self.song_mapping[idx]),
                "score": float(distances[0][i])
            })
            if len(results) >= top_k:
                break
        return results

    def get_user_recommendations(self, user_id, top_k=10):
        if self.index is None:
            return []
            
        if user_id not in self.rev_user_mapping:
            if str(user_id) in self.rev_user_mapping:
                user_id = str(user_id)
            else:
                return []
            
        user_idx = self.rev_user_mapping[user_id]
        query_vector = np.ascontiguousarray(
            self.user_factors[user_idx].reshape(1, -1), dtype=np.float32
        ).copy()
        faiss.normalize_L2(query_vector)
        
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for i in range(len(indices[0])):
            idx = int(indices[0][i])
            if idx != -1:
                results.append({
                    "song_id": str(self.song_mapping[idx]),
                    "score": float(distances[0][i])
                })
        return results
