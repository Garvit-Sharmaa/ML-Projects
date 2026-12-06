import os
import pathlib
import pandas as pd
import numpy as np
import implicit
from scipy.sparse import coo_matrix
import pickle

BASE_DIR = pathlib.Path(__file__).parent.parent
DATA_DIR = os.path.join(BASE_DIR, "data")

def create_dummy_data_if_missing():
    """Since the original rar files aren't extracted and might be huge, 
    we create a dummy dataset for demonstration if needed."""
    os.makedirs(DATA_DIR, exist_ok=True)
    dummy_path = os.path.join(DATA_DIR, "triplets.csv")
    if not os.path.exists(dummy_path):
        print("Creating dummy triplets data...")
        df = pd.DataFrame({
            'user_id': np.random.randint(0, 1000, 10000),
            'song_id': np.random.randint(0, 500, 10000),
            'listen_count': np.random.randint(1, 20, 10000)
        })
        df.to_csv(dummy_path, index=False)
    return dummy_path

def train_als():
    data_path = create_dummy_data_if_missing()
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Map IDs to indices (ensure song_id is stored as string for API schema compatibility)
    df['song_id'] = df['song_id'].astype(str)
    user_cat = df['user_id'].astype("category")
    song_cat = df['song_id'].astype("category")
    df['user_idx'] = user_cat.cat.codes
    df['song_idx'] = song_cat.cat.codes
    
    # Save mappings for inference
    user_mapping = dict(enumerate(user_cat.cat.categories))
    song_mapping = {idx: str(song_id) for idx, song_id in enumerate(song_cat.cat.categories)}
    
    with open(os.path.join(DATA_DIR, "user_mapping.pkl"), "wb") as f:
        pickle.dump(user_mapping, f)
    with open(os.path.join(DATA_DIR, "song_mapping.pkl"), "wb") as f:
        pickle.dump(song_mapping, f)
        
    print("Creating sparse matrix...")
    # implicit >= 0.5 expects a (num_users, num_items) CSR matrix
    sparse_user_item = coo_matrix(
        (df['listen_count'].astype(np.float32), (df['user_idx'], df['song_idx']))
    ).tocsr()
    
    print("Training ALS model...")
    model = implicit.als.AlternatingLeastSquares(factors=64, regularization=0.1, iterations=15)
    model.fit(sparse_user_item)
    
    print("Saving embeddings...")
    np.save(os.path.join(DATA_DIR, "item_factors.npy"), model.item_factors)
    np.save(os.path.join(DATA_DIR, "user_factors.npy"), model.user_factors)
    
    print("Training complete! Embeddings saved.")

if __name__ == "__main__":
    train_als()
