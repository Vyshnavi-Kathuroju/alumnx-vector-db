import numpy as np
import pandas as pd
import json
import os

# Configuration
VECTORS_PATH = "vector_store/vectors.npy"
METADATA_PATH = "vector_store/metadata.parquet"
# os.makedirs("storage", exist_ok=True)

def ingest(jsonl_file):
    print(f"--- Ingesting {jsonl_file} ---")
    metadata = []
    vectors = []

    # 1. Read the JSONL
    with open(jsonl_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            filtered_data = {key: value for key, value in data.items() if key not in ['embedding_vector', 'normalised_vector']}
            metadata.append(filtered_data)
            # Mocking an embedding (e.g., 768-dim)
            vectors.append(data['normalised_vector'])

    # 2. Save Vectors as .npy
    vectors_np = np.array(vectors)
    np.save(VECTORS_PATH, vectors_np)
    print(f"Saved {len(vectors_np)} vectors to {VECTORS_PATH}")

    # 3. Save Metadata as Parquet
    df = pd.DataFrame(metadata)
    df.to_parquet(METADATA_PATH, engine='pyarrow')
    print(f"Saved metadata to {METADATA_PATH}")

def retrieve(query_vector, k=1):
    print("\n--- Retrieving ---")
    
    # 1. Memory-map the vectors (Uses almost 0 RAM)
    vectors = np.load(VECTORS_PATH, mmap_mode='r')
    print(vectors)

    # 2. Simple Similarity (Dot Product)
    # In a real app, use a proper index like FAISS here
    similarities = np.dot(vectors, query_vector)
    best_index = int(np.argmax(similarities))
    
    # 3. Read specific row from Parquet
    # We use 'filters' or 'row_groups' in production, 
    # but for POC, we'll grab the specific index.
    df_meta = pd.read_parquet(METADATA_PATH)
    print(df_meta)
    result_text = df_meta.iloc[best_index]['chunk_text']
    
    return result_text, similarities[best_index]

# Run Ingestion
ingest("vector_store\projects_20260325_2010.jsonl")

# Run Retrieval with a random query vector
print("Querying wih random vector")
query = np.random.rand(3072).astype('float32')
found_text, score = retrieve(query)

print(f"Top Match: {found_text} (Score: {score:.4f})")