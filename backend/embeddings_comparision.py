from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np


def cosine_similarity(a, b):
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dot_product / (norm_a * norm_b)


def main():
    # Generating embeddings for a word
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cuda"}  # Use "cpu" if no GPU is available
        )
    
    # Get embeddings for both words
    words = ("Itachi Uchiha", "Itachi   Uchiha")
    vector1 = embeddings.embed_query(words[0])
    vector2 = embeddings.embed_query(words[1])
    
    print(f"Vector length for {words[0]}: {len(vector1)}")
    print(f"Vector length for {words[1]}: {len(vector2)}")

    # Calculate similarity score
    similarity = cosine_similarity(vector1, vector2)
    print(f"Similarity score between {words[0]} and {words[1]}: {similarity}")


if __name__ == "__main__":
    main()