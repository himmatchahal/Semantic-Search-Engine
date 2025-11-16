"""
Semantic Search Engine using Hugging Face Embeddings
====================================================

This script implements a semantic search engine using the all-MiniLM-L6-v2
embedding model from Hugging Face. It demonstrates how to:
1. Load an embedding model
2. Create embeddings for a document corpus
3. Perform semantic search using cosine similarity
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def main():
    """Main function to run the semantic search engine."""
    
    # --- 1. Load the Embedding Model ---
    # This loads the model from the Hugging Face Hub (sentence-transformers/all-MiniLM-L6-v2)
    print("Loading model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Model loaded successfully.")
    
    # --- 2. Define the Knowledge Base (Corpus) ---
    documents = [
        "The sky is a vivid shade of blue today.",
        "The newest iPhone model was released with a powerful new chip.",
        "A majestic hawk was spotted flying high above the forest canopy.",
        "Apple is set to announce its latest mobile device with updated features.",
        "I'm enjoying a picnic on the grass.",
    ]
    
    # --- 3. Create Embeddings for the Corpus ---
    # The .encode() function converts the text into numerical vectors (embeddings)
    print(f"\nCreating embeddings for {len(documents)} documents...")
    document_embeddings = model.encode(documents, convert_to_tensor=True)
    print(f"Generated {len(document_embeddings)} embeddings, each with a dimension of {document_embeddings.shape[1]}.")
    
    # --- 4. Define a Query and Create its Embedding ---
    query = "Tell me about the recent phone technology releases."
    print(f"\nProcessing query: '{query}'")
    query_embedding = model.encode([query], convert_to_tensor=True)
    
    # --- 5. Perform Semantic Search (Calculate Similarity) ---
    # We calculate the cosine similarity between the query embedding and ALL document embeddings.
    # Cosine similarity ranges from -1 (opposite meaning) to 1 (identical meaning).
    similarities = cosine_similarity(query_embedding.cpu().numpy(), document_embeddings.cpu().numpy())
    
    # Get the index of the most similar document
    most_similar_index = np.argmax(similarities)
    max_similarity_score = similarities[0, most_similar_index]
    best_match_document = documents[most_similar_index]
    
    # --- 6. Print Results ---
    print("\n" + "="*50)
    print(f"Query: **{query}**")
    print("="*50)
    print(f"Best Match (Score: {max_similarity_score:.4f}):")
    print(f"'{best_match_document}'")
    
    # Print all similarity scores for analysis
    print("\n" + "-"*50)
    print("All Similarity Scores:")
    print("-"*50)
    for i, (doc, score) in enumerate(zip(documents, similarities[0])):
        marker = " <-- BEST MATCH" if i == most_similar_index else ""
        print(f"{i+1}. Score: {score:.4f}{marker}")
        print(f"   Document: '{doc}'")
        print()


def search_query(model, documents, document_embeddings, query, top_k=1):
    """
    Perform semantic search for a given query.
    
    Args:
        model: The SentenceTransformer model
        documents: List of document strings
        document_embeddings: Pre-computed embeddings for documents
        query: Query string to search for
        top_k: Number of top results to return
    
    Returns:
        List of tuples (document, similarity_score) sorted by similarity
    """
    query_embedding = model.encode([query], convert_to_tensor=True)
    similarities = cosine_similarity(query_embedding.cpu().numpy(), document_embeddings.cpu().numpy())
    
    # Get top_k most similar documents
    top_indices = np.argsort(similarities[0])[-top_k:][::-1]
    results = [(documents[i], similarities[0][i]) for i in top_indices]
    
    return results


if __name__ == "__main__":
    main()

