"""
Example Usage Script for Semantic Search Engine
===============================================

This script demonstrates how to use the semantic search engine with custom
documents and queries. Modify the documents and queries to test your own data.
"""

from semantic_search import search_query
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def example_1_basic_search():
    """Basic example with predefined documents and query."""
    print("="*60)
    print("Example 1: Basic Semantic Search")
    print("="*60)
    
    # Load model
    print("\nLoading model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Model loaded!")
    
    # Define documents
    documents = [
        "Python is a popular programming language for data science.",
        "Machine learning models can be trained on large datasets.",
        "The weather today is sunny and warm.",
        "Deep learning uses neural networks with multiple layers.",
        "I love eating pizza on weekends.",
    ]
    
    # Create embeddings
    print(f"\nCreating embeddings for {len(documents)} documents...")
    document_embeddings = model.encode(documents, convert_to_tensor=True)
    
    # Search query
    query = "What programming languages are used in data science?"
    print(f"\nQuery: '{query}'")
    
    # Get top 3 results
    results = search_query(model, documents, document_embeddings, query, top_k=3)
    
    print("\nTop 3 Results:")
    print("-" * 60)
    for i, (doc, score) in enumerate(results, 1):
        print(f"{i}. Score: {score:.4f}")
        print(f"   Document: '{doc}'")
        print()


def example_2_custom_documents():
    """Example with custom document corpus."""
    print("="*60)
    print("Example 2: Custom Document Corpus")
    print("="*60)
    
    # Load model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Your custom documents (replace with your own)
    documents = [
        "The company announced record profits this quarter.",
        "New product launch scheduled for next month.",
        "Customer satisfaction scores have improved significantly.",
        "The team is working on innovative solutions.",
        "Market research shows growing demand for our services.",
    ]
    
    # Create embeddings
    document_embeddings = model.encode(documents, convert_to_tensor=True)
    
    # Multiple queries
    queries = [
        "How is the company performing financially?",
        "What new products are coming?",
        "Are customers happy with the service?",
    ]
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        results = search_query(model, documents, document_embeddings, query, top_k=2)
        print("Top Results:")
        for i, (doc, score) in enumerate(results, 1):
            print(f"  {i}. [{score:.4f}] {doc}")
        print()


def example_3_interactive_search():
    """Interactive search example."""
    print("="*60)
    print("Example 3: Interactive Search")
    print("="*60)
    
    # Load model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Sample knowledge base
    documents = [
        "Artificial intelligence is transforming many industries.",
        "Cloud computing provides scalable infrastructure solutions.",
        "Cybersecurity is crucial for protecting digital assets.",
        "Blockchain technology enables decentralized systems.",
        "Data analytics helps businesses make informed decisions.",
    ]
    
    # Create embeddings once
    print("Creating embeddings for knowledge base...")
    document_embeddings = model.encode(documents, convert_to_tensor=True)
    print("Ready for queries!\n")
    
    # Example queries (in a real app, these would come from user input)
    test_queries = [
        "How is AI changing business?",
        "What about data protection?",
        "Tell me about scalable computing",
    ]
    
    for query in test_queries:
        print(f"Query: '{query}'")
        results = search_query(model, documents, document_embeddings, query, top_k=1)
        best_match, score = results[0]
        print(f"Best Match [{score:.4f}]: {best_match}\n")


if __name__ == "__main__":
    # Run all examples
    example_1_basic_search()
    print("\n\n")
    example_2_custom_documents()
    print("\n\n")
    example_3_interactive_search()
    
    print("="*60)
    print("All examples completed!")
    print("="*60)

