# Semantic Search Engine

A semantic search engine implementation using Hugging Face's `all-MiniLM-L6-v2` embedding model. This project demonstrates how to perform semantic search by matching the meaning or intent of queries to documents, rather than just matching keywords.

## Overview

Semantic search is a powerful technique that understands the context and meaning behind text. Unlike traditional keyword-based search, semantic search can find relevant documents even when they don't contain the exact words from your query.

### Key Features

- Uses the efficient `all-MiniLM-L6-v2` model from Hugging Face
- Generates 384-dimensional embeddings for text
- Performs similarity search using cosine similarity
- Demonstrates semantic understanding (e.g., "phone" matches "mobile device")

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. Clone or navigate to this repository:
```bash
cd semantic-search-engine
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

**Note:** The first time you run the script, the model will be automatically downloaded from Hugging Face Hub (approximately 80MB).

## Usage

### Basic Usage

Run the main script to see a demonstration:

```bash
python semantic_search.py
```

This will:
1. Load the embedding model
2. Create embeddings for a sample document corpus
3. Perform a semantic search query
4. Display the most relevant document with similarity scores

### Expected Output

```
Loading model...
Model loaded successfully.

Creating embeddings for 5 documents...
Generated 5 embeddings, each with a dimension of 384.

Processing query: 'Tell me about the recent phone technology releases.'

==================================================
Query: **Tell me about the recent phone technology releases.**
==================================================
Best Match (Score: 0.8123):
'Apple is set to announce its latest mobile device with updated features.'

--------------------------------------------------
All Similarity Scores:
--------------------------------------------------
1. Score: 0.1234
   Document: 'The sky is a vivid shade of blue today.'
...
```

## How It Works

### 1. Model Loading
The script loads the `all-MiniLM-L6-v2` model, which is a lightweight but powerful sentence transformer model optimized for semantic similarity tasks.

### 2. Embedding Generation
Text documents are converted into numerical vectors (embeddings) of 384 dimensions. These embeddings capture the semantic meaning of the text.

### 3. Similarity Calculation
Cosine similarity is used to measure how similar the query embedding is to each document embedding. Scores range from -1 (opposite meaning) to 1 (identical meaning).

### 4. Result Ranking
Documents are ranked by their similarity scores, with the highest scoring document being the best semantic match.

## Why Semantic Search?

**Traditional Keyword Search:**
- Query: "phone technology"
- Matches: Only documents containing "phone" AND "technology"
- Misses: Documents about "mobile devices" or "smartphones"

**Semantic Search:**
- Query: "phone technology"
- Matches: Documents about "mobile devices", "smartphones", "cellular technology", etc.
- Understands: Context and meaning, not just exact words

## Project Structure

```
semantic-search-engine/
├── semantic_search.py      # Main implementation
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── PROJECT_REPORT.md      # Detailed project report
```

## Model Information

- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Embedding Dimension:** 384
- **Model Size:** ~80MB
- **Speed:** Fast inference on CPU
- **Use Case:** Semantic similarity, clustering, information retrieval

## Customization

You can easily customize the script to:
- Use your own document corpus
- Modify the query
- Return top-k results instead of just the best match
- Save embeddings for reuse
- Integrate with larger applications

Example: To search your own documents, simply replace the `documents` list in `semantic_search.py` with your own text data.

## Dependencies

- `sentence-transformers`: For loading and using the embedding model
- `numpy`: For numerical operations
- `scikit-learn`: For cosine similarity calculation
- `torch`: Required by sentence-transformers (PyTorch backend)

## License

This project is open source and available for educational purposes.

## References

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Hugging Face Model Hub](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Cosine Similarity Explained](https://en.wikipedia.org/wiki/Cosine_similarity)

## Author

Created as part of a Hugging Face embedding models learning project.

