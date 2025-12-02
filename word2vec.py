import string
import re
import random
import math
import numpy as np
from gensim.models import Word2Vec
import pickle as pkl
from itertools import *

embed_d = 128
window_s = 5


def load_data(path="datasets/paper_abstract.pkl", maxlen=None, n_words=600000, sort_by_len=False):
    f = open(path, 'rb')
    content_set = pkl.load(f, encoding='latin-1')
    f.close()

    def remove_unk(x):
        return [[1 if w >= n_words else w for w in sen] for sen in x]

    content_set_x, content_set_y = content_set

    content_set_x = remove_unk(content_set_x)

    def len_argsort(seq):
        return sorted(range(len(seq)), key=lambda x: len(seq[x]))

    if sort_by_len:
        sorted_index = len_argsort(content_set_x)
        content_set_x = [content_set_x[i] for i in sorted_index]

    return content_set_x


def word2vec():
    
    # Load paper abstracts
    print("Loading paper abstracts...")
    content_set_x = load_data()
    
    print(f"Loaded {len(content_set_x)} paper abstracts")
    
    # Convert word IDs to strings for Word2Vec
    # Word2Vec expects list of sentences, where each sentence is a list of words
    sentences = []
    for abstract in content_set_x:
        # Convert each word ID to string
        sentence = [str(word_id) for word_id in abstract]
        sentences.append(sentence)
    
    print(f"Prepared {len(sentences)} sentences for Word2Vec training")
    
    # Train Word2Vec model with specified parameters
    # sg=1 for Skip-gram model (sg=0 would be CBOW)
    # vector_size=embed_d (128) for embedding dimension
    # window=window_s (5) for context window size
    print("Training Word2Vec model...")
    print(f"  - Model: Skip-gram")
    print(f"  - Embedding dimension: {embed_d}")
    print(f"  - Window size: {window_s}")
    
    model = Word2Vec(
        sentences=sentences,
        vector_size=embed_d,      # Embedding dimension = 128
        window=window_s,           # Window size = 5
        sg=1,                      # Skip-gram model
        min_count=1,               # Include all words (even rare ones)
        workers=4,                 # Number of worker threads
        epochs=10,                 # Number of training epochs
        seed=42                    # For reproducibility
    )
    
    print("Word2Vec training completed!")
    
    # Save word embeddings to text file
    # Format: word_id embedding_vector (space-separated values)
    print("Saving word embeddings to word_embeddings.txt...")
    with open("word_embeddings.txt", "w") as f:
        # Get vocabulary
        vocab = model.wv.index_to_key
        
        # Write each word and its embedding
        for word in vocab:
            embedding = model.wv[word]
            # Write word_id and embedding values separated by spaces
            f.write(f"{word} " + " ".join(map(str, embedding)) + "\n")
    
    print(f"Word embeddings saved to word_embeddings.txt")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Embedding dimension: {model.wv.vector_size}")
    
    return model


if __name__ == "__main__":
    # Train Word2Vec and generate embeddings
    word2vec()