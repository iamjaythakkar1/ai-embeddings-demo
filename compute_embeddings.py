import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Initialize a pre-trained embedding model
# This model maps sentences and paragraphs to a 768-dimensional dense vector space.
# It's optimized for semantic similarity tasks and is a good general-purpose choice.
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Define example texts to embed
text1 = "The quick brown fox jumps over the lazy dog."
text2 = "A fast, reddish-brown canine leaps above a sluggish hound."
text3 = "The cat sat on the mat."

# 3. Convert texts into numerical vectors (embeddings)
# The model processes each text and returns a high-dimensional vector.
# These vectors mathematically represent the semantic meaning of the input text.
embedding1 = model.encode(text1)
embedding2 = model.encode(text2)
embedding3 = model.encode(text3)

print(f"Embedding 1 shape: {embedding1.shape")
print(f"Embedding 2 shape: {embedding2.shape")
print(f"Embedding 3 shape: {embedding3.shape")

# 4. Calculate similarity scores between embeddings
# Cosine similarity measures the cosine of the angle between two non-zero vectors.
# A value closer to 1 indicates higher similarity, 0 indicates orthogonality, and -1 indicates opposite direction.

# Reshape embeddings for sklearn's cosine_similarity function, which expects 2D arrays.
embedding1_reshaped = embedding1.reshape(1, -1)
embedding2_reshaped = embedding2.reshape(1, -1)
embedding3_reshaped = embedding3.reshape(1, -1)

# Calculate similarity between text1 and text2 (semantically similar)
# We expect a high similarity score here.
similarity₁₂ = cosine_similarity(embedding1_reshaped, embedding2_reshaped)[0][0]
print(f"Similarity between '{text1' and '{text2': {similarity₁₂:.4f")

# Calculate similarity between text1 and text3 (semantically dissimilar)
# We expect a low similarity score here.
similarity₁₃ = cosine_similarity(embedding1_reshaped, embedding3_reshaped)[0][0]
print(f"Similarity between '{text1' and '{text3': {similarity₁₃:.4f")

# Calculate similarity between text2 and text3 (semantically dissimilar)
# We also expect a low similarity score here.
similarity₂₃ = cosine_similarity(embedding2_reshaped, embedding3_reshaped)[0][0]
print(f"Similarity between '{text2' and '{text3': {similarity₂₃:.4f")