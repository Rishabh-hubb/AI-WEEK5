from dotenv import load_dotenv
from google import genai
import numpy as np

load_dotenv()
client = genai.Client()
EMBED_MODEL = "gemini-embedding-001" # check ai.google.dev for the current embedding model

def embed(texts):
    """Turn a list of texts into a list of vectors (one call per text)."""
    vectors = []
    for t in texts:
        result = client.models.embed_content(model=EMBED_MODEL, contents=t)
        vectors.append(result.embeddings[0].values)
    return vectors

def cosine(a, b):
    """How similar two vectors are: 1.0 = identical meaning, 0 = unrelated."""
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

texts = [
    "The premium is the amount you pay to keep a policy active.",   # 0
    "How much do I pay each month for my insurance?",               # 1
    "The capital of France is Paris.",                              # 2
]
vecs = embed(texts)

print("len of one vector:", len(vecs))          # a few hundred/thousand numbers
print("premium vs payment Q:", cosine(vecs[0], vecs[1]))   # expect HIGH (~0.7+)
print("premium vs France:   ", cosine(vecs[0], vecs[2]))   # expect LOW