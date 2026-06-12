from retrieve import retrieve
from embed_intro import client

GEN_MODEL = "gemini-2.5-flash"

def answer(question, source=None):                          # <-- new optional param
    results = retrieve(question, k=3, source=source)         # <-- pass it through
    context = "\n\n".join(text for text, src in results)
    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I couldn't find that in the document."

CONTEXT:
{context}

QUESTION: {question}
"""
    resp = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    return resp.text, results

if __name__ == "__main__":
    # --- test: same question, two different documents ---
    print("=== policy_a (Minor not defined here) ===")
    reply, results = answer("Who is a Minor?", source="policy_a")
    print("ANSWER:", reply)
    for i, (text, src) in enumerate(results, 1):
        print(f"  [Source {i} — {src}] {text[:80]}")

    print("\n=== policy_b (Minor IS defined here) ===")
    reply, results = answer("Who is a Minor?", source="policy_b")
    print("ANSWER:", reply)
    for i, (text, src) in enumerate(results, 1):
        print(f"  [Source {i} — {src}] {text[:80]}")





# from google.genai import types

# def embed_documents(texts):
#     vectors = []
#     for t in texts:
#         result = client.models.embed_content(
#             model=EMBED_MODEL,
#             contents=t,
#             config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
#         )
#         vectors.append(result.embeddings[0].values)
#     return vectors

# def embed_query(text):
#     result = client.models.embed_content(
#         model=EMBED_MODEL,
#         contents=text,
#         config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
#     )
#     return result.embeddings[0].values