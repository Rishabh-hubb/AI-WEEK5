import re

def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_by_definition(text):
    # split right before any line that starts with "<number>."
    parts = re.split(r'\n(?=\d+\.)', text)
    return [p.strip() for p in parts if p.strip()]

# text = load_text("policy.txt")
# chunks = chunk_by_definition(text)        # <- now whole definitions

# # quick sanity check (only runs if you run chunk.py directly)
# if __name__ == "__main__":
#     print("CHUNK COUNT:", len(chunks))
#     print("FIRST CHUNK:", repr(chunks[0][:120]))



    