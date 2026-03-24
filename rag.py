import os
import glob
import chromadb
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from embeddings import get_embedding, get_query_embedding

load_dotenv()

# Configure new Gemini client for text generation
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR   = "data"          # put your PDFs here
DB_DIR     = "db"            # ChromaDB persists here
COLLECTION = "rag_docs"
CHUNK_SIZE = 500             # characters per chunk
CHUNK_OVERLAP = 50

# ── ChromaDB client ──────────────────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path=DB_DIR)

# ── Helpers ──────────────────────────────────────────────────────────────────

def extract_text_from_pdf(path: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if c]  # drop empty chunks


# ── Vector DB creation ───────────────────────────────────────────────────────

def create_vector_db():
    """
    Load all PDFs from DATA_DIR, chunk them, embed with Gemini,
    and store in ChromaDB. Run this once before starting the API.
    """
    collection = chroma_client.get_or_create_collection(name=COLLECTION)

    pdf_paths = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_paths:
        print(f"[WARNING] No PDF files found in '{DATA_DIR}/'")
        return

    doc_id = 0
    for pdf_path in pdf_paths:
        print(f"[INFO] Processing: {pdf_path}")
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)

        for chunk in chunks:
            embedding = get_embedding(chunk)
            collection.add(
                ids=[str(doc_id)],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": os.path.basename(pdf_path)}]
            )
            doc_id += 1

    print(f"[INFO] Vector DB created with {doc_id} chunks from {len(pdf_paths)} PDF(s).")


# ── RAG pipeline ─────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = 5) -> list[str]:
    """Embed the query and retrieve the top_k most relevant chunks."""
    collection = chroma_client.get_or_create_collection(name=COLLECTION)
    query_embedding = get_query_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results["documents"][0]  # list of chunk strings


def rag_pipeline(query: str) -> str:
    """Full RAG: retrieve context → build prompt → generate answer with Gemini Flash."""
    context_chunks = retrieve(query)
    context = "\n\n".join(context_chunks)

    prompt = f"""You are a helpful assistant. Use the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""

    # Updated syntax for generating content
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    return response.text