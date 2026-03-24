from fastapi import FastAPI
from pydantic import BaseModel
from rag import rag_pipeline, create_vector_db

app = FastAPI()

# create_vector_db()  # run once, then comment
create_vector_db()

class QueryRequest(BaseModel):
    query: str

@app.get("/")
def home():
    return {"message": "RAG API Running"}

@app.post("/ask")
def ask(request: QueryRequest):
    answer = rag_pipeline(request.query)
    return {"answer": answer}