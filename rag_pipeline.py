import os
import time
import numpy as np
import faiss
import google.generativeai as genai
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

class RAGChatbot:
    def __init__(self, kb_path):
        self.raw_text = self.load_documents(kb_path)
        # Split by the dashed line to keep categories intact
        self.chunks = [c.strip() for c in self.raw_text.split("---------------------------------------------------") if c.strip()]
        
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index, _ = self.create_faiss_index(self.chunks)

    def load_documents(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def create_faiss_index(self, chunks):
        embeddings = self.embed_model.encode(chunks)
        embeddings = np.array(embeddings).astype("float32")
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        return index, embeddings

    def retrieve(self, query, top_k=2):
        query_embedding = self.embed_model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")
        distances, indices = self.index.search(query_embedding, top_k)
        return [self.chunks[i] for i in indices[0] if i != -1]

    def generate_response(self, query, context):
        # ✅ Using the 2026 Stable Model Alias
        model = genai.GenerativeModel("gemini-3-flash-preview")

        prompt = f"""
        You are a Customer Support Bot. Use ONLY the context below to answer. 
        If not in context, say you don't know. Be professional.

        Context:
        {context}

        Question:
        {query}
        """
        response = model.generate_content(prompt)
        return response.text

    def chat(self, query):
        start = time.time()
        docs = self.retrieve(query)
        context = "\n\n".join(docs)
        answer = self.generate_response(query, context)
        latency = round(time.time() - start, 2)
        return answer, latency, docs