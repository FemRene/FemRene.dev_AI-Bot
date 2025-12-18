import os
import re
from pathlib import Path
from typing import List, Dict
import torch
from sentence_transformers import SentenceTransformer
import chromadb
from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer


class DocumentationChatbot:
    def __init__(self, docs_path: str = "docs"):
        self.docs_path = docs_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Using device: {self.device}")

        print("Loading embedding model on GPU...")
        self.encoder = SentenceTransformer(
            "all-MiniLM-L6-v2",
            device=self.device
        )

        print("Loading language model on GPU...")
        model_name = "microsoft/phi-2"

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.model.eval()

        self.client = chromadb.Client()
        self.collection = self.client.create_collection("docs")
        self.documents = []

    def load_documents(self):
        docs_dir = Path(self.docs_path)
        if not docs_dir.exists():
            docs_dir.mkdir(parents=True)
            return

        for md_file in docs_dir.rglob("*.md"):
            with open(md_file, "r", encoding="utf-8") as f:
                content = f.read()
                chunks = self._split_content(content, str(md_file))
                self.documents.extend(chunks)

        if self.documents:
            self._create_embeddings()

    def _split_content(self, content: str, source: str) -> List[Dict]:
        sections = re.split(r"\n(?=#+\s)", content)
        chunks = []

        for sec in sections:
            if sec.strip():
                if len(sec) > 1000:
                    for p in sec.split("\n\n"):
                        if p.strip():
                            chunks.append({"text": p.strip(), "source": source})
                else:
                    chunks.append({"text": sec.strip(), "source": source})
        return chunks

    def _create_embeddings(self):
        texts = [d["text"] for d in self.documents]
        embeddings = self.encoder.encode(
            texts,
            batch_size=32,
            show_progress_bar=True
        )

        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=[{"source": d["source"]} for d in self.documents],
            ids=[f"doc_{i}" for i in range(len(texts))]
        )

    def search_documents(self, query: str, top_k: int = 3):
        query_embedding = self.encoder.encode([query])
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k
        )

        return [
            {
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"]
            }
            for i in range(len(results["documents"][0]))
        ]

    def generate_answer(self, query: str, context: List[Dict]) -> str:
        context_text = "\n\n".join(
            f"From {c['source']}:\n{c['text']}" for c in context
        )

        prompt = f"""
Documentation:
{context_text}

Question: {query}

Answer:
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text.split("Answer:")[-1].strip()

    def ask(self, question: str):
        docs = self.search_documents(question)
        answer = self.generate_answer(question, docs)
        return {
            "answer": answer,
            "sources": [d["source"] for d in docs]
        }


# Flask API
app = Flask(__name__)
chatbot = DocumentationChatbot()
chatbot.load_documents()

@app.route("/ask", methods=["POST"])
def ask():
    q = request.json.get("question", "")
    return jsonify(chatbot.ask(q))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
