import os
import re
import pandas as pd
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set.")

llm = Groq(api_key=GROQ_API_KEY)

products_df = pd.read_csv("products.csv")
orders_df = pd.read_csv("orders.csv")

PDF_FILES = [
    "company_info.pdf",
    "payment_policy.pdf",
    "return_policy.pdf",
    "shipping_policy.pdf",
    "warranty_policy.pdf",
]

def read_pdf(path):
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()

def chunk_text(text, chunk_size=700, overlap=120):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

rag_chunks = []
rag_metadatas = []
rag_ids = []

for filename in PDF_FILES:
    text = read_pdf(filename)
    for i, chunk in enumerate(chunk_text(text)):
        rag_chunks.append(chunk)
        rag_metadatas.append({"source": filename})
        rag_ids.append(f"{filename}-{i}")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="techstore_knowledge")

rag_embeddings = embedding_model.encode(
    rag_chunks,
    normalize_embeddings=True
).tolist()

collection.upsert(
    ids=rag_ids,
    documents=rag_chunks,
    metadatas=rag_metadatas,
    embeddings=rag_embeddings
)

product_texts = (
    products_df["product_name"].astype(str)
    + " | category: " + products_df["category"].astype(str)
    + " | price: " + products_df["price"].astype(str)
    + " | rating: " + products_df["rating"].astype(str)
    + " | " + products_df["description"].astype(str)
).tolist()

product_embeddings = embedding_model.encode(
    product_texts,
    normalize_embeddings=True
)

def call_llm(system_prompt, user_prompt, temperature=0.2):
    response = llm.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=700,
    )
    return response.choices[0].message.content.strip()

def retrieve_context(question, k=3):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count())
    )

    pieces = []
    for doc, meta in zip(
        result["documents"][0],
        result["metadatas"][0]
    ):
        pieces.append(f"Source: {meta['source']}\n{doc}")

    return "\n\n".join(pieces)

def clean_record(record):
    cleaned = {}
    for key, value in record.items():
        if pd.isna(value):
            cleaned[key] = None
        elif isinstance(value, np.generic):
            cleaned[key] = value.item()
        else:
            cleaned[key] = value
    return cleaned

def find_order(order_id):
    order_id = order_id.strip().upper()
    match = orders_df[
        orders_df["order_id"].astype(str).str.upper() == order_id
    ]

    if match.empty:
        return None

    order = clean_record(match.iloc[0].to_dict())

    product_match = products_df[
        products_df["product_id"] == order["product_id"]
    ]

    if not product_match.empty:
        order["product_name"] = product_match.iloc[0]["product_name"]

    return order

def extract_budget(question):
    q = question.lower()
    patterns = [
        r"(?:under|below|less than|max(?:imum)?|budget(?: of)?|up to)\s*\$?\s*(\d+(?:\.\d+)?)",
        r"\$\s*(\d+(?:\.\d+)?)\s*(?:budget|max)",
    ]

    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            return float(match.group(1))

    return None

def recommend_products(question, top_n=5):
    q = question.lower()
    candidates = products_df.copy()

    categories = products_df["category"].dropna().unique().tolist()
    selected_category = None

    for category in categories:
        if category.lower() in q:
            selected_category = category
            break

    if selected_category:
        candidates = candidates[
            candidates["category"].str.lower() == selected_category.lower()
        ]

    budget = extract_budget(question)
    if budget is not None:
        candidates = candidates[candidates["price"] <= budget]

    rating_match = re.search(
        r"(?:rating|rated)\s*(?:above|over|at least)?\s*(\d(?:\.\d)?)",
        q
    )
    if rating_match:
        min_rating = float(rating_match.group(1))
        candidates = candidates[candidates["rating"] >= min_rating]

    if candidates.empty:
        return []

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    candidate_indices = candidates.index.to_numpy()
    candidate_vectors = product_embeddings[candidate_indices]
    scores = candidate_vectors @ query_embedding

    ranked = candidates.copy()
    ranked["match_score"] = scores

    ranked = ranked.sort_values(
        by=["match_score", "rating"],
        ascending=[False, False]
    ).head(top_n)

    columns = [
        "product_id",
        "product_name",
        "category",
        "price",
        "stock",
        "rating",
        "description",
    ]

    return [
        clean_record(record)
        for record in ranked[columns].to_dict(orient="records")
    ]

def customer_support_agent(question):
    context = retrieve_context(question)

    order_match = re.search(r"\bO\d{4}\b", question.upper())
    order_info = None

    if order_match:
        order_info = find_order(order_match.group(0))

    system_prompt = """
You are the TechStore Customer Support Agent.

Your responsibilities:
- Company information
- Return policy
- Shipping policy
- Warranty policy
- Payment policy
- Order status and order information

Rules:
- Answer only from the supplied company context and order data.
- Do not invent company rules.
- If an order ID is not found, say that clearly.
- Never ask customers to send card numbers, passwords, or security codes.
- Keep answers clear and helpful.
"""

    user_prompt = f"""
Customer question:
{question}

Relevant company knowledge:
{context}

Order information:
{order_info}
"""

    return call_llm(system_prompt, user_prompt)

def product_agent(question):
    products = recommend_products(question, top_n=5)

    system_prompt = """
You are the TechStore Product Agent.

Your responsibilities:
- Answer questions about TechStore products.
- Explain product details and specifications.
- Recommend products based on the customer's needs, budget, category,
  specifications, rating, and stock.

Rules:
- Use only the supplied product records.
- Never invent a product, price, rating, specification, or stock value.
- If there is no suitable match, say so.
- When recommending products, briefly explain why each recommendation fits.
"""

    user_prompt = f"""
Customer question:
{question}

Matching product records:
{products}
"""

    return call_llm(system_prompt, user_prompt)

def routing_agent(question):
    system_prompt = """
You are a routing agent for TechStore.

Choose exactly one destination:

CUSTOMER_SUPPORT
Use for:
- company information
- returns
- shipping
- warranty
- payments
- refunds
- order status
- order IDs

PRODUCT
Use for:
- product search
- product specifications
- price questions
- stock
- ratings
- product comparisons
- product recommendations

Return only CUSTOMER_SUPPORT or PRODUCT.
"""

    try:
        route = call_llm(system_prompt, question, temperature=0).upper()

        if "PRODUCT" in route:
            return "product"

        if "CUSTOMER_SUPPORT" in route:
            return "customer_support"

    except Exception:
        pass

    product_words = [
        "product", "laptop", "smartphone", "phone", "audio",
        "headphone", "earbud", "monitor", "accessory",
        "recommend", "budget", "price", "stock", "rating",
        "specification", "specs"
    ]

    if any(word in question.lower() for word in product_words):
        return "product"

    return "customer_support"

def chat(question):
    route = routing_agent(question)

    if route == "product":
        answer = product_agent(question)
    else:
        answer = customer_support_agent(question)

    return {
        "route": route,
        "answer": answer
    }

app = FastAPI(title="TechStore AI Customer Support")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    try:
        return chat(message)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )
