#TechStore AI Customer Support Multi-Agent System

Project Overview

This project is an AI-powered customer support system for TechStore, an online electronics store.

The system uses:

Retrieval-Augmented Generation (RAG)

Large Language Models (LLMs)

Multi-Agent Architecture

Chroma Vector Database

Sentence Transformer Embeddings

FastAPI

HTML, CSS, and JavaScript

CSV-based order and product data

The system automatically understands a customer's question and routes it to the correct specialized AI agent.

Main Features

1. Customer Support Agent

The Customer Support Agent handles questions about:

Company information

Return policy

Shipping policy

Warranty policy

Payment policy

Refunds

Order status

Order information

The agent uses the TechStore company PDF documents as a RAG knowledge base.

It can also search orders.csv when the customer provides an order ID.

2. Product Agent

The Product Agent handles:

Product search

Product details

Product specifications

Product prices

Product stock

Product ratings

Product comparisons

Product recommendations

The agent uses products.csv and can recommend products based on:

Budget

Category

Product description

Rating

Specifications

Availability

3. Routing Agent

The Routing Agent analyzes every customer question and decides which specialized agent should answer it.

Example:

Customer Question
       |
       v
 Routing Agent
    /      \
   /        \
  v          v
Customer    Product
Support     Agent
Agent

Examples:

"What is your return policy?"
-> Customer Support Agent

"Recommend a laptop under $700"
-> Product Agent

"Where is order O0001?"
-> Customer Support Agent

"Do you have highly rated monitors?"
-> Product Agent

RAG System

The Customer Support Agent uses Retrieval-Augmented Generation.

The RAG pipeline is:

PDF Documents
     |
     v
Text Extraction
     |
     v
Text Chunking
     |
     v
SentenceTransformer Embeddings
     |
     v
Chroma Vector Database
     |
     v
Relevant Context Retrieval
     |
     v
Customer Support Agent
     |
     v
Final Answer

The project uses the following documents as the knowledge base:

company_info.pdf

payment_policy.pdf

return_policy.pdf

shipping_policy.pdf

warranty_policy.pdf

Order Lookup Tool

Order information is stored in:

orders.csv

When a customer includes an order ID such as:

O0001

the Customer Support Agent searches the order dataset and provides the available order information.

Product Recommendation System

Product information is stored in:

products.csv

The recommendation system uses product information including:

Product name

Category

Price

Stock

Rating

Description

It also uses semantic embeddings to rank products based on the customer's request.

Example:

Recommend a laptop under $700

The system:

Detects the requested category.

Extracts the budget.

Filters matching products.

Uses semantic similarity.

Ranks the best matching products.

Sends the results to the Product Agent.

System Architecture

                    Customer
                       |
                       v
             HTML / CSS / JavaScript
                       |
                       v
                   FastAPI
                       |
                       v
                Routing Agent
                 /          \
                /            \
               v              v
   Customer Support Agent   Product Agent
          |                     |
          |                     |
     +----+----+          products.csv
     |         |
     v         v
    RAG     Order Tool
     |         |
     v         v
   Chroma   orders.csv
     |
     v
Company & Policy PDFs

Technologies Used

AI and Machine Learning

Python

Groq API

Sentence Transformers

all-MiniLM-L6-v2

Retrieval-Augmented Generation

Multi-Agent System

Vector Database

ChromaDB

Backend

FastAPI

Uvicorn

Frontend

HTML

CSS

JavaScript

Data

Pandas

NumPy

CSV

PDF documents

Project Structure

TechStore-AI-Customer-Support/
|
|-- app.py
|-- index.html
|-- requirements.txt
|-- .gitignore
|
|-- products.csv
|-- orders.csv
|
|-- company_info.pdf
|-- payment_policy.pdf
|-- return_policy.pdf
|-- shipping_policy.pdf
|-- warranty_policy.pdf
|
|-- TechStore_MultiAgent.ipynb
|
`-- README.md

Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Move into the project directory:

cd TechStore-AI-Customer-Support

Install the required packages:

pip install -r requirements.txt

Environment Variable

The project requires a Groq API key.

Set the following environment variable:

GROQ_API_KEY

Do not upload your API key to GitHub.

Linux / macOS

export GROQ_API_KEY="your_api_key_here"

Windows PowerShell

$env:GROQ_API_KEY="your_api_key_here"

Running the Application

Start the FastAPI server:

uvicorn app:app --reload

Then open:

http://127.0.0.1:8000

The TechStore AI customer support interface should appear in the browser.

API Endpoints

Health Check

GET /health

Example response:

{
  "status": "ok"
}

Chat

POST /chat

Example request:

{
  "message": "Recommend a laptop under 700"
}

Example response structure:

{
  "route": "product",
  "answer": "AI generated response"
}

Example Questions

Customer Support

What is your return policy?

How long does shipping normally take?

What payment methods do you accept?

What does the warranty cover?

Can you check order O0001?

Product Questions

Recommend a laptop under $700.

Do you have highly rated monitors?

Recommend a smartphone within my budget.

Which audio products do you recommend?

What products are currently in stock?

Security

Sensitive credentials are not stored in the repository.

The .gitignore file excludes:

.env
chroma_db/
__pycache__/
.ipynb_checkpoints/

API keys should always be stored using environment variables or Google Colab Secrets.

Google Colab

The AI system was also developed and tested using Google Colab.

The notebook contains the project implementation step by step, including:

Installing dependencies

Loading the datasets

Reading the PDF files

Text chunking

Creating embeddings

Creating the Chroma vector database

RAG retrieval

Order lookup

Product recommendation

Groq LLM connection

Customer Support Agent

Product Agent

Routing Agent

FastAPI integration

System testing

Project Requirements Covered

This project implements:

Company documents as a RAG knowledge base

Product information from products.csv

Order information from orders.csv

PDF loading and text splitting

Embeddings

Chroma vector database

Relevant context retrieval

Customer Support Agent

Order lookup tool

Product Agent

Product recommendation system

Routing Agent

FastAPI backend

HTML/CSS/JavaScript frontend

Automatic routing between specialized agents

Future Improvements

Possible future improvements include:

Conversation memory

User authentication

Better product filters

More advanced agent orchestration

Persistent customer chat history

Admin dashboard

Database integration

Deployment to a production cloud platform

Additional specialized support agents
