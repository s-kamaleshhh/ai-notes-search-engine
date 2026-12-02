# AI Notes Search Engine

An AI-powered PDF Question Answering system built using Retrieval-Augmented Generation (RAG).

## Features
- Upload multiple PDF documents
- Extract text from PDF files
- Split documents into chunks
- Generate semantic embeddings
- Store vectors using Qdrant
- Ask questions in natural language
- Get AI-generated answers using Groq
- View source document and page references

## Tech Stack
- Python
- FastAPI
- Streamlit
- Qdrant
- Sentence Transformers
- Groq LLM
- PyPDF

## Architecture

PDF Upload → Text Extraction → Chunking → Embeddings → Qdrant → Semantic Search → Groq LLM → Answer with Sources

## Project Structure

    Ai_Project/
    ├── src/
    │   ├── pdf_loader.py
    │   ├── text_splitter.py
    │   ├── vector_store.py
    │   └── llm.py
    ├── main.py
    ├── app.py
    └── requirements.txt

## Project Status

Development and cloud deployment in progress.

## Author

Built as an AI/ML project.
