# AI PDF Research Assistant — LLM + RAG

A resume-ready Retrieval-Augmented Generation (RAG) project that lets users upload PDF documents and ask questions about them.

## Features

- Multiple PDF upload
- PDF text extraction with PyPDF
- Configurable text chunking
- Sentence-Transformer embeddings
- FAISS vector similarity search
- Top-k semantic retrieval
- Groq or OpenAI LLM generation
- Source/page references
- Streamlit user interface

## Architecture

PDFs → Text Extraction → Chunking → Embeddings → FAISS Vector DB → Semantic Retrieval → Prompt Construction → LLM → Answer + Sources

## Setup

### 1. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API key

Copy `.env.example` to `.env`.

For Groq:

```env
GROQ_API_KEY=your_key
```

Or for OpenAI:

```env
OPENAI_API_KEY=your_key
```

### 4. Run

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Suggested Resume Description

**AI-Powered PDF Research Assistant | LLM & RAG**

- Developed a Retrieval-Augmented Generation (RAG) pipeline for question answering over PDF documents using semantic chunking, Sentence-Transformer embeddings, and FAISS vector search.
- Integrated Groq/OpenAI LLMs with retrieved document context to generate grounded responses and reduce unsupported answers.
- Built an interactive Streamlit interface supporting multi-PDF ingestion, configurable retrieval, and source/page-level references.

## Project Structure

```text
pdf_rag_assistant/
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```
