# AI Reading PDF – Document Q&A with RAG

An AI-powered document question-answering application built using **Retrieval-Augmented Generation (RAG)**.

The application allows users to upload PDF, Word, and TXT documents, then ask questions based on their contents. It retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate context-aware answers.

## 1. Features

- Upload multiple documents.
- Supports PDF, DOCX, and TXT formats.
- Automatic text extraction.
- Text chunking with overlap.
- Multilingual semantic search using MiniLM embeddings.
- Keyword-based search using BM25.
- Hybrid retrieval using FAISS and BM25.
- Answer generation using Qwen2.5 3B.
- Local LLM execution through Ollama.
- Display retrieved document references and source excerpts.
- Adjustable Top-K retrieval configuration.
- Chat history during the current application session.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Programming language |
| Streamlit | Web application interface |
| LangChain | RAG orchestration |
| LangChain Classic | RetrievalQA and EnsembleRetriever |
| LangChain Community | Document loaders, FAISS, and BM25 |
| LangChain HuggingFace | Embedding integration |
| LangChain Ollama | Local LLM integration |
| MiniLM | Text embedding |
| FAISS | Vector database |
| BM25 | Keyword-based retrieval |
| Qwen2.5 3B | Answer generation |
| Ollama | Local LLM runtime |
| PyTorch | Deep learning framework |
| PyPDF | PDF document extraction |
| Docx2txt | Word document extraction |

## 3. Application Architecture

The application uses a **Retrieval-Augmented Generation (RAG)** architecture with hybrid retrieval.

Instead of relying only on semantic similarity, the application combines two retrieval approaches:

- **FAISS:** Finds relevant document chunks based on semantic similarity.
- **BM25:** Finds relevant document chunks based on keyword matching.

The retrieved results are combined using LangChain's `EnsembleRetriever` before being passed to the LLM.

```text
             User Upload Documents
                      |
                      v
                Document Loader
                (PDF / DOCX / TXT)
                      |
                      v
                Text Extraction
                      |
                      v
                 Text Chunking
                      |
             +--------+--------+
             |                 |
             v                 v
       MiniLM Embedding     BM25 Index
             |                 |
             v                 |
        FAISS Vector Store     |
             |                 |
             +--------+--------+
                      |
                      v
              User Question
                      |
                      v
               Hybrid Retrieval
              (FAISS + BM25)
                      |
                      v
              Ensemble Retriever
                      |
                      v
             Retrieved Documents
                      |
                      v
                RAG Prompt
                      |
                      v
               Qwen2.5 3B
                 (Ollama)
                      |
                      v
               Generated Answer
                      |
                      v
            Answer + Source References
```

## 4. Prerequisites

Before running the application, make sure the following software is installed:

- Python 3.14
- Visual Studio Code
- Git (optional)
- Ollama
- Internet connection for the initial dependency and embedding model downloads

The Qwen2.5 3B model must also be available locally through Ollama.

## 5. Project Structure

```text
ai-reading-pdf/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── .venv/
```

Note: `.venv` is a local virtual environment and should not be committed to Git.

## 6. Installation & Setup

### Step 1 – Clone Repository

```bash
git clone https://github.com/yusep29/ai-reading-pdf
cd ai-reading-pdf
```

Alternatively, open the existing project folder directly in VS Code.

### Step 2 – Create Virtual Environment

This project uses Python 3.14.

```powershell
py -3.14 -m venv .venv
```

### Step 3 – Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Step 4 – Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 5 – Install Dependencies

```powershell
pip install -r requirements.txt
```

Use the dependency versions specified in the current `requirements.txt`.

### Step 6 – Install and Configure Ollama

Download and install Ollama:

https://ollama.com/download

Download the Qwen2.5 3B model:

```powershell
ollama pull qwen2.5:3b
```

Verify that the model is available:

```powershell
ollama list
```

Make sure the Ollama service is running. The application connects to the local Ollama API at:

```text
http://localhost:11434
```

### Step 7 – Run Application

```powershell
streamlit run app.py
```

The application will be available at:

http://localhost:8501

## 7. How to Use

1. Open the application in your browser.
2. Upload one or more reference documents (PDF, DOCX, or TXT).
3. Click **Proses & Latih Pengetahuan AI**.
4. Wait until document extraction, chunking, embedding generation, and retrieval indexing are completed.
5. Enter a question in the chat interface.
6. Read the generated answer.
7. Expand the source reference section to inspect the retrieved document excerpts.

## 8. AI Models

The application uses two main AI components.

### 8.1 Embedding Model

**Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Purpose:

- Convert document chunks into vector representations.
- Support semantic similarity search.
- Support multilingual text, including Indonesian and English.

The embedding model is downloaded from Hugging Face and cached locally for subsequent use.

### 8.2 Generative Model

**Model:** `qwen2.5:3b`

**Runtime:** Ollama

Purpose:

- Generate natural language answers.
- Use retrieved document chunks as context.
- Answer questions based on uploaded documents.
- Run locally without requiring a cloud-based LLM API.

The model must be downloaded through Ollama before running the application.

## 9. Retrieval Configuration

### 9.1 Text Chunking

The application splits extracted documents into smaller text chunks before indexing them.

Current configuration:

```python
chunk_size=1500
chunk_overlap=250
```

This means:

- Each text chunk contains approximately 1,500 characters.
- Adjacent chunks share 250 characters to preserve contextual continuity.

### 9.2 Hybrid Retrieval

The application combines two retrieval methods.

**FAISS – Semantic Search**

FAISS retrieves document chunks based on vector similarity. It helps identify relevant information even when the wording of the question differs from the document.

**BM25 – Keyword Search**

BM25 retrieves document chunks based on keyword relevance. It helps identify specific terms, headings, and phrases in documents.

**EnsembleRetriever**

Both retrieval methods are combined using LangChain's `EnsembleRetriever`.

Current configuration:

```python
retrievers=[faiss_retriever, bm25_retriever]
weights=[0.5, 0.5]
```

Both retrieval methods contribute equally to the hybrid retrieval process.

### 9.3 Retrieval Top-K

The application allows users to adjust the number of retrieved document chunks.

For example:

```python
top_k = 5
```

A higher Top-K value provides more context to the LLM, but may also introduce less relevant information.

### 9.4 LLM Generation Parameters

The application uses Ollama with the following configuration:

```python
OllamaLLM(
    model="qwen2.5:3b",
    base_url="http://localhost:11434",
    temperature=0.2,
    num_predict=512
)
```

- `model`: Specifies the local Qwen model.
- `base_url`: Ollama API endpoint.
- `temperature`: Controls response randomness.
- `num_predict`: Limits the maximum number of generated tokens.

## 10. Troubleshooting

### A. Python Version

Check the active Python version:

```powershell
python --version
```

Make sure the virtual environment is activated before installing dependencies or running the application.

### B. PowerShell Execution Policy

If virtual environment activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### C. Ollama Connection Error

If the application cannot connect to Ollama:

1. Make sure Ollama is installed.
2. Verify that the Ollama service is running.
3. Check whether the Qwen model is available.

```powershell
ollama list
```

Test the local Ollama API:

```powershell
curl http://localhost:11434/api/tags
```

### D. Model Not Found

If the Qwen model is unavailable, download it:

```powershell
ollama pull qwen2.5:3b
```

### E. Dependency Installation Error

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Then reinstall the dependencies:

```powershell
pip install -r requirements.txt
```

If an installation error occurs, verify the Python version and the package versions in the active virtual environment.

### F. Embedding Model Download

The first execution requires downloading the MiniLM embedding model from Hugging Face.

An internet connection is required during the initial download. Subsequent executions should reuse the locally cached model.

### G. Application Port

If port 8501 is already occupied:

```powershell
streamlit run app.py --server.port 8502
```

## 11. Limitations

- The application does not perform model training or fine-tuning.
- Knowledge is obtained through document retrieval (RAG).
- Answer quality depends on document quality and retrieval relevance.
- Hybrid retrieval improves retrieval coverage but does not guarantee that every relevant passage will be retrieved.
- The generative model runs locally through Ollama and requires sufficient system resources.
- FAISS and BM25 indexes are maintained in Streamlit session state.
- Uploaded documents need to be processed again when the session state is lost.
- Chat history is maintained during the current session but is not necessarily used as conversational context for subsequent RAG queries.
- Model execution performance depends on available CPU and GPU resources.

## 12. License

This project is developed for educational and practical purposes as part of an Artificial Intelligence learning project.