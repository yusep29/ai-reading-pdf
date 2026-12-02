# AI Reading PDF – Document Q&A with RAG

Aplikasi tanya jawab dokumen berbasis Artificial Intelligence (AI) menggunakan pendekatan **Retrieval-Augmented Generation (RAG)**.

Aplikasi ini memungkinkan pengguna mengunggah dokumen PDF, Word, dan TXT, kemudian mengajukan pertanyaan berdasarkan isi dokumen tersebut. AI akan mencari informasi yang relevan dan menghasilkan jawaban berdasarkan konten dokumen.

## 1. Features

- Upload multiple documents.
- Mendukung format PDF, DOCX, dan TXT.
- Automatic text extraction.
- Text chunking dengan overlap.
- Semantic search menggunakan Transformer Embedding.
- Vector search menggunakan FAISS.
- Generate answers menggunakan Flan-T5.
- Menampilkan sumber referensi dari dokumen.
- Chat history selama session aplikasi berlangsung.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Programming language |
| Streamlit | Web application interface |
| LangChain | RAG orchestration |
| Hugging Face Transformers | AI model execution |
| MiniLM | Text embedding |
| FAISS | Vector database |
| Flan-T5 Base | Answer generation |
| PyTorch | Deep learning framework |
| PyPDF | PDF document extraction |
| Docx2txt | Word document extraction |

## 3. Application Architecture

The application uses a Retrieval-Augmented Generation (RAG) architecture.

```text
User Upload Document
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
(500 characters, overlap 100)
        |
        v
MiniLM Embedding
        |
        v
FAISS Vector Store
        |
        v
User Question
        |
        v
Semantic Search
(Top-K relevant chunks)
        |
        v
Flan-T5 Base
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
- Internet connection for the first model download

## 5. Project Structure

```text
ai-reading-pdf/
│
├── app.py
├── requirements.txt
├── README.md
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

Important: Use the updated dependency versions in `requirements.txt`. The original dependency versions were designed for an older Python and Transformers environment.

### Step 6 – Run Application

```powershell
streamlit run app.py
```

The application will be available at:

http://localhost:8501

## 7. How to Use

1. Open the application in your browser.
2. Upload one or more reference documents (PDF, DOCX, or TXT).
3. Click **Proses & Latih Pengetahuan AI**.
4. Wait until the document processing and embedding generation are completed.
5. Enter a question in the chat interface.
6. Read the generated answer.
7. Expand the source reference section to inspect the document excerpts used by the AI.

## 8. AI Models

The application uses two pretrained Transformer models.

### Embedding Model

**Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Purpose:
- Convert document chunks into vector representations.
- Support semantic similarity search.
- Support multilingual text, including Indonesian and English.

### Generative Model

**Model:** `google/flan-t5-base`

Purpose:
- Generate natural language answers.
- Use retrieved document chunks as context.
- Answer questions based on the uploaded documents.

Both models are downloaded automatically from Hugging Face when first required and cached locally for subsequent use.

## 9. Important Configuration

### Text Chunking

Current configuration:

```python
chunk_size=500
chunk_overlap=100
```

This means:
- Each text chunk contains approximately 500 characters.
- Adjacent chunks share 100 characters to preserve contextual continuity.

### Retrieval Top-K

Default configuration:

```python
top_k = 3
```

The application retrieves the three most relevant text chunks to provide context for answer generation.

The value can be adjusted through the sidebar.

### Generation Parameters

```python
max_length=512
temperature=0.2
do_sample=True
```

These parameters control the text generation process.

## 10. Troubleshooting

### A. Python Version Compatibility

This project was configured for Python 3.14 with updated dependencies.

If you encounter installation errors, check the active Python version:

```powershell
python --version
```

### B. PowerShell Execution Policy

If virtual environment activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### C. Transformers text2text-generation Error

If you encounter:

```text
KeyError: The task text2text-generation has been removed
```

Check the installed Transformers version:

```powershell
python -c "import transformers; print(transformers.__version__)"
```

The working configuration tested for this project uses:

```text
transformers==4.57.1
```

Install the compatible version:

```powershell
pip install "transformers==4.57.1" "huggingface-hub>=0.34,<1.0" "tokenizers>=0.22,<0.23"
```

### D. Model Download

The first execution requires downloading pretrained models from Hugging Face.

An internet connection is required during the initial download.

Subsequent executions should reuse the locally cached models.

### E. Application Port

If port 8501 is already occupied:

```powershell
streamlit run app.py --server.port 8502
```

## 11. Limitations

- The application does not perform model training or fine-tuning.
- Knowledge is obtained through document retrieval (RAG).
- FAISS vector storage is maintained in Streamlit session state.
- Uploaded documents need to be processed again when the session state is lost.
- Chat history is maintained during the current session but is not used as conversational context for subsequent RAG queries.
- Answer quality depends on document quality and retrieved context.
- Model execution currently uses CPU when CUDA is unavailable.

## 12. License

This project is developed for educational and practical purposes as part of an Artificial Intelligence learning project.
