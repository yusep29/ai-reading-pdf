
import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# ==============================================================================
# KONFIGURASI HALAMAN WEB
# ==============================================================================

st.set_page_config(
    page_title="AI Document Q&A (RAG + Ollama)",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Document Q&A - RAG with Ollama")

st.markdown("""
**Modul Praktikum Kecerdasan Buatan**

Aplikasi tanya jawab dokumen menggunakan arsitektur **Retrieval-Augmented Generation (RAG)**.

- **MiniLM**: Semantic search dan text embedding.
- **FAISS**: Vector database.
- **Qwen2.5 3B (Ollama)**: Generasi jawaban berdasarkan dokumen.
""")

# ==============================================================================
# KONFIGURASI MODEL
# ==============================================================================

OLLAMA_MODEL = "qwen2.5:3b"

# ==============================================================================
# FUNGSI PEMUATAN MODEL EMBEDDING
# ==============================================================================

@st.cache_resource
def load_embedding_model():
    """
    Memuat Transformer Encoder untuk mengubah teks menjadi embedding.
    """

    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    return HuggingFaceEmbeddings(
        model_name=model_name
    )


# ==============================================================================
# FUNGSI PEMUATAN LLM DARI OLLAMA
# ==============================================================================

@st.cache_resource
def load_llm_model():
    """
    Memuat model Qwen2.5 3B melalui Ollama.
    Pastikan Ollama sudah berjalan di localhost:11434.
    """

    return OllamaLLM(
        model=OLLAMA_MODEL,
        base_url="http://localhost:11434",
        temperature=0.2,
        num_predict=512
    )


# ==============================================================================
# FUNGSI PEMROSESAN DOKUMEN (PDF, WORD, TXT)
# ==============================================================================

def process_uploaded_files(uploaded_files):
    """
    Membaca dokumen, mengekstrak teks, dan memecahnya menjadi chunks.
    """

    all_documents = []

    for uploaded_file in uploaded_files:

        file_extension = os.path.splitext(
            uploaded_file.name
        )[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=file_extension
        ) as tmp_file:

            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:

            if file_extension == ".pdf":
                loader = PyPDFLoader(tmp_file_path)

            elif file_extension == ".docx":
                loader = Docx2txtLoader(tmp_file_path)

            elif file_extension == ".txt":
                loader = TextLoader(
                    tmp_file_path,
                    encoding="utf-8"
                )

            else:
                st.warning(
                    f"Format file {uploaded_file.name} tidak didukung."
                )
                continue

            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            all_documents.extend(docs)

        finally:

            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

    # Text Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=250,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = text_splitter.split_documents(all_documents)

    return chunks


# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:

    st.header("1. Unggah Dokumen")

    uploaded_files = st.file_uploader(
        "Pilih dokumen referensi (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    process_btn = st.button(
        "Proses Dokumen",
        type="primary"
    )

    st.divider()

    st.markdown("### Parameter Retrieval")

    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
        help="Jumlah potongan teks yang diambil dari FAISS."
    )

    st.divider()

    st.markdown("### Model AI")

    st.info(f"LLM: {OLLAMA_MODEL}")
    st.caption("Embedding: Multilingual MiniLM")


# ==============================================================================
# SESSION STATE
# ==============================================================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ==============================================================================
# PROSES DOKUMEN
# ==============================================================================

if process_btn:

    if not uploaded_files:

        st.sidebar.error(
            "Silakan upload minimal satu dokumen."
        )

    else:

        try:

            with st.spinner(
                "Membaca dokumen dan membuat embedding..."
            ):

                chunks = process_uploaded_files(uploaded_files)

                # DEBUG: Cari semua chunk yang mengandung Abstract
                abstract_chunks = [
                    chunk for chunk in chunks
                    if "abstract" in chunk.page_content.lower()
                    or "abstrak" in chunk.page_content.lower()
                ]

                st.write("Jumlah chunk:", len(chunks))
                st.write("Chunk yang mengandung Abstract:", len(abstract_chunks))

                for idx, chunk in enumerate(abstract_chunks):
                    with st.expander(f"Abstract Chunk {idx + 1}"):
                        st.write("Page:", chunk.metadata.get("page"))
                        st.write(chunk.page_content)

                if not chunks:
                    st.error("Tidak ditemukan teks dalam dokumen.")
                    st.stop()

                embeddings = load_embedding_model()

                st.session_state.vector_store = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                st.session_state.bm25_retriever = BM25Retriever.from_documents(
                    chunks
                )

                st.session_state.chat_history = []

            st.sidebar.success(
                f"Berhasil memproses {len(chunks)} chunks "
                f"dari {len(uploaded_files)} dokumen."
            )

        except Exception as e:

            st.sidebar.error(
                f"Gagal memproses dokumen: {str(e)}"
            )


# ==============================================================================
# AREA TANYA JAWAB
# ==============================================================================

st.header("2. Ajukan Pertanyaan ke Dokumen")

if st.session_state.vector_store is None:

    st.info(
        "Silakan upload dokumen dan klik Proses Dokumen "
        "untuk memulai."
    )

else:

    # Menampilkan riwayat chat
    for chat in st.session_state.chat_history:

        with st.chat_message(chat["role"]):

            st.markdown(chat["content"])

            if "sources" in chat:

                with st.expander("Lihat Sumber Referensi"):

                    for idx, src in enumerate(chat["sources"]):

                        st.markdown(
                            f"**Kutipan {idx + 1}** "
                            f"(Sumber: `{src.metadata.get('source', 'Unknown')}`)"
                        )

                        st.caption(src.page_content)

    # Input pertanyaan
    user_question = st.chat_input(
        "Tanyakan sesuatu berdasarkan dokumen..."
    )

    if user_question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Mencari konteks dan menyusun jawaban menggunakan Qwen..."
            ):

                try:

                    # Load LLM dari Ollama
                    llm = load_llm_model()

                    # Prompt RAG
                    prompt_template = """
Kamu adalah asisten AI yang membantu pengguna memahami dokumen ilmiah.

INSTRUKSI:
1. Jawab berdasarkan informasi dalam konteks.
2. Gunakan Bahasa Indonesia yang jelas.
3. Jangan mengarang informasi.
4. Jika ditanya tentang Abstract, prioritaskan bagian Abstract.
5. Jika ditanya tentang tujuan penelitian, cari informasi tujuan penelitian.
6. Jika informasi tidak ditemukan, katakan dengan jujur.
7. Pertahankan istilah teknis dari dokumen.
8. Berikan jawaban yang lengkap tetapi tidak bertele-tele.

KONTEKS:
{context}

PERTANYAAN:
{question}

JAWABAN:
"""

                    PROMPT = PromptTemplate(
                        template=prompt_template,
                        input_variables=["context", "question"]
                    )

                    # Retriever
                    faiss_retriever = st.session_state.vector_store.as_retriever(
                        search_kwargs={"k": top_k}
                    )

                    bm25_retriever = st.session_state.bm25_retriever
                    bm25_retriever.k = top_k

                    retriever = EnsembleRetriever(
                        retrievers=[
                            faiss_retriever,
                            bm25_retriever
                        ],
                        weights=[0.5, 0.5]
                    )

                    # DEBUG: Memeriksa hasil retrieval FAISS
                    debug_docs = retriever.invoke(user_question)

                    with st.expander("DEBUG - Retrieved Documents"):
                        for idx, doc in enumerate(debug_docs):
                            st.markdown(f"### Chunk {idx + 1}")
                            st.write("Source:", doc.metadata.get("source"))
                            st.write("Page:", doc.metadata.get("page"))
                            st.text(doc.page_content)

                    # RAG Chain
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=retriever,
                        return_source_documents=True,
                        chain_type_kwargs={
                            "prompt": PROMPT
                        }
                    )

                    response = qa_chain.invoke({
                        "query": user_question
                    })

                    answer = response["result"]
                    source_docs = response["source_documents"]

                    st.markdown(answer)

                    # Menampilkan sumber referensi
                    with st.expander("Lihat Sumber Referensi"):

                        for idx, src in enumerate(source_docs):

                            st.markdown(
                                f"**Kutipan {idx + 1}** "
                                f"(Sumber: `{src.metadata.get('source', 'Unknown')}`)"
                            )

                            st.caption(src.page_content)

                    # Simpan percakapan
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_docs
                    })

                except Exception as e:

                    st.error(
                        f"Gagal menghasilkan jawaban: {str(e)}"
                    )
