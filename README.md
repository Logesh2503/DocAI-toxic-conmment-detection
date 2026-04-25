<![CDATA[# 🛡️ DocChat AI — Document Q&A & Toxicity Detector

A Streamlit-powered application that combines **RAG-based Document Q&A** with **Multi-label Toxicity Detection**, built on top of HuggingFace Transformers, FAISS, and Sentence-Transformers.

---

## ✨ Features

### 💬 Document Q&A (RAG Pipeline)
- **Multi-format support** — Upload and query PDF, DOCX, TXT, and CSV files.
- **Semantic search** — Documents are chunked and embedded using `all-MiniLM-L6-v2`, then indexed with FAISS for fast cosine-similarity retrieval.
- **Grounded answers** — Responses are synthesized from the most relevant document chunks, with confidence scores and source references.
- **Chat interface** — Conversational Q&A with full chat history.

### 🛡️ Toxic Comment Detection
- **Multi-label classification** — Detects 6 toxicity categories simultaneously: *Toxic, Severely Toxic, Obscene, Threatening, Insulting,* and *Identity Hate*.
- **Powered by `unitary/toxic-bert`** — A BERT model fine-tuned on the Jigsaw Toxic Comment dataset.
- **Adjustable threshold** — Tune sensitivity from 0.1 (more sensitive) to 0.9 (stricter).
- **Visual severity breakdown** — Per-label progress bars, overall severity badge (Clean / Mild / Moderate / Severe), and quick-test examples.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Streamlit UI                      │
│  ┌──────────────────┐  ┌──────────────────────────┐ │
│  │  Document Q&A    │  │  Toxicity Detector       │ │
│  │  Tab             │  │  Tab                     │ │
│  └────────┬─────────┘  └────────────┬─────────────┘ │
│           │                         │               │
│  ┌────────▼─────────┐  ┌────────────▼─────────────┐ │
│  │  RAG Engine      │  │  toxic_detector.py       │ │
│  │  • SentenceTF    │  │  • toxic-bert            │ │
│  │  • FAISS Index   │  │  • Multi-label sigmoid   │ │
│  │  • Extractive QA │  │  • 6 toxicity labels     │ │
│  └────────┬─────────┘  └──────────────────────────┘ │
│           │                                         │
│  ┌────────▼─────────┐                               │
│  │  document_       │                               │
│  │  processor.py    │                               │
│  │  • PDF/DOCX/TXT  │                               │
│  │  • CSV parsing   │                               │
│  │  • Text chunking │                               │
│  └──────────────────┘                               │
└─────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
toxicanalyser/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── utils/
    ├── __init__.py           # Package init
    ├── document_processor.py # PDF/DOCX/TXT/CSV text extraction & chunking
    ├── rag_engine.py         # FAISS vector index, semantic search, answer generation
    └── toxic_detector.py     # Toxic-BERT model loading & multi-label classification
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **pip** (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/toxicanalyser.git
   cd toxicanalyser
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501** in your default browser.

> **First launch note:** The first run will download the required models from HuggingFace (~100 MB for `all-MiniLM-L6-v2` and ~440 MB for `toxic-bert`). Subsequent launches will use the cached models.

---

## 📖 Usage Guide

### Document Q&A

1. Click **"🔄 Load / Reload Models"** in the sidebar to initialize the models.
2. Upload a document (PDF, DOCX, TXT, or CSV) using the sidebar file uploader.
3. Once indexed, switch to the **💬 Document Q&A** tab.
4. Type your question in the chat input — the system retrieves relevant chunks and synthesizes an answer with confidence scores.

### Toxicity Detection

1. Navigate to the **🛡️ Toxicity Detector** tab.
2. Enter or paste text in the text area.
3. Adjust the detection threshold slider if needed.
4. Click **"🔍 Analyze Toxicity"** to see per-label scores and an overall severity verdict.
5. Use the **Quick Test Examples** to try pre-built clean, mild, and severe samples.

---

## 🔧 Technical Details

### Models Used

| Component           | Model                   | Details                                   |
| ------------------- | ----------------------- | ----------------------------------------- |
| Toxicity Detection  | `unitary/toxic-bert`    | Fine-tuned BERT, 6-label sigmoid heads    |
| Document Embeddings | `all-MiniLM-L6-v2`     | 384-dim sentence embeddings               |
| Vector Store        | FAISS (`IndexFlatIP`)   | Exact cosine similarity search            |

### RAG Pipeline

1. **Extract** — Document text is parsed from the uploaded file (PDF via PyPDF2, DOCX via python-docx, TXT/CSV via pandas).
2. **Chunk** — Text is split into overlapping chunks (400 words, 60-word overlap) for granular retrieval.
3. **Embed** — Each chunk is encoded into a 384-dimensional vector using Sentence-Transformers.
4. **Index** — Vectors are stored in a FAISS inner-product index (equivalent to cosine similarity on normalized vectors).
5. **Retrieve** — The user's query is embedded and the top-5 most similar chunks are retrieved.
6. **Synthesize** — An extractive answer is generated by scoring and combining the most query-relevant sentences from the retrieved chunks.

### Toxicity Detection Pipeline

1. **Tokenize** — Input text is tokenized using BERT's WordPiece tokenizer (max 512 tokens).
2. **Encode** — Tokens pass through 12 transformer encoder layers.
3. **Classify** — The `[CLS]` representation is fed to 6 independent sigmoid heads.
4. **Threshold** — Labels with a score above the user-defined threshold are flagged as active.
5. **Severity** — An overall severity level is assigned based on the maximum toxicity score.

---

## 📦 Dependencies

| Package               | Purpose                           |
| --------------------- | --------------------------------- |
| `streamlit`           | Web UI framework                  |
| `torch`               | PyTorch backend for models        |
| `transformers`        | HuggingFace model hub & inference |
| `sentence-transformers`| Sentence embeddings              |
| `faiss-cpu`           | Vector similarity search          |
| `PyPDF2`              | PDF text extraction               |
| `python-docx`         | DOCX text extraction              |
| `pandas`              | CSV processing                    |
| `numpy`               | Numerical operations              |

---

## 📄 License

This project is for educational and demonstration purposes.

---

## 🙏 Acknowledgments

- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — Model hub and inference library
- [unitary/toxic-bert](https://huggingface.co/unitary/toxic-bert) — Pre-trained toxicity classification model
- [Sentence-Transformers](https://www.sbert.net/) — Sentence embedding models
- [FAISS](https://github.com/facebookresearch/faiss) — Efficient similarity search
- [Streamlit](https://streamlit.io/) — Rapid web app framework
- [Jigsaw Toxic Comment Dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) — Training data for the toxicity model
]]>
