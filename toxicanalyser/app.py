"""
DocChat AI — Document Q&A + Toxic Comment Detector
Streamlit application combining RAG-based document Q&A with toxicity analysis.
"""
import streamlit as st
from utils.document_processor import process_document
from utils.rag_engine import DocumentIndex, answer_question
from utils.toxic_detector import (
    analyze_toxicity, load_model, LABEL_DISPLAY,
    get_severity_color, get_severity_emoji
)

# ─── Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title="DocChat AI — Document Q&A & Toxicity Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #888;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .severity-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 24px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Session State ──────────────────────────────────────────────
if "doc_index" not in st.session_state:
    st.session_state.doc_index = DocumentIndex()
if "doc_text" not in st.session_state:
    st.session_state.doc_text = ""
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "models_loaded" not in st.session_state:
    st.session_state.models_loaded = False

# ─── Header ─────────────────────────────────────────────────────
st.markdown('<div class="main-header">🛡️ DocChat AI</div>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Document Q&A with RAG • Toxic Comment Detection</p>', unsafe_allow_html=True)

# ─── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    # Model loading button
    if st.button("🔄 Load / Reload Models", use_container_width=True):
        with st.spinner("Loading toxicity model (toxic-bert)..."):
            load_model()
        st.session_state.models_loaded = True
        st.success("✅ Models loaded successfully!")

    if st.session_state.models_loaded:
        st.info("✅ Toxicity model ready")
    else:
        st.warning("⚠️ Click the button above to load models first")

    st.divider()

    # Document upload
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Upload a document for Q&A",
        type=["pdf", "docx", "doc", "txt", "csv"],
        help="Supported formats: PDF, DOCX, TXT, CSV"
    )

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.doc_name:
            with st.spinner(f"Processing **{uploaded_file.name}**..."):
                try:
                    text = process_document(uploaded_file)
                    st.session_state.doc_text = text
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.doc_index = DocumentIndex()
                    st.session_state.doc_index.build(text)
                    st.session_state.chat_history = []
                    st.success(f"✅ Indexed **{uploaded_file.name}**")
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    if st.session_state.doc_index.is_ready():
        stats = st.session_state.doc_index.stats()
        st.metric("📊 Chunks Indexed", stats["total_chunks"])
        st.caption(f"Embed model: `{stats['embed_model']}`")

    st.divider()
    st.header("ℹ️ About")
    st.markdown("""
    **DocChat AI** combines:
    - 🔍 **RAG Pipeline** — FAISS + Sentence-Transformers for document Q&A
    - 🛡️ **Toxicity Detection** — `toxic-bert` for multi-label classification
    """)

# ─── Main Content: Tabs ─────────────────────────────────────────
tab_qa, tab_toxic, tab_info = st.tabs([
    "💬 Document Q&A",
    "🛡️ Toxicity Detector",
    "📖 Model Info"
])

# ── Tab 1: Document Q&A ─────────────────────────────────────────
with tab_qa:
    st.subheader("💬 Ask questions about your document")

    if not st.session_state.doc_index.is_ready():
        st.info("👈 Upload a document in the sidebar to get started.")
    else:
        # Display chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        if question := st.chat_input("Ask a question about the document..."):
            # Show user message
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            # Generate answer
            with st.chat_message("assistant"):
                with st.spinner("Searching document..."):
                    result = answer_question(question, st.session_state.doc_index)

                st.markdown(result["answer"])

                # Show confidence and sources
                conf = result["confidence"]
                conf_color = "🟢" if conf > 0.7 else "🟡" if conf > 0.4 else "🔴"
                st.caption(f"{conf_color} Confidence: {conf:.1%}")

                if result["sources"]:
                    with st.expander("📚 Source Chunks", expanded=False):
                        for i, (chunk, score) in enumerate(result["sources"][:3]):
                            st.markdown(f"**Chunk {i+1}** (relevance: {score:.3f})")
                            st.text(chunk[:300] + "..." if len(chunk) > 300 else chunk)
                            st.divider()

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result["answer"]
            })

# ── Tab 2: Toxicity Detector ────────────────────────────────────
with tab_toxic:
    st.subheader("🛡️ Toxic Comment Analysis")

    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        text_input = st.text_area(
            "Enter text to analyze for toxicity:",
            height=200,
            placeholder="Type or paste text here to check for toxic content...",
            key="toxic_input"
        )

        threshold = st.slider(
            "Detection Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="Lower = more sensitive, Higher = stricter"
        )

        analyze_btn = st.button(
            "🔍 Analyze Toxicity",
            use_container_width=True,
            type="primary"
        )

    with col_result:
        if analyze_btn and text_input.strip():
            if not st.session_state.models_loaded:
                with st.spinner("Loading model for first time..."):
                    load_model()
                    st.session_state.models_loaded = True

            with st.spinner("Analyzing..."):
                result = analyze_toxicity(text_input, threshold)

            if result["error"]:
                st.error(f"Error: {result['error']}")
            else:
                # Overall verdict
                emoji = get_severity_emoji(result["severity"])
                color = get_severity_color(result["severity"])

                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, #1a1a2e, #16213e);
                    border-left: 5px solid {color};
                    border-radius: 10px;
                    padding: 1.2rem;
                    margin-bottom: 1rem;
                ">
                    <h3 style="margin:0">{emoji} Verdict: {result['severity'].upper()}</h3>
                    <p style="margin:0.5rem 0 0 0; color: #aaa;">
                        Overall toxicity score: <strong style="color:{color}">{result['overall_score']:.1%}</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)

                # Per-label breakdown
                st.markdown("**Label Breakdown:**")
                for label, score in result["labels"].items():
                    display_name = LABEL_DISPLAY.get(label, label)
                    is_active = label in result["active_labels"]
                    bar_color = "🔴" if is_active else "⚪"

                    col_l, col_r = st.columns([3, 1])
                    with col_l:
                        st.progress(min(score, 1.0))
                    with col_r:
                        st.markdown(f"{bar_color} **{display_name}**: {score:.1%}")

                if result["active_labels"]:
                    st.warning(f"⚠️ Triggered: {', '.join(LABEL_DISPLAY.get(l, l) for l in result['active_labels'])}")
                else:
                    st.success("✅ No toxic categories triggered.")

        elif analyze_btn:
            st.warning("Please enter some text to analyze.")

    # Quick examples
    st.divider()
    st.markdown("**Quick Test Examples:**")
    example_cols = st.columns(3)
    examples = [
        ("Clean text", "Thank you for sharing this wonderful article. I really appreciate the insights!"),
        ("Mildly toxic", "This is such a stupid idea, I can't believe anyone would think this is good."),
        ("Severely toxic", "You are the worst person alive and everyone hates you, go away forever!")
    ]
    for col, (label, example) in zip(example_cols, examples):
        with col:
            if st.button(f"📝 {label}", use_container_width=True):
                st.session_state.toxic_input = example
                st.rerun()

# ── Tab 3: Model Info ───────────────────────────────────────────
with tab_info:
    st.subheader("📖 Model & Architecture Details")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🛡️ Toxicity Detection Model")
        st.markdown("""
        | Property | Value |
        |----------|-------|
        | **Model** | `unitary/toxic-bert` |
        | **Base** | BERT (bert-base-uncased) |
        | **Task** | Multi-label Classification |
        | **Training Data** | Jigsaw Toxic Comment Dataset |
        | **Labels** | 6 toxicity categories |
        | **Approach** | Fine-tuned BERT with sigmoid heads |
        """)

        st.markdown("""
        **How it works:**
        1. Text is tokenized using BERT's WordPiece tokenizer
        2. Tokens pass through 12 transformer encoder layers
        3. The `[CLS]` token representation is fed to 6 sigmoid heads
        4. Each head outputs a probability (0-1) for its toxicity category
        5. Labels above the threshold are flagged as active
        """)

    with col2:
        st.markdown("### 🔍 RAG Document Q&A Pipeline")
        st.markdown("""
        | Property | Value |
        |----------|-------|
        | **Embeddings** | `all-MiniLM-L6-v2` |
        | **Dimensions** | 384 |
        | **Vector Store** | FAISS (IndexFlatIP) |
        | **Chunking** | 400 words, 60 word overlap |
        | **Retrieval** | Top-5 cosine similarity |
        | **Answer Gen** | Extractive synthesis |
        """)

        st.markdown("""
        **RAG Pipeline Steps:**
        1. **Upload**: Document text is extracted (PDF/DOCX/TXT/CSV)
        2. **Chunk**: Text is split into overlapping chunks
        3. **Embed**: Each chunk is encoded to a 384-dim vector
        4. **Index**: Vectors are stored in a FAISS index
        5. **Query**: User question is embedded and matched via cosine similarity
        6. **Answer**: Top chunks are synthesized into a grounded answer
        """)

    st.divider()
    st.markdown("### 🏗️ Architecture Diagram")
    st.code("""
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
    """, language=None)
