import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

st.set_page_config(page_title="DocuMind AI", page_icon="D", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }
[data-testid="stAppViewContainer"] { background: #050508; color: #e2e8f0; }
[data-testid="stHeader"] { background: #050508 !important; }
[data-testid="stToolbar"] { background: #050508 !important; }
header { background: #050508 !important; }
.stApp { background: #050508 !important; }
[data-testid="stMain"] { background: #050508 !important; }
[data-testid="stMainBlockContainer"] { background: #050508 !important; padding-top: 0 !important; }
[data-testid="stSidebar"] { background: #08080e !important; border-right: 0.5px solid #1a1a2e; }
[data-testid="stSidebar"] > div { padding-top: 1rem; }
.logo-wrap { display: flex; align-items: center; gap: 10px; padding: 0 1rem 1rem; border-bottom: 0.5px solid #1a1a2e; margin-bottom: 1rem; }
.logo-icon { width: 32px; height: 32px; background: #050508; border-radius: 8px; display: flex; align-items: center; justify-content: center; border: 0.5px solid #2d2d4e; }
.logo-text { font-family: 'Space Grotesk', sans-serif; font-size: 15px; font-weight: 600; color: #e2e8f0; }
.logo-sub { font-size: 10px; color: #4a5568; letter-spacing: 0.08em; }
.section-label { font-size: 10px; color: #4a5568; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 8px; padding: 0 1rem; }
.stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; padding: 0 1rem; }
.stat-box { background: #0f0f1a; border: 0.5px solid #1a1a2e; border-radius: 8px; padding: 8px; text-align: center; }
.stat-num { font-family: 'Space Grotesk', sans-serif; font-size: 16px; font-weight: 600; color: #6366f1; }
.stat-lbl { font-size: 9px; color: #4a5568; text-transform: uppercase; letter-spacing: 0.08em; }
.main-header { padding: 1.5rem 2rem 1rem; border-bottom: 0.5px solid #1a1a2e; display: flex; align-items: center; gap: 12px; }
.main-title { font-family: 'Space Grotesk', sans-serif; font-size: 18px; font-weight: 600; color: #e2e8f0; margin: 0; }
.main-sub { font-size: 12px; color: #4a5568; margin: 0; }
.status-badge { background: #0d1f1a; border: 0.5px solid #1d9e75; border-radius: 20px; padding: 3px 10px; font-size: 10px; color: #1d9e75; margin-left: auto; }
.chat-area { padding: 1.5rem 2rem; display: flex; flex-direction: column; gap: 16px; }
.msg-user { display: flex; justify-content: flex-end; margin: 6px 0; }
.bubble-user { background: #6366f1; border-radius: 16px 16px 3px 16px; padding: 10px 16px; max-width: 70%; font-size: 13px; color: white; line-height: 1.6; }
.msg-ai { display: flex; gap: 10px; align-items: flex-start; margin: 6px 0; }
.ai-icon { width: 28px; height: 28px; background: #0f0f1a; border: 0.5px solid #2d2d4e; border-radius: 8px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; font-size: 11px; color: #6366f1; font-weight: 600; }
.bubble-ai { background: #0d1117; border: 0.5px solid #1a1a2e; border-radius: 3px 16px 16px 16px; padding: 10px 16px; max-width: 80%; font-size: 13px; color: #94a3b8; line-height: 1.7; }
.welcome-area { padding: 3rem 2rem; text-align: center; }
.welcome-title { font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 700; color: #e2e8f0; margin-bottom: 8px; }
.welcome-sub { font-size: 14px; color: #4a5568; margin-bottom: 2rem; }
.feature-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; max-width: 500px; margin: 0 auto; }
.feature-card { background: #0d1117; border: 0.5px solid #1a1a2e; border-radius: 12px; padding: 16px; text-align: center; }
.feature-label { font-size: 11px; font-weight: 600; color: #6366f1; margin-bottom: 6px; letter-spacing: 0.05em; }
.feature-title { font-size: 12px; font-weight: 500; color: #94a3b8; margin-bottom: 4px; }
.feature-desc { font-size: 11px; color: #4a5568; }
.content-box { background: #0d1117; border: 0.5px solid #1a1a2e; border-radius: 12px; padding: 1.5rem; margin: 1rem 2rem; color: #94a3b8; font-size: 13px; line-height: 1.8; }
.content-title { font-family: 'Space Grotesk', sans-serif; font-size: 15px; font-weight: 600; color: #e2e8f0; margin-bottom: 1rem; }
.loading-msg { color: #6366f1; font-size: 13px; font-style: italic; padding: 0 1rem; }
.stTextInput > div > div > input { background: #0d1117 !important; border: none !important; color: #e2e8f0 !important; font-size: 13px !important; }
.stTextInput > div > div { background: transparent !important; }
.stTextInput > div { background: transparent !important; }
.stButton > button { background: #6366f1 !important; color: white !important; border: none !important; border-radius: 8px !important; font-size: 12px !important; font-weight: 500 !important; }
.stButton > button:hover { background: #4f46e5 !important; }
div[data-testid="stFileUploader"] { background: #0f0f1a !important; border: 0.5px dashed #2d2d4e !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] label { color: #4a5568 !important; }
div[data-testid="stFileUploader"] button { background: #1a1a2e !important; color: #6366f1 !important; border: 0.5px solid #6366f1 !important; }
div[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
section[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
div[data-testid="stFileUploader"] { background: #0f0f1a !important; border: 0.5px dashed #2d2d4e !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] label { color: #4a5568 !important; }
div[data-testid="stFileUploader"] button { background: #1a1a2e !important; color: #6366f1 !important; border: 0.5px solid #6366f1 !important; }
div[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
section[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
div[data-testid="stFileUploader"] { background: #0f0f1a !important; border: 0.5px dashed #2d2d4e !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] label { color: #4a5568 !important; }
div[data-testid="stFileUploader"] button { background: #1a1a2e !important; color: #6366f1 !important; border: 0.5px solid #6366f1 !important; }
div[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
section[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
div[data-testid="stFileUploader"] { background: #0f0f1a !important; border: 0.5px dashed #2d2d4e !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] label { color: #4a5568 !important; }
div[data-testid="stFileUploader"] button { background: #1a1a2e !important; color: #6366f1 !important; border: 0.5px solid #6366f1 !important; }
div[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
section[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
div[data-testid="stFileUploader"] { background: #0f0f1a !important; border: 0.5px dashed #2d2d4e !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] label { color: #4a5568 !important; }
div[data-testid="stFileUploader"] button { background: #1a1a2e !important; color: #6366f1 !important; border: 0.5px solid #6366f1 !important; }
div[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
section[data-testid="stFileUploaderDropzone"] { background: #0f0f1a !important; }
</style>
""", unsafe_allow_html=True)

LOGO_SVG = (
    '<svg width="28" height="28" viewBox="0 0 28 28" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="28" height="28" rx="7" fill="#050508"/>'
    '<circle cx="11" cy="14" r="6" fill="none" stroke="#6366f1" stroke-width="1.5"/>'
    '<circle cx="17" cy="14" r="6" fill="none" stroke="#22d3ee" stroke-width="1.5"/>'
    '</svg>'
)

LOADING_MESSAGES = [
    "Reading your document...",
    "Finding key insights...",
    "Building knowledge base...",
    "Almost ready..."
]


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text


def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_text(text)


def get_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vs = FAISS.from_texts(chunks, embedding=embeddings)
    vs.save_local("faiss_index")


def get_model(api_key):
    return ChatGroq(model="llama-3.1-8b-instant", api_key=api_key)


def generate_summary(text, api_key):
    model = get_model(api_key)
    prompt = (
        "You are a smart document summarizer. "
        "Provide a clear concise summary in 5-7 bullet points. "
        "Each bullet should highlight a key idea.\n\n"
        "Document:\n" + text[:4000] + "\n\nSummary:"
    )
    response = model.invoke([HumanMessage(content=prompt)])
    return response.content


def generate_quiz(text, api_key, difficulty="Medium"):
    model = get_model(api_key)
    prompt = (
        "You are a quiz generator. Generate 5 " + difficulty + " multiple choice questions.\n"
        "Format each question like this:\n"
        "Q1. Question here\n"
        "A. Option one\n"
        "B. Option two\n"
        "C. Option three\n"
        "D. Option four\n"
        "Answer: correct letter\n\n"
        "Document:\n" + text[:4000] + "\n\nQuiz:"
    )
    response = model.invoke([HumanMessage(content=prompt)])
    return response.content


def answer_question(question, api_key):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = db.similarity_search(question, k=4)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = (
        "You are DocuMind, an intelligent document assistant.\n"
        "Answer using ONLY the context below. Be clear and concise.\n"
        "If not found say: I could not find that in the uploaded documents.\n\n"
        "Context:\n" + context + "\n\n"
        "Question: " + question + "\n\nAnswer:"
    )
    model = get_model(api_key)
    response = model.invoke([HumanMessage(content=prompt)])
    return response.content


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {"pages": 0, "chunks": 0, "files": 0}
if "raw_text" not in st.session_state:
    st.session_state.raw_text = ""
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "quiz" not in st.session_state:
    st.session_state.quiz = ""
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "chat"
if "file_name" not in st.session_state:
    st.session_state.file_name = "document.pdf"
if "difficulty" not in st.session_state:
    st.session_state.difficulty = "Medium"


with st.sidebar:
    st.markdown(
        "<div class='logo-wrap'>"
        "<div class='logo-icon'>" + LOGO_SVG + "</div>"
        "<div><div class='logo-text'>DocuMind AI</div>"
        "<div class='logo-sub'>POWERED BY LLAMA 3</div></div>"
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown("<div class='section-label'>API KEY</div>", unsafe_allow_html=True)
    api_key = st.text_input("apikey", type="password", placeholder="gsk_...", label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>DOCUMENT</div>", unsafe_allow_html=True)
    pdf_docs = st.file_uploader("upload", accept_multiple_files=True, type=["pdf"], label_visibility="collapsed")

    if pdf_docs:
        st.markdown(
            "<p style='font-size:11px;color:#6366f1;padding:0 1rem;'>"
            + str(len(pdf_docs)) + " file(s) ready</p>",
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Process and Index", use_container_width=True):
        if not api_key:
            st.error("Enter your Groq API key!")
        elif not pdf_docs:
            st.error("Upload at least one PDF!")
        else:
            progress_text = st.empty()
            for msg in LOADING_MESSAGES:
                progress_text.markdown(
                    "<div class='loading-msg'>" + msg + "</div>",
                    unsafe_allow_html=True
                )
            try:
                raw_text = get_pdf_text(pdf_docs)
                chunks = get_text_chunks(raw_text)
                get_vector_store(chunks)
                total_pages = sum(len(PdfReader(p).pages) for p in pdf_docs)
                st.session_state.doc_stats = {
                    "pages": total_pages,
                    "chunks": len(chunks),
                    "files": len(pdf_docs)
                }
                st.session_state.docs_processed = True
                st.session_state.chat_history = []
                st.session_state.raw_text = raw_text
                st.session_state.summary = ""
                st.session_state.quiz = ""
                st.session_state.active_tab = "chat"
                st.session_state.file_name = pdf_docs[0].name if pdf_docs else "document.pdf"
                progress_text.empty()
                st.success("Indexed successfully!")
            except Exception as e:
                progress_text.empty()
                st.error("Error: " + str(e))

    if st.session_state.docs_processed:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            "<div class='stat-row'>"
            "<div class='stat-box'><div class='stat-num'>" + str(st.session_state.doc_stats['files']) + "</div><div class='stat-lbl'>files</div></div>"
            "<div class='stat-box'><div class='stat-num'>" + str(st.session_state.doc_stats['pages']) + "</div><div class='stat-lbl'>pages</div></div>"
            "<div class='stat-box'><div class='stat-num'>" + str(st.session_state.doc_stats['chunks']) + "</div><div class='stat-lbl'>chunks</div></div>"
            "</div>",
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='section-label'>AI TOOLS</div>", unsafe_allow_html=True)

        if st.button("Chat with Document", use_container_width=True):
            st.session_state.active_tab = "chat"
            st.rerun()
        if st.button("Generate Summary", use_container_width=True):
            st.session_state.active_tab = "summary"
            if not st.session_state.summary:
                with st.spinner("Summarizing..."):
                    st.session_state.summary = generate_summary(st.session_state.raw_text, api_key)
            st.rerun()

        difficulty = st.selectbox("difficulty", ["Easy", "Medium", "Hard"], index=1, label_visibility="collapsed")
        if st.button("Generate Quiz", use_container_width=True):
            st.session_state.active_tab = "quiz"
            st.session_state.difficulty = difficulty
            with st.spinner("Generating quiz..."):
                st.session_state.quiz = generate_quiz(st.session_state.raw_text, api_key, difficulty)
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:10px;color:#2d2d4e;text-align:center;padding:0 1rem;'>"
        "Built with LangChain - FAISS - Groq - LLaMA3</p>",
        unsafe_allow_html=True
    )


if not st.session_state.docs_processed:
    st.markdown(
        "<div class='welcome-area'>"
        "<div class='welcome-title'>DocuMind AI</div>"
        "<div class='welcome-sub'>Upload any PDF - Ask questions - Get instant answers</div>"
        "<div class='feature-grid'>"
        "<div class='feature-card'><div class='feature-label'>Q&amp;A</div>"
        "<div class='feature-title'>Smart Chat</div>"
        "<div class='feature-desc'>Ask anything about your document</div></div>"
        "<div class='feature-card'><div class='feature-label'>SUM</div>"
        "<div class='feature-title'>Auto Summary</div>"
        "<div class='feature-desc'>Get key points instantly</div></div>"
        "<div class='feature-card'><div class='feature-label'>QUIZ</div>"
        "<div class='feature-title'>Quiz Generator</div>"
        "<div class='feature-desc'>Easy, Medium or Hard</div></div>"
        "</div></div>",
        unsafe_allow_html=True
    )

else:
    tab_title = "Chat" if st.session_state.active_tab == "chat" else "Summary" if st.session_state.active_tab == "summary" else "Quiz"
    st.markdown(
        "<div class='main-header'>"
        "<div><div class='main-title'>" + tab_title + "</div>"
        "<div class='main-sub'>" + st.session_state.file_name + " - indexed</div></div>"
        "<div class='status-badge'>Ready</div>"
        "</div>",
        unsafe_allow_html=True
    )

    if st.session_state.active_tab == "summary":
        st.markdown(
            "<div class='content-box'>"
            "<div class='content-title'>Document Summary</div>"
            + st.session_state.summary.replace("\n", "<br>") +
            "</div>",
            unsafe_allow_html=True
        )

    elif st.session_state.active_tab == "quiz":
        st.markdown(
            "<div class='content-box'>"
            "<div class='content-title'>Quiz - " + st.session_state.difficulty + " Level</div>"
            + st.session_state.quiz.replace("\n", "<br>") +
            "</div>",
            unsafe_allow_html=True
        )

    else:
        st.markdown("<div class='chat-area'>", unsafe_allow_html=True)
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    "<div class='msg-user'><div class='bubble-user'>" + msg["content"] + "</div></div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    "<div class='msg-ai'>"
                    "<div class='ai-icon'>AI</div>"
                    "<div class='bubble-ai'>" + msg["content"] + "</div>"
                    "</div>",
                    unsafe_allow_html=True
                )
        st.markdown("</div>", unsafe_allow_html=True)

        col1, col2 = st.columns([6, 1])
        with col1:
            question = st.text_input(
                "question",
                placeholder="Ask anything about your document... press Enter to send",
                label_visibility="collapsed",
                key="q_input"
            )
        with col2:
            ask_btn = st.button("Ask")

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("What is this about?", use_container_width=True):
                question = "What is this document about?"
                ask_btn = True
        with col2:
            if st.button("Key findings?", use_container_width=True):
                question = "What are the key findings?"
                ask_btn = True
        with col3:
            if st.button("Summarize it", use_container_width=True):
                question = "Give me a brief summary of this document"
                ask_btn = True

        if (ask_btn or question) and question:
            if not api_key:
                st.error("Enter your Groq API key in the sidebar!")
            else:
                st.session_state.chat_history.append({"role": "user", "content": question})
                with st.spinner("Thinking..."):
                    try:
                        answer = answer_question(question, api_key)
                        st.session_state.chat_history.append({"role": "assistant", "content": answer})
                        st.rerun()
                    except Exception as e:
                        st.error("Error: " + str(e))