# 🧠 DocuMind AI — RAG-Powered Document Q&A Chatbot

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.1.16-green?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-1.5%20Flash-orange?style=flat-square&logo=google)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-purple?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?style=flat-square&logo=streamlit)

> Upload any PDF. Ask anything. Get instant, accurate answers — powered by Retrieval-Augmented Generation (RAG).

---

## 🚀 Live Demo

> 🔗 [Click here to try it live](https://your-app-name.streamlit.app) *(Deploy on Streamlit Cloud — free)*

---

## 📸 Screenshots

<!-- Add your screenshots here after deployment -->
> *Coming soon — add screenshots of your running app here*

---

## 🧩 How It Works (RAG Architecture)

```
PDF Upload → Text Extraction → Chunking → Vector Embeddings (Gemini)
                                                    ↓
User Question → Semantic Search → Top-K Chunks → Gemini LLM → Answer
```

1. **Extract** — PyPDF2 reads text from uploaded PDFs
2. **Chunk** — LangChain splits text into 1000-character overlapping chunks
3. **Embed** — Gemini Embeddings convert chunks into vectors
4. **Index** — FAISS stores vectors for fast similarity search
5. **Retrieve** — Top 4 most relevant chunks fetched per query
6. **Generate** — Gemini 1.5 Flash generates accurate answers from context

---

## ✨ Features

- 📄 **Multi-PDF Support** — Upload and query multiple documents at once
- 🔍 **Semantic Search** — Finds relevant content using vector similarity, not just keywords
- 🧠 **Gemini 1.5 Flash** — Fast, accurate, free-tier Google LLM
- 💬 **Chat History** — Maintains conversation context within session
- 📊 **Index Stats** — Shows pages, chunks, and files processed
- 🎨 **Beautiful UI** — Dark theme with smooth animations

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| LLM | Google Gemini 1.5 Flash |
| Embeddings | Google Gemini Embedding-001 |
| Vector Store | FAISS (Facebook AI) |
| Orchestration | LangChain |
| PDF Parsing | PyPDF2 |

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/sriharshavardhan14/documind-ai.git
cd documind-ai
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API Key
```bash
cp .env.example .env
# Open .env and add your Gemini API key
```

Get your **free** Gemini API key at: [aistudio.google.com](https://aistudio.google.com)

### 5. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🌐 Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Add `GOOGLE_API_KEY` in Streamlit Secrets
5. Deploy! ✅

---

## 📁 Project Structure

```
documind-ai/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variables template
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation
```

---

## 💡 Use Cases

- 📚 Study from textbooks — ask questions instead of reading everything
- 📋 Analyze contracts — find specific clauses instantly
- 🔬 Research papers — extract key findings quickly
- 📊 Business reports — query data without reading 100 pages

---

## 🙋 Author

**Kilari Sri Harshavardhan**
- 🎓 B.Tech AI & ML — Kalasalingam University
- 💼 [LinkedIn](https://www.linkedin.com/in/sriharshavardhan14)
- 🐙 [GitHub](https://github.com/sriharshavardhan14)
- 📧 harshavardhankilari14@gmail.com

---

## 📄 License

MIT License — free to use and modify.

---

⭐ **If this project helped you, please give it a star!**
