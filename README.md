# AI Interview Coach 🎯

AI Interview Coach is an intelligent, full-stack placement preparation platform that empowers job seekers and students to ace their interviews. It combines Natural Language Processing (NLP), Sentence Transformers, Speech Recognition, and Machine Learning to deliver automated resume analysis, role-based skill gap detection, dynamic mock interviews, speech fluency analysis, and comprehensive performance scoring.

---

## 🌟 Features

* **Resume Upload & Text Extraction**: Accepts PDF resumes and parses raw content cleanly using `PyPDF2`.
* **NLP-Based Skill Extraction**: Uses `spaCy` lemmatization and pattern matching against a broad technical and soft-skill database.
* **Skill Gap Analysis & TF-IDF Matching**: Compares candidate skills against role requirements using TF-IDF and vector similarities to identify missing competencies.
* **Personalized Mock Interview Engine**: Generates balanced technical and HR questions tailored specifically to the target job role.
* **Voice-Based Mock Interview**: Transcribes audio answers directly using OpenAI's **Whisper** speech-to-text model.
* **Semantic Answer Evaluation**: Evaluates candidate answers using **Sentence Transformers** (`all-MiniLM-L6-v2`) and **Cosine Similarity** for semantic relevance scoring.
* **Speech & Confidence Analysis**: Detects filler words ("um", "uh", "like"), computes vocabulary richness (type-token ratio), and estimates speech confidence.
* **Multi-Metric Interview Scoring**: Provides granular breakdowns for length, relevance, keyword alignment, and communication style.
* **Final Performance Analytics Report**: Displays interactive charts, radar graphs, and detailed feedback summaries built with Streamlit and Plotly.

---

## 🛠️ Technology Stack

* **Language**: Python 3.10+
* **Frontend UI**: Streamlit, Plotly Express
* **Backend API**: FastAPI, Uvicorn, Pydantic
* **NLP & Text Processing**: spaCy, PyPDF2, Re (Regex)
* **Machine Learning & Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`), Scikit-Learn (TF-IDF, Cosine Similarity)
* **Speech Recognition**: OpenAI Whisper
* **Database**: SQLite3
* **Data Processing**: Pandas, NumPy

---

## 🏗️ System Architecture

```text
Streamlit Frontend
       │
       ▼
  FastAPI Backend (REST API / Async Lifespan)
       │
       ├──► Resume Processing Engine (PyPDF2 → spaCy NLP → Skill DB)
       │
       ├──► Skill Gap Analyzer (TF-IDF & Cosine Similarity vs Role Benchmarks)
       │
       ├──► Interview Engine (Dynamic HR + Technical Question Generator)
       │
       ├──► Speech Processor (Whisper Speech-to-Text → Filler Word & Pacing Analysis)
       │
       └──► Semantic Evaluator (Sentence Transformers → Cosine Similarity → Scoring Matrix)
       │
       ▼
Final Interactive Analytics & Performance Report
```

---

## 🔄 How It Works

1. **Upload Resume**: The user uploads their PDF resume via the Streamlit interface.
2. **Extract Resume Text & Skills**: The backend parses the PDF text and uses spaCy to extract technical and soft skills.
3. **Select Target Role**: The candidate chooses a target job profile (e.g., Software Engineer, Data Scientist, DevOps Engineer).
4. **Skill Gap Detection**: The system calculates a match score (%) and highlights missing skills required for the target role.
5. **Generate Custom Questions**: The interview engine constructs a customized interview session with HR and technical questions.
6. **Voice/Text Answer Submission**: Candidates respond to questions via microphone audio or text input.
7. **Speech Recognition**: Whisper transcribes voice recordings to text.
8. **Semantic & Speech Evaluation**: Sentence Transformers measure semantic similarity between question and answer, while speech algorithms analyze filler word frequency and pacing.
9. **Final Performance Report**: The application generates an overall interview score, radar charts, and actionable improvement recommendations.

---

## 🧠 ML / NLP Technical Explanation

| Component | Technology | Purpose & Mechanism |
| :--- | :--- | :--- |
| **Skill Extraction** | `spaCy` | Performs tokenization, lemmatization, and lower-case normalization to extract canonical skills from un-structured resume text. |
| **Skill Gap Matching** | `TF-IDF & Cosine Similarity` | Vectorizes candidate skill profiles and role requirement matrices to compute similarity vectors and identify missing domain skills. |
| **Semantic Relevance** | `Sentence Transformers` | Uses pre-trained `all-MiniLM-L6-v2` dense embeddings to map interview questions and candidate answers into 384-dimensional vector space. |
| **Answer Scoring** | `Cosine Similarity` | Measures the cosine of the angle between question and answer embeddings to score semantic relevance independent of exact word matching. |
| **Speech-to-Text** | `OpenAI Whisper` | End-to-end neural speech recognition model that transcribes candidate voice recordings into clean text with high accuracy. |

---

## 📊 Scoring Methodology

The platform calculates a composite evaluation score based on five key metrics:

* **Resume Score**: Evaluates resume structure, skill diversity, and length completeness.
* **Skill Match Score**: Percentage of target role required skills matched by candidate skills.
* **Interview Answer Score**: Calculated via semantic relevance (50 pts max), length heuristics (30 pts max), and structured keyword bonuses (20 pts max).
* **Estimated Confidence Score**: An estimated fluency score (0–100) based on filler word density penalty (lower rate = higher score), vocabulary richness (type-token ratio), and sentence length consistency. *(Note: This is a speech fluency metric, not psychological emotion detection).*
* **Communication Score**: Measures pacing variability, sentence structure clarity, and articulation.
* **Overall Score**: Weighted aggregation of skill match score, interview answer quality, and speech metrics.

---

## 💻 Installation & Setup

### Prerequisites
* Python 3.10 or higher
* Git

### Step-by-Step Installation (Windows)

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/ai-interview-coach.git
cd ai-interview-coach

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
.\venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

The application runs locally without mandatory external API keys. However, environment configuration can be customized via `.env`.

Copy `.env.example` to create your `.env` file:
```powershell
cp .env.example .env
```

`.env.example` contents:
```ini
PORT=8000
HOST=127.0.0.1
DEBUG=True
WHISPER_MODEL=base
SPACY_MODEL=en_core_web_sm
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2
```

---

## 🚀 Running the Application

### 1. Start FastAPI Backend
```powershell
uvicorn backend.main:app --reload
```
The FastAPI backend server will start at `http://127.0.0.1:8000`.

### 2. Start Streamlit Frontend
In a separate terminal (with virtual environment activated):
```powershell
streamlit run frontend/app.py
```
The Streamlit frontend will automatically open in your default browser at `http://localhost:8501`.

---

## 📖 API Documentation

FastAPI provides automatically generated interactive API documentation:
* **Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **ReDoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Key Endpoints
* `GET /`: API status check.
* `GET /health`: Health status.
* `POST /api/resume/analyze`: PDF resume upload & skill extraction.
* `POST /api/skill-gap/analyze`: Compare candidate skills against target job role.
* `GET /api/skill-gap/roles/{job_role}`: Retrieve required skills for a role.
* `POST /api/interview/generate-questions`: Generate custom interview questions.
* `POST /api/interview/evaluate-answer`: Score candidate's answer with semantic feedback.
* `POST /api/speech/analyze`: Audio transcription & filler word analysis.

---

## 📁 Project Structure

```text
ai-interview-coach/
├── backend/
│   ├── models/
│   │   ├── database.py       # SQLite database connection and table schema init
│   │   └── schemas.py        # Pydantic request & response schemas
│   ├── services/
│   │   ├── interview_service.py  # Question bank & semantic evaluation logic
│   │   ├── resume_service.py     # PDF parsing & spaCy skill extraction
│   │   ├── skill_gap_service.py  # Skill gap detection & sentence similarity
│   │   └── speech_service.py     # Whisper transcription & filler word analysis
│   ├── utils/
│   │   └── helpers.py        # Safe JSON loading & pagination helpers
│   ├── __init__.py
│   └── main.py               # FastAPI app entry point & CORS routing
├── database/
│   └── db.sqlite3            # SQLite database file (ignored in git)
├── frontend/
│   └── app.py                # Streamlit UI & interactive analytics dashboard
├── .streamlit/
│   └── config.toml           # Streamlit theme & UI styling options
├── .env.example              # Environment variables template
├── .gitignore                # Git exclusion rules
├── README.md                 # Project documentation
└── requirements.txt          # Python package dependencies
```

---

## 🔮 Future Improvements

* **Expanded Job Role Repository**: Support for specialized fields (Cybersecurity, Cloud Architect, Product Design).
* **LLM Integration**: Incorporate optional LLM backends (OpenAI GPT-4 / Google Gemini) for highly dynamic follow-up questions.
* **Advanced Speech Analytics**: Add acoustic pitch, speech pace (words per minute), and pause detection.
* **User Authentication & Saved History**: Multi-user authentication with saved preparation progress over time.
* **Cloud Deployment**: Containerization via Docker for seamless deployment on AWS/GCP or Streamlit Cloud.
