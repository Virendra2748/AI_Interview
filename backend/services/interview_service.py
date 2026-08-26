"""
Interview Service
-----------------
Generates contextual interview questions and evaluates candidate answers
using keyword analysis + sentence similarity scoring.
"""

import json
import random
import re
from typing import Dict, List

from sentence_transformers import SentenceTransformer, util

# ---------------------------------------------------------------------------
# Question banks — HR and Technical, keyed by role keyword
# ---------------------------------------------------------------------------
HR_QUESTIONS = [
    "Tell me about yourself and your career journey so far.",
    "What are your greatest strengths and how have they helped you professionally?",
    "Describe a challenging situation you faced at work and how you resolved it.",
    "Where do you see yourself in the next five years?",
    "Why are you interested in this role and our company?",
    "How do you handle tight deadlines and working under pressure?",
    "Describe a time you worked effectively in a team.",
    "What is your biggest professional achievement?",
    "How do you handle constructive criticism?",
    "What motivates you in your work?",
    "Describe a situation where you showed leadership.",
    "How do you prioritise tasks when managing multiple projects?",
]

TECHNICAL_QUESTIONS: Dict[str, List[str]] = {
    "software engineer": [
        "Explain the difference between a stack and a queue.",
        "What is the time complexity of quicksort and when would you avoid it?",
        "How would you design a URL shortener system?",
        "What is the difference between REST and GraphQL?",
        "Explain the SOLID principles with examples.",
        "What are design patterns and give three examples?",
        "How does garbage collection work in Java or Python?",
        "Describe the CAP theorem and its implications.",
        "What is a deadlock and how do you prevent it?",
        "Explain the difference between synchronous and asynchronous programming.",
    ],
    "data scientist": [
        "Explain the bias-variance trade-off.",
        "How would you handle a highly imbalanced dataset?",
        "What is regularisation and why is it used?",
        "Describe the steps in a complete ML pipeline.",
        "What is the difference between bagging and boosting?",
        "How do you evaluate a classification model beyond accuracy?",
        "Explain what cross-validation is and why it is important.",
        "What is gradient descent and how does learning rate affect it?",
        "Describe how you would approach a feature engineering problem.",
        "What is the difference between a generative and discriminative model?",
    ],
    "frontend developer": [
        "Explain the virtual DOM and how React uses it.",
        "What is the difference between `==` and `===` in JavaScript?",
        "How does CSS specificity work?",
        "What are React hooks and why were they introduced?",
        "Explain the concept of closures in JavaScript.",
        "What is a promise and how does async/await work?",
        "How would you optimise the performance of a React application?",
        "What is the difference between server-side and client-side rendering?",
        "Explain CSS flexbox vs grid.",
        "How do you ensure web accessibility in your applications?",
    ],
    "backend developer": [
        "What is the difference between SQL and NoSQL databases?",
        "Explain database indexing and when to use it.",
        "What is a microservices architecture and its trade-offs?",
        "How does JWT authentication work?",
        "What is an API rate limiter and how would you implement one?",
        "Describe the difference between horizontal and vertical scaling.",
        "What is a message queue and when would you use one?",
        "Explain the concept of database transactions and ACID properties.",
        "How would you secure a REST API?",
        "What is connection pooling?",
    ],
    "devops engineer": [
        "What is the difference between Docker and a virtual machine?",
        "Explain what Kubernetes does and its core components.",
        "What is Infrastructure as Code and why is it important?",
        "Describe a CI/CD pipeline you have built.",
        "What is blue-green deployment?",
        "How do you monitor a production application?",
        "What is the difference between horizontal and vertical pod autoscaling?",
        "Explain what a service mesh is.",
        "How would you handle secrets management in Kubernetes?",
        "What is the purpose of a load balancer?",
    ],
    "default": [
        "Describe your approach to problem solving.",
        "What tools and technologies do you use daily?",
        "How do you stay up to date with new developments in your field?",
        "Describe a project you are most proud of.",
        "What is your experience with version control?",
        "How do you ensure code quality in your work?",
        "Describe a time you had to learn a new technology quickly.",
        "How do you approach debugging a complex issue?",
        "What do you consider best practices in your domain?",
        "How do you collaborate with cross-functional teams?",
    ],
}

# Ideal answer keywords — used for scoring
IDEAL_ANSWER_KEYWORDS = {
    "bias-variance": ["bias", "variance", "overfitting", "underfitting", "trade-off", "complexity"],
    "solid": ["single responsibility", "open closed", "liskov", "interface segregation", "dependency"],
    "rest": ["stateless", "http", "endpoint", "resource", "json", "crud"],
    "docker": ["container", "image", "dockerfile", "isolation", "lightweight", "virtual machine"],
    "sql nosql": ["relational", "schema", "acid", "scalability", "flexible", "document"],
}

from functools import lru_cache

@lru_cache(maxsize=1)
def _load_sentence_transformer():
    return SentenceTransformer("all-MiniLM-L6-v2")


def _get_model() -> SentenceTransformer:
    return _load_sentence_transformer()


def generate_questions(job_role: str, num_hr: int = 4, num_tech: int = 6) -> List[Dict]:
    """
    Generate a mixed set of HR and Technical questions for a given role.
    Returns list of {type, question} dicts.
    """
    role_key = job_role.lower().strip()

    # Find best matching tech question bank
    tech_bank = TECHNICAL_QUESTIONS.get(role_key)
    if not tech_bank:
        for key in TECHNICAL_QUESTIONS:
            if key in role_key or role_key in key:
                tech_bank = TECHNICAL_QUESTIONS[key]
                break
    if not tech_bank:
        tech_bank = TECHNICAL_QUESTIONS["default"]

    hr_sample = random.sample(HR_QUESTIONS, min(num_hr, len(HR_QUESTIONS)))
    tech_sample = random.sample(tech_bank, min(num_tech, len(tech_bank)))

    questions = []
    for q in hr_sample:
        questions.append({"type": "HR", "question": q})
    for q in tech_sample:
        questions.append({"type": "Technical", "question": q})

    random.shuffle(questions)
    return questions


# ---------------------------------------------------------------------------
# Answer evaluation logic
# ---------------------------------------------------------------------------

FEEDBACK_TEMPLATES = {
    "excellent": [
        "Excellent answer! You demonstrated strong understanding of the topic.",
        "Outstanding response — comprehensive and well-structured.",
        "Great job! Your answer covers all the key points effectively.",
    ],
    "good": [
        "Good answer. A few more specific examples would strengthen it further.",
        "Solid response. Consider elaborating on the technical details.",
        "Well done. Adding real-world context would make this even better.",
    ],
    "average": [
        "Decent attempt. Try to be more specific and structured in your response.",
        "Average response. Expand on your reasoning with concrete examples.",
        "Some key points are missing. Study this topic more deeply.",
    ],
    "poor": [
        "The answer needs significant improvement. Focus on core concepts.",
        "Too brief or off-topic. Research this area and practice your response.",
        "Try again with a clearer, more structured answer.",
    ],
}

SUGGESTION_TEMPLATES = {
    "excellent": ["Keep practising to maintain this high level.", "Consider mentioning edge cases for bonus impact."],
    "good": ["Add one or two concrete examples from your experience.", "Structure your answer using the STAR method."],
    "average": [
        "Study the core concepts of this topic.",
        "Use the STAR method: Situation, Task, Action, Result.",
        "Try to give specific examples rather than general statements.",
    ],
    "poor": [
        "Review the fundamentals of this topic before the interview.",
        "Practice aloud to improve fluency and confidence.",
        "Try writing out a model answer and memorising key points.",
    ],
}


def evaluate_answer(question: str, answer: str) -> Dict:
    """
    Score a candidate answer using:
    1. Length heuristic (too short penalised)
    2. Semantic similarity to the question (relevance)
    3. Keyword presence for technical topics

    Returns: {score, feedback, suggestions}
    """
    score = 0.0

    # --- 1. Length scoring (max 30 pts) ---
    word_count = len(answer.split())
    if word_count >= 80:
        length_score = 30
    elif word_count >= 50:
        length_score = 22
    elif word_count >= 25:
        length_score = 14
    elif word_count >= 10:
        length_score = 6
    else:
        length_score = 0
    score += length_score

    # --- 2. Semantic relevance (max 50 pts) ---
    model = _get_model()
    q_emb = model.encode(question, convert_to_tensor=True)
    a_emb = model.encode(answer, convert_to_tensor=True)
    similarity = float(util.cos_sim(q_emb, a_emb))
    relevance_score = round(similarity * 50, 2)
    score += relevance_score

    # --- 3. Keyword bonus (max 20 pts) ---
    answer_lower = answer.lower()
    keyword_score = 0.0
    for topic, keywords in IDEAL_ANSWER_KEYWORDS.items():
        if any(kw in question.lower() for kw in topic.split()):
            matches = sum(1 for kw in keywords if kw in answer_lower)
            keyword_score = min(20, matches * (20 / len(keywords)))
            break
    else:
        # Generic keyword bonus for structured answers
        structure_keywords = ["because", "for example", "such as", "firstly",
                              "in addition", "therefore", "however", "result"]
        matches = sum(1 for kw in structure_keywords if kw in answer_lower)
        keyword_score = min(20, matches * 4)
    score += keyword_score

    score = round(min(score, 100), 1)

    # --- Map score to qualitative tier ---
    if score >= 80:
        tier = "excellent"
    elif score >= 60:
        tier = "good"
    elif score >= 35:
        tier = "average"
    else:
        tier = "poor"

    feedback = random.choice(FEEDBACK_TEMPLATES[tier])
    suggestions = SUGGESTION_TEMPLATES[tier]

    return {
        "score": score,
        "feedback": feedback,
        "suggestions": suggestions,
        "breakdown": {
            "length_score": length_score,
            "relevance_score": round(relevance_score, 1),
            "keyword_score": round(keyword_score, 1),
        },
    }
