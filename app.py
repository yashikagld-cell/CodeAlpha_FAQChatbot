
import streamlit as st
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Campus FAQ Assistant",
    page_icon="🎓",
    layout="centered"
)

# FAQ knowledge base
faqs = [
    {
        "question": "What courses are offered?",
        "keywords": "courses programs degrees bca bba btech",
        "answer": "Our college offers undergraduate and postgraduate programs. Contact the admission office for the latest course list."
    },
    {
        "question": "How can I apply for admission?",
        "keywords": "admission apply application registration enrollment",
        "answer": "You can apply through the college admission portal. Fill out the application form and submit the required documents."
    },
    {
        "question": "What is the fee payment process?",
        "keywords": "fees payment pay fee online charges",
        "answer": "Fees can generally be paid through the official student portal using the available online payment options."
    },
    {
        "question": "How do I check my exam schedule?",
        "keywords": "exam timetable date sheet schedule test paper",
        "answer": "Check the examination section of the official college website or student portal for the latest exam timetable."
    },
    {
        "question": "What are the library timings?",
        "keywords": "library books reading hours timing open",
        "answer": "Library timings are announced by the college. Please check the library notice board for current timings."
    },
    {
        "question": "How can I get a scholarship?",
        "keywords": "scholarship financial aid support government",
        "answer": "Students can check eligibility and application details through the college scholarship department and relevant government portals."
    },
    {
        "question": "How can I contact the placement cell?",
        "keywords": "placement jobs internship career company training",
        "answer": "Contact the college Training and Placement Cell for information about internships, recruitment drives and placement support."
    },
    {
        "question": "How do I get an attendance report?",
        "keywords": "attendance present absent percentage report",
        "answer": "Attendance details are generally available through the student portal or the respective department."
    },
    {
        "question": "How can I get a bonafide certificate?",
        "keywords": "certificate bonafide document proof request",
        "answer": "Submit a certificate request to your college administration office. Follow their document submission procedure."
    },
    {
        "question": "Where can I find college notices?",
        "keywords": "notice announcements updates circular information",
        "answer": "You can find official notices on the college website, student portal and department notice boards."
    }
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.strip()

questions = [
    clean_text(faq["question"] + " " + faq["keywords"])
    for faq in faqs
]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)

def get_answer(user_question):
    cleaned = clean_text(user_question)
    user_vector = vectorizer.transform([cleaned])

    scores = cosine_similarity(user_vector, faq_vectors)[0]
    best_match = scores.argmax()

    if scores[best_match] < 0.12:
        return (
            "I'm sorry, I couldn't find an answer to that question. "
            "Please try asking about admissions, fees, exams, library, "
            "scholarships, placements or certificates."
        )

    return faqs[best_match]["answer"]


# Interface
st.title("🎓 Campus FAQ Assistant")
st.write("Your smart assistant for common college-related questions.")
st.caption("Powered by Natural Language Processing (TF-IDF and Cosine Similarity)")

st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 I'm your Campus FAQ Assistant. Ask me anything about college admissions, fees, exams, placements and more."
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.write(user_input)

    answer = get_answer(user_input)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    with st.chat_message("assistant"):
        st.write(answer)

with st.sidebar:
    st.header("💡 Suggested Topics")
    st.write("Try asking about:")
    st.markdown("""
    - Admissions
    - Courses
    - Fee payment
    - Examination schedule
    - Library timings
    - Scholarships
    - Placements
    - Attendance
    - Certificates
    - College notices
    """)
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("CodeAlpha Internship Project | Task 2")

