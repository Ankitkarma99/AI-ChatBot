import os
import re
import requests

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from duckduckgo_search import DDGS
from langchain.agents import AgentType, initialize_agent
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain_groq import ChatGroq

import data as kb_data
from graphs import graph_generator as make_charts
from mailsender import send_email as gmail_send, create_event as calendar_event
from voice import transcribe as speech_to_text, text_to_speech as synth_speech
from webscrap import ws as shopping_scraper


# ------------------------- CONFIG & LLM SETUP ------------------------- #

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHER_API_KEY = os.getenv("WETHER_API_KEY")  # env var name kept same on purpose

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
)

# ------------------------- RAG CHAIN (DOCUMENT QA) ------------------------- #

rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a focused assistant. Answer strictly using the given context.\n"
        "If the answer is not in the context, reply exactly with: \"I don't know\".\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    ),
)

if "rag_qa_chain" not in st.session_state:
    st.session_state["rag_qa_chain"] = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=kb_data.vector_store.as_retriever(),
        chain_type="stuff",
        chain_type_kwargs={"prompt": rag_prompt},
        return_source_documents=True,
    )


# ------------------------- TOOL IMPLEMENTATIONS ------------------------- #

def fetch_weather(city: str) -> str:
    """
    Get simple current weather info for a city.
    """
    url = f"https://api.weatherapi.com/v1/current.json?key={WEATHER_API_KEY}&q={city}"
    resp = requests.get(url)
    payload = resp.json()

    try:
        temp_c = payload["current"]["temp_c"]
        cond = payload["current"]["condition"]["text"]
        return f"Temperature in {city}: {temp_c}°C, {cond}"
    except Exception:
        return "Sorry, I could not fetch the weather right now."


def query_rag(query: str) -> str:
    """
    Ask the RAG chain. Result is trimmed a bit for safety.
    """
    result = st.session_state["rag_qa_chain"]({"query": query})
    answer = result.get("result", "")
    return answer[:200] if isinstance(answer, str) else "I don't know"


def web_search_qa(question: str) -> str:
    """
    Fallback simple web search using DuckDuckGo.
    """
    try:
        ddg = DDGS()
        results = ddg.text(question, max_results=2)
        if not results:
            return "No results found."

        lines = []
        for item in results:
            title = (item.get("title") or item.get("body") or "")[:100]
            url = (item.get("href") or "")[:80]
            snippet = (item.get("body") or "")[:100]
            lines.append(f"{title}\n{snippet}\n{url}")

        return "\n\n".join(lines)[:300]
    except Exception as exc:
        return f"Search error: {exc}"


def compress_text(text: str) -> str:
    """
    Summarize long text using the LLM.
    """
    return llm.predict(f"Summarize this text in simple language:\n\n{text}")


def handle_email_request(raw: str) -> str:
    """
    Parse a relaxed natural string into (to, subject, message) and send an email.
    Expected format:
        'to: a@b.com, subject: Hello, message: Body here'
    """
    try:
        to_match = re.search(r"to:\s*(.*?)(?=, subject:|$)", raw, flags=re.IGNORECASE)
        subject_match = re.search(
            r"subject:\s*(.*?)(?=, message:|$)", raw, flags=re.IGNORECASE
        )
        message_match = re.search(
            r"message:\s*(.*)", raw, flags=re.IGNORECASE | re.DOTALL
        )

        to_addr = to_match.group(1).strip() if to_match else None
        subject = subject_match.group(1).strip() if subject_match else None
        body = message_match.group(1).strip() if message_match else None

        if not (to_addr and subject and body):
            return "Error: Missing 'to', 'subject', or 'message'. Please check the format."

        return gmail_send(to_addr, subject, body)
    except Exception as exc:
        return f"Error parsing email input: {exc}"


def handle_meeting_request(raw: str) -> str:
    """
    Parse meeting string and create calendar event.
    Format:
        'title: x, description: y, start_time: yyyy-mm-ddTHH:MM:SS, duration: 45'
    """
    try:
        pieces = [p.strip() for p in raw.split(",")]

        title = pieces[0].split("title:")[1].strip()
        description = pieces[1].split("description:")[1].strip()
        start_time = pieces[2].split("start_time:")[1].strip()
        duration_str = pieces[3].split("duration:")[1].strip().replace("'", "")
        duration = int(duration_str)

        return calendar_event(title, description, start_time, duration)
    except Exception as exc:
        return f"Error parsing meeting input: {exc}"


# ------------------------- LANGCHAIN TOOLS ------------------------- #

weather_tool = Tool(
    name="WeatherFetcher",
    func=fetch_weather,
    description="Get current weather for any city. Input should be a city name.",
)

rag_tool = Tool(
    name="RAG_Tool",
    func=query_rag,
    description=(
        "Use this tool to answer questions from stored gardening documents. "
        "If it replies with 'I don't know', forward the same to the user."
    ),
)

qa_tool = Tool(
    name="QA_Tool",
    func=web_search_qa,
    description="Use web search for general questions when RAG_Tool cannot answer.",
)

summarizer_tool = Tool(
    name="SummarizationTool",
    func=compress_text,
    description="Shorten and simplify long text into clear bullet-like explanation.",
)

scraper_tool = Tool(
    name="WebScraperTool",
    func=shopping_scraper,
    description="Find product prices or purchase links from Google Shopping.",
)

email_tool = Tool(
    name="EmailSender",
    func=handle_email_request,
    description=(
        "Send an email. Input format: "
        "'to: <email>, subject: <subject>, message: <message>'."
    ),
)

meeting_tool = Tool(
    name="MeetingScheduler",
    func=handle_meeting_request,
    description=(
        "Schedule a meeting. Input format: "
        "'title: x, description: y, start_time: yyyy-mm-ddTHH:MM:SS, duration: 45'."
    ),
)

ALL_TOOLS = [
    weather_tool,
    rag_tool,
    qa_tool,
    summarizer_tool,
    scraper_tool,
    email_tool,
    meeting_tool,
]


# ------------------------- MAIN CHAT AGENT ------------------------- #

SYSTEM_INSTRUCTIONS = """
You are a friendly, concise AI assistant.

General rules:
- Prefer RAG_Tool first to answer domain questions.
- If RAG_Tool returns "I don't know", then call QA_Tool.
- Answer in clear, simple language.

For email sending:
- Never mention the AI assistant or developer directly inside the email.
- Use EmailSender with this structure (conceptually):

{
  "to": "example@gmail.com",
  "subject": "Subject here",
  "message": "Message body here"
}

If the user gives only a short sentence like:
  "Mail my manager about the report delay"

then you should write a polite, professional email body and pass it through EmailSender.
""".strip()

if "chat_agent" not in st.session_state:
    short_memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        k=1,
    )

    st.session_state["chat_agent"] = initialize_agent(
        tools=ALL_TOOLS,
        llm=llm,
        agent_type=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        memory=short_memory,
        verbose=True,
        handle_parsing_errors=True,
        agent_kwargs={"system_message": SYSTEM_INSTRUCTIONS},
    )


# ------------------------- STREAMLIT UI LAYOUT ------------------------- #

st.set_page_config(page_title="ProBot", layout="wide")
st.title("ProBot 🤖 - Personal Multi-Tool Assistant")

# Chat history container
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []

for entry in st.session_state.chat_log:
    with st.chat_message(entry["role"]):
        if entry.get("type") == "image":
            st.image(entry["content"], caption=entry["content"])
        else:
            st.markdown(entry["content"])

# ------------------------- SIDEBAR CONTROLS ------------------------- #

st.sidebar.header("Settings & Extra Tools ⚙️")

interaction_mode = st.sidebar.selectbox(
    "Choose communication mode:",
    ("Text", "Voice"),
)

st.sidebar.subheader("Upload Data for Auto Charts 📊")
uploaded_data = st.sidebar.file_uploader(
    "Upload CSV or Excel file", type=["csv", "xlsx"]
)

if uploaded_data and st.sidebar.button("Generate Charts"):
    if uploaded_data.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_data)
    else:
        df = pd.read_excel(uploaded_data)

    if df.empty:
        st.warning("The file seems to be empty.")
    else:
        image_paths = make_charts(df.head(30))
        if not image_paths:
            st.write("No charts were generated.")
        else:
            for img_path in image_paths:
                st.image(img_path, caption=img_path)
                st.session_state.chat_log.append(
                    {"role": "assistant", "type": "image", "content": img_path}
                )


# ------------------------- CHAT HANDLING (TEXT / VOICE) ------------------------- #

agent = st.session_state["chat_agent"]

if interaction_mode == "Text":
    user_msg = st.chat_input("Ask anything...")
    if user_msg:
        # Show user message
        st.session_state.chat_log.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)

        # Agent response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = agent.run(user_msg)
                st.markdown(reply)
                st.session_state.chat_log.append(
                    {"role": "assistant", "content": reply}
                )

else:
    audio_file = st.audio_input("🎙 Record a voice message")
    confirm = st.button("🎤 Confirm Audio")

    if audio_file and confirm:
        # Convert audio to text
        user_text = speech_to_text(audio_file)

        st.chat_message("user").markdown(user_text)
        st.session_state.chat_log.append({"role": "user", "content": user_text})

        # Generate reply
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                bot_reply = agent.run(user_text).strip()

                # Voice reply (sidebar)
                if bot_reply:
                    audio_path = synth_speech(bot_reply)
                    st.sidebar.audio(audio_path, format="audio/mp3", autoplay=True)

                st.markdown(bot_reply)
                st.session_state.chat_log.append(
                    {"role": "assistant", "content": bot_reply}
                )
