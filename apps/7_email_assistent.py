import os
import smtplib
import uuid
from email.message import EmailMessage
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

load_dotenv()

# =====================================================
# LangGraph part
# =====================================================

llm = ChatGroq(model="openai/gpt-oss-20b")


class MailState(BaseModel):
    query: str = ""
    to_email: str = ""
    subject: str = ""
    draft: str = ""
    human_feedback: str = ""
    final_response: str = ""


def send_email(to_email: str, subject: str, body: str):
    sender = os.getenv("SENDER_EMAIL")
    password = os.getenv("SENDER_APP_PASSWORD")

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.send_message(msg)


def draft_email_node(state: MailState) -> dict:
    if state.human_feedback:
        prompt = f"""Rewrite the email draft.
Original request: {state.query}
Current draft: {state.draft}
Human feedback to apply: {state.human_feedback}

Write only the email body (no subject line, no explanations)."""
    else:
        prompt = (
            "Write only the email body (no subject line, no explanations), "
            f"professional tone, for: {state.query}"
        )
    draft = llm.invoke(prompt).content
    return {"draft": draft}


def human_feedback_node(state: MailState) -> dict:
    feedback = interrupt(
        {
            "draft_email": state.draft,
            "question": "Approve karna hai ya changes batane hain?",
        }
    )
    fb = (feedback or "").strip()
    if fb.lower() in ("approved", "ok", "yes"):
        return {"human_feedback": ""}
    return {"human_feedback": fb}


def finalize_node(state: MailState) -> dict:
    try:
        send_email(state.to_email, state.subject, state.draft)
        msg = f"Email successfully sent to {state.to_email}"
    except Exception as e:
        msg = f"Email send failed: {e}"
    print(msg)
    return {"final_response": msg}


def condition_routing(state: MailState) -> Literal["draft_node", "final_node"]:
    if state.human_feedback:
        return "draft_node"
    return "final_node"


@st.cache_resource
def get_graph():
    # Streamlit har click par script rerun karta hai, isliye graph ek baar hi banta hai
    builder = StateGraph(MailState)
    builder.add_node("draft_node", draft_email_node)
    builder.add_node("human_fb", human_feedback_node)
    builder.add_node("final_node", finalize_node)

    builder.add_edge(START, "draft_node")
    builder.add_edge("draft_node", "human_fb")
    builder.add_conditional_edges("human_fb", condition_routing)
    builder.add_edge("final_node", END)

    return builder.compile(checkpointer=InMemorySaver())


# =====================================================
# Streamlit UI part
# =====================================================

st.set_page_config(page_title="AI Email Assistant", page_icon="📧")
st.title("📧 AI Email Assistant")
st.caption("AI draft karega, aap review karoge, approve karne par email send hogi.")

graph = get_graph()


def new_session():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.stage = "input"
    st.session_state.final = ""


if "thread_id" not in st.session_state:
    new_session()

config = {"configurable": {"thread_id": st.session_state.thread_id}}
stage = st.session_state.stage

# ---------- Stage 1: Input ----------
if stage == "input":
    with st.form("input_form"):
        to_email = st.text_input("Recipient email", placeholder="manager@example.com")
        subject = st.text_input("Subject", placeholder="Medical Leave Request")
        query = st.text_area(
            "Email kis bare mein hai?",
            placeholder="Medical leave chahiye, 2nd June se 5th June tak",
            height=120,
        )
        submitted = st.form_submit_button("✍️ Draft banao")

    if submitted:
        if not (to_email.strip() and subject.strip() and query.strip()):
            st.warning("Teeno fields bharna zaroori hai.")
        else:
            with st.spinner("Draft ban raha hai..."):
                graph.invoke(
                    {
                        "query": query.strip(),
                        "to_email": to_email.strip(),
                        "subject": subject.strip(),
                    },
                    config=config,
                )
            st.session_state.stage = "review"
            st.rerun()

# ---------- Stage 2: Review ----------
elif stage == "review":
    values = graph.get_state(config).values
    st.write(f"**To:** {values['to_email']}")
    st.write(f"**Subject:** {values['subject']}")
    st.text_area("Draft", value=values["draft"], height=300, disabled=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        if st.button("✅ Approve & Send", type="primary"):
            with st.spinner("Email bheji ja rahi hai..."):
                res = graph.invoke(Command(resume="yes"), config=config)
            st.session_state.final = res["final_response"]
            st.session_state.stage = "done"
            st.rerun()

    with col2:
        feedback = st.text_input(
            "Changes batayein", placeholder="Date 4th June se 7th June kar do"
        )
        if st.button("🔁 Rewrite"):
            if not feedback.strip():
                st.warning("Pehle changes likhiye.")
            else:
                with st.spinner("Draft dobara ban raha hai..."):
                    graph.invoke(Command(resume=feedback.strip()), config=config)
                st.rerun()

# ---------- Stage 3: Done ----------
elif stage == "done":
    final = st.session_state.final
    if final.startswith("Email successfully"):
        st.success(final)
    else:
        st.error(final)

    if st.button("✉️ Nayi email likho"):
        new_session()
        st.rerun()