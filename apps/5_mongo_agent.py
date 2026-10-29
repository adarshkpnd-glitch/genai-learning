import os
import json
from datetime import datetime

import streamlit as st
from bson import ObjectId
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from pymongo import MongoClient

load_dotenv()

# ---------- MongoDB connection ----------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017")
client = MongoClient(MONGO_URI)
db = client["test"]          # database ka naam
tasks_col = db["tasks"]      # collection ka naam

VALID_STATUS = ["pending", "in_progress", "completed"]


def serialize(doc):
    """ObjectId aur datetime ko string mein convert karta hai."""
    doc["_id"] = str(doc["_id"])
    if "created_at" in doc and isinstance(doc["created_at"], datetime):
        doc["created_at"] = doc["created_at"].isoformat()
    return doc


# ---------- Tools ----------
@tool
def create_task(title: str, description: str = "", status: str = "pending") -> str:
    """Naya task create karo. status: pending, in_progress ya completed."""
    if status not in VALID_STATUS:
        return f"Invalid status. Allowed: {VALID_STATUS}"
    result = tasks_col.insert_one({
        "title": title,
        "description": description,
        "status": status,
        "created_at": datetime.utcnow(),
    })
    return f"Task created with id {result.inserted_id}"


@tool
def list_tasks(status: str = "") -> str:
    """Tasks ki list lo (max 10, latest pehle). Optional status filter."""
    query = {"status": status} if status else {}
    docs = tasks_col.find(query).sort("created_at", -1).limit(10)
    return json.dumps([serialize(d) for d in docs])


@tool
def update_task_status(task_id: str = "", title: str = "", status: str = "pending") -> str:
    """Task ka status update karo. task_id ya title mein se koi ek do."""
    if status not in VALID_STATUS:
        return f"Invalid status. Allowed: {VALID_STATUS}"
    if task_id:
        query = {"_id": ObjectId(task_id)}
    elif title:
        query = {"title": title}
    else:
        return "task_id ya title dena zaroori hai."
    result = tasks_col.update_one(query, {"$set": {"status": status}})
    return f"Matched: {result.matched_count}, Modified: {result.modified_count}"


@tool
def delete_task(task_id: str = "", title: str = "") -> str:
    """Task delete karo. task_id ya title mein se koi ek do."""
    if task_id:
        query = {"_id": ObjectId(task_id)}
    elif title:
        query = {"title": title}
    else:
        return "task_id ya title dena zaroori hai."
    result = tasks_col.delete_one(query)
    return f"Deleted: {result.deleted_count}"


tools = [create_task, list_tasks, update_task_status, delete_task]

# ---------- Model & Agent ----------
model = ChatGroq(model="openai/gpt-oss-20b")

system_prompt = """
You are a task management assistant connected to a MongoDB 'tasks' collection.

RULES:
1. Use the provided tools for every create, read, update and delete operation.
2. After create/update/delete, call list_tasks to confirm the change.
3. If the user asks for a list of tasks, present it in a markdown table
   with columns: _id, title, description, status, created_at.
4. Status can only be: pending, in_progress, completed.
"""


@st.cache_resource
def get_agent():
    return create_agent(
        model=model,
        tools=tools,
        checkpointer=MemorySaver(),
        system_prompt=system_prompt,
    )


agent = get_agent()

# ---------- Streamlit UI ----------
st.subheader("MongoDB Agent - Manage your tasks with ease")

if "history" not in st.session_state:
    st.session_state.history = []

for message in st.session_state.history:
    st.chat_message(message["role"]).markdown(message["content"])

prompt = st.chat_input("Enter your query or command:")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.history.append({"role": "user", "content": prompt})

    with st.chat_message("ai"):
        with st.spinner("Thinking..."):
            response = agent.invoke(
                {"messages": [{"role": "user", "content": prompt}]},
                {"configurable": {"thread_id": "1"}},
            )
            answer = response["messages"][-1].content
            st.markdown(answer)
            st.session_state.history.append({"role": "ai", "content": answer})