from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import streamlit as st

load_dotenv()

# Get Gemini API key
api_key = os.getenv("GOOGLE_API_KEY")

st.title("🤖 AskBuddy - Ai Qna Bot")
st.markdown("Ask questions to the Gemini model and get responses.")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

# while True:
#     query = input("Ask a question:")
#     if query.lower() in ["exit", "quit"]:
#         print("Good bye ")
#         break

#     res=llm.invoke(query)
#     print("Ai:", res.text)
if "messages" not in st.session_state:
    st.session_state.setdefault("messages", [])

for message in st.session_state.messages:
   role = message["role"] 
   content = message["content"]
   st.chat_message(role).markdown(content)

query = st.chat_input("Ask a question:")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").write(query)
    res = llm.invoke(query)
    st.chat_message("ai").write(res.text)
    st.session_state.messages.append({"role": "ai", "content": res.text})

