from langchain_ollama import ChatOllama

llm = ChatOllama(model="gemma3:1b")

res=llm.invoke("who is win ipl 2025 ?")
print(res.text)