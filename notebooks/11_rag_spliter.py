from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader,PyPDFLoader,CSVLoader,WebBaseLoader,WikipediaLoader

loader = TextLoader("data/speech.txt", encoding="utf-8")
loaders = PyPDFLoader("data/medical_report.pdf")

documents = loaders.load()
print("Number of documents loaded:",
        len(documents))
document = documents[0]
# print(document.metadata)
print(document.page_content)

text="hello world, this is a test string to demonstrate the functionality of the RecursiveCharacterTextSplitter. The purpose of this text is to be split into smaller chunks based on the specified chunk size and overlap. This will allow for better processing and analysis of the text in various applications, such as natural language processing, machine learning, and data analysis. By splitting the text into manageable pieces, we can ensure that each chunk retains context and meaning, making it easier to work with and analyze."

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=20,) 

chunks = text_splitter.split_text(document.page_content)
print("Number of chunks:", len(chunks))
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:\n{chunk}\n")
