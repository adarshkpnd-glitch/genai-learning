from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader,PyPDFLoader,CSVLoader,WebBaseLoader,WikipediaLoader

# loader = TextLoader("data/speech.txt", encoding="utf-8")
# loader = PyPDFLoader("data/medical_report.pdf")
# loader = CSVLoader("data/employee_records.csv", encoding="utf-8")
# loader = WebBaseLoader(web_path="https://www.ens.enterprises/")
loader = WikipediaLoader(query="Artificial intelligence", load_max_docs=1)

documents = loader.load()
print("Number of documents loaded:",
        len(documents))
document = documents[0]
print(document.metadata)
print(document.page_content)