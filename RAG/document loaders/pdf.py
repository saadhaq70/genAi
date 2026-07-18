from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
load_dotenv()
splitter = TokenTextSplitter(chunk_size=2, chunk_overlap=1)
data = PyPDFLoader("document loaders/GRU.pdf")
docs = data.load()
chunks = splitter.split_documents(docs)

print(chunks[0].page_content)
