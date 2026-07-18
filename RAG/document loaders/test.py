# every document has a page_content and metadata attribute.
# seperator="",  # this is the default seperator "\n\n",


from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
load_dotenv()  # Load environment variables from .env file

data = TextLoader("document loaders/notes.txt")
docs = data.load()
splitter = CharacterTextSplitter(
    # separator="",
    chunk_size=10,
    chunk_overlap=1)

chunks = splitter.split_documents(docs)

print(len(chunks))
# for i in chunks:
#     print(i.page_content)
