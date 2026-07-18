from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
load_dotenv()

url = "https://codeforces.com/blog/entry/107962"

data = WebBaseLoader(url)
docs = data.load()

print(docs[0].page_content)
