from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()
embedding_model = MistralAIEmbeddings(model="mistral-embed")
