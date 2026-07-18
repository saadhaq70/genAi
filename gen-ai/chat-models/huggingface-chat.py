
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
load_dotenv()  # Load environment variables from .env file

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Flash",
)
model = ChatHuggingFace(llm=llm)

response = model.invoke("Who are you?")

print(response.content)
