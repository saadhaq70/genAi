from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()  # Load environment variables from .env file

model = init_chat_model("mistral-medium-latest")

response = model.invoke(
    "how many seasons are there in game of thrones ", temperature=0)

print(response.content)
