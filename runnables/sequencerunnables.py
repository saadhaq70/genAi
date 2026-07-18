from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = init_chat_model("mistral-medium-latest", model_provider="mistralai")

prompt = ChatPromptTemplate.from_template("Write a poem about {topic}.")


parser = StrOutputParser()


chain = prompt | model | parser
result = chain.invoke({"topic": "the ocean"})

print(result)
