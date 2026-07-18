from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

load_dotenv()
model = init_chat_model("mistral-medium-latest", model_provider="mistralai")

prompt = ChatPromptTemplate.from_template("explain this {topic}.")

short_prompt = ChatPromptTemplate.from_template(
    "explain this {topic} in 1-2 lines.")
detailed_prompt = ChatPromptTemplate.from_template(
    "explain this {topic} in detail")

parser = StrOutputParser()
chain = RunnableParallel({
    "short": (RunnableLambda(lambda x: x['short'])) | short_prompt | model | parser,
    "detailed": (RunnableLambda(lambda x: x['detailed'])) | detailed_prompt | model | parser
})

result = chain.invoke({
    "short": {"topic": "machine learning"},
    "detailed": {"topic": "deep learning"}
})

print(result['short'])
print(result['detailed'])
