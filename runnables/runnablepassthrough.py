from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()
model = init_chat_model("mistral-medium-latest", model_provider="mistralai")

parser = StrOutputParser()
code_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "{topic}"),
])

explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code explainer"),
    ("human", "{code}")
])

seq = code_prompt | model | parser

seq2 = RunnableParallel({
    "code": RunnablePassthrough(),
    "explanation": explain_prompt | model | parser
})

chain = seq | seq2

result = chain.invoke(
    {"topic": "Write a python function to calculate the factorial of a number."})

print(result['code'])
print(result['explanation'])
