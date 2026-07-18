from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch


load_dotenv()
model = init_chat_model("mistral-medium-latest", model_provider="mistralai")
prompt = ChatPromptTemplate.from_template(
    """ you are helpful AI assitant , summarize this and show in bullet points {article} """)

search_result = TavilySearch(max_results=5).run(
    "latest news about AI in 2026")

chain = prompt | model | StrOutputParser()
result = chain.invoke({"article": search_result})

print(result)
