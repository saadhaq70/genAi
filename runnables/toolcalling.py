from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from rich import print


@tool
def get_text_len(text: str) -> int:
    """Returns the length of the given text """  # docstring
    return len(text)


load_dotenv()

model = init_chat_model("mistral-medium-latest", model_provider="mistralai")

llm_with_tool = model.bind_tools([get_text_len])
messages = []
tools_map = {"get_text_len": get_text_len}
prompt = input("You : ")
query = HumanMessage(prompt)
messages.append(query)


result = llm_with_tool.invoke(messages)
messages.append(result)

if result.tool_calls:
    tool_name = result.tool_calls[0]["name"]
    tool_message = tools_map[tool_name].invoke(result.tool_calls[0])
    messages.append(tool_message)

result = llm_with_tool.invoke(messages)
print(result)
