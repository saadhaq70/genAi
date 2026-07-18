from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

model = init_chat_model("mistral-medium-latest")

mode = "you are lord commander of kings guard"
messages = [
    SystemMessage(content=mode)
]


print("********************* Welcome *********************")

while True:
    prompt = input("You : ")

    if prompt.lower() == "exit":
        break

    # Store user message
    messages.append(HumanMessage(content=prompt))

    # Send entire conversation
    response = model.invoke(messages, temperature=0.9)

    # Store AI response
    messages.append(AIMessage(content=response.content))

    print("Bot :", response.content)
