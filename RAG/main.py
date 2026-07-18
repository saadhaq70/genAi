from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()


embedding_model = MistralAIEmbeddings(model="mistral-embed")


vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)


retreiver = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

llm = ChatMistralAI(model="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
            """ ou are a helpful AI assistant.

            Use ONLY the provided context to answer the question.

            If the answer is not present in the context,
            say: "I could not find the answer in the document."""
         ),
        (
            "human",
            """Context : {context} 
                Question : {question}
            """
        )
    ]
)


print("Welcome to the PDF Summarizer! Type '0' to quit.")

while True:
    query = input("you : ")
    if query == "0":
        exit()

    docs = retreiver.invoke(query)
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })
    response = llm.invoke(final_prompt)
    print("AI : ", response.content)
