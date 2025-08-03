import os
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableMap, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from pinecone import Pinecone


load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

print("List of Pinecone indexes:", pc.list_indexes())
index_name = os.getenv("PINECONE_INDEX_NAME")


embedding = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=512)
vectorstore = PineconeVectorStore.from_existing_index(index_name, embedding)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


input_mapping = RunnableMap(
    {
        "context": retriever,
        "question": RunnablePassthrough(),
    }
)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Use the following context to answer:\n\n{context}",
        ),
        ("human", "{question}"),
    ]
)
llm = ChatOpenAI(
    model="gpt-4",
    temperature=0,
    max_tokens=1000,
)

rag_chain = input_mapping | prompt | llm


if __name__ == "__main__":
    question = "what are all the different types of topics discussed in this doc"
    result = rag_chain.invoke(question)
    print(result)
