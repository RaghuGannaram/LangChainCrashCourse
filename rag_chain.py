import os
from dotenv import load_dotenv

import streamlit as st
from PyPDF2 import PdfReader

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableMap, RunnablePassthrough
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from pinecone import Pinecone


def load_env():
    """Load environment variables from a .env file."""
    dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(dotenv_path):
        load_dotenv()
    else:
        raise FileNotFoundError(f".env file not found at {dotenv_path}")


def configure_streamlit():
    """Configure Streamlit settings."""
    st.set_page_config(
        page_title="Crux",
        page_icon=":books:",
        layout="wide",
    )
    st.title("Crux - RAG Chain Example")


def configure_pinecone():
    """Initialize Pinecone with the API key."""

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY environment variable not set.")

    index_name = os.getenv("PINECONE_INDEX_NAME")
    if not index_name:
        raise ValueError("PINECONE_INDEX_NAME environment variable not set.")

    pc = Pinecone(api_key=api_key)
    print("List of Pinecone indices :", pc.list_indexes().names())

    return pc, index_name


def configure_embeddings():
    """Configure OpenAI embeddings."""
    model = os.getenv("OPENAI_EMBEDDINGS_MODEL", "text-embedding-3-small")
    dimensions = int(os.getenv("OPENAI_EMBEDDINGS_DIMENSIONS", 512))

    return OpenAIEmbeddings(model=model, dimensions=dimensions)


def index_document(file, embedding, index_name):
    """Index a document in Pinecone and perform RAG."""
    if file is None:
        st.error("Please upload a PDF file.")
        return

    pdf_reader = PdfReader(file)
    raw_text = ""
    for page in pdf_reader.pages:
        raw_text += page.extract_text()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text(raw_text)

    docs = [
        Document(page_content=chunk, metadata={"source": file.name}) for chunk in chunks
    ]

    PineconeVectorStore.from_documents(docs, embedding=embedding, index_name=index_name)
    st.success("Document indexed in Pinecone!")


def retrieve_answer(question, embedding, index_name):
    """Ask a question about the indexed document."""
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

    with st.spinner("Thinking..."):
        response = rag_chain.invoke(question)
        st.markdown("### 💬 Answer")
        st.write(response.content)


def main():
    """Main function to run the Streamlit app."""
    load_env()
    configure_streamlit()
    pc, index_name = configure_pinecone()
    embedding = configure_embeddings()

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
        help="Upload a PDF document to extract text and perform RAG.",
    )

    if uploaded_file is not None:
        index_document(uploaded_file, embedding, index_name)

    user_question = st.text_input("Ask something about the document:")

    if user_question:
        retrieve_answer(user_question, embedding, index_name)


if __name__ == "__main__":
    main()
