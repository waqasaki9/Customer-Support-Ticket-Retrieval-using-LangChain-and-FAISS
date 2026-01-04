# rag_backend.py

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate
from langchain_core.documents import Document

import pandas as pd
import os
import streamlit as st  # Optional: For caching

# Optional caching to prevent reloading on every Streamlit rerun
@st.cache_resource
def get_chain():
    # Embedding model
    embeddings = OpenAIEmbeddings()

    # Load FAISS index if it exists
    if os.path.exists("faiss_index"):
        vector = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    else:
        try:
            print("Loading CSV file...")
            df = pd.read_csv("customer_support_tickets.csv", encoding="utf-8")
            print("CSV loaded. DataFrame head:")
            print(df.head())

            # Combine all columns of each row into a single document
            docs = []
            for _, row in df.iterrows():
                text = " | ".join([f"{col}: {str(row[col])}" for col in df.columns])
                docs.append(Document(page_content=text))

            # Split into smaller chunks
            splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
            split_docs = splitter.split_documents(docs)

            # Create vector store from documents
            print("Building FAISS index from documents...")
            vector = FAISS.from_documents(split_docs, embeddings)

            # Save vector store locally for future use
            print("Saving FAISS index to 'faiss_index'...")
            vector.save_local("faiss_index")
            print("FAISS index saved successfully.")
        except Exception as e:
            print("Error during FAISS index creation:", e)
            raise

    # LLM setup
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

    # Prompt template
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant for customer support ticket analysis.
    Use the context to answer the question accurately.

    Context:
    {context}

    Question:
    {input}
    """)

    # Create the full retrieval-augmented generation chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vector.as_retriever()
    return create_retrieval_chain(retriever, document_chain)
