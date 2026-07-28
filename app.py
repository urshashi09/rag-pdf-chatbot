from dotenv import load_dotenv
from langchain_community.vectorstores import InMemoryVectorStore
load_dotenv()  

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
import streamlit as st

loader= PyPDFLoader("./report.pdf")
docs= loader.load()



text_splitter= RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200
    )

docs= text_splitter.split_documents(docs)

embeddings= GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
vector_db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

query= "what is name of patient?"

documents= vector_db.similarity_search(query, k=2)
# print(len(documents), documents[0].page_content)