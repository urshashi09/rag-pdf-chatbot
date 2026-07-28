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


context= ""
for doc in documents:
    context+= doc.page_content + "\n\n"

prompt= f"""
    You are a helpful AI assistant.

Answer the user's question using ONLY the information provided in the context below.

If the answer is not present in the context, reply:
"I couldn't find that information in the provided document."

Context:
{context}

Question:
{query}

"""


llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,
)

response= llm.invoke(prompt)

print(response.content[0]["text"])