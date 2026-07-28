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