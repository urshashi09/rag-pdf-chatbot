from dotenv import load_dotenv
from langchain_community.vectorstores import InMemoryVectorStore
load_dotenv()  

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
import streamlit as st
from time import sleep


llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,
)

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

def document_process(path):
    loader= PyPDFLoader(path)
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

    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True

st.subheader("📃 RAG Document Q&A ChatBot 🤖")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False


#upload pdf file
if not st.session_state.document_uploaded:
    file= st.file_uploader(label="Upload your PDF file", type="pdf")
    if file:
        with open("uploaded_file.pdf", "wb") as f:
            f.write(file.getvalue())
        with st.spinner ("Processing the document..."):

            document_process("./uploaded_file.pdf")

        st.markdown ("Document processed successfully!")

        sleep(2)
        st.rerun()


if st.session_state.document_uploaded and st.session_state.vector_db:

    query = st.chat_input("Ask a question about the document")

    if query:

        st.chat_message("user").markdown(query)

        
        greetings = {
            "hi", "hello", "hey", "hii", "heyy",
            "good morning", "good afternoon", "good evening"
        }

        thanks = {
            "thanks", "thank you", "thankyou"
        }

        bye = {
            "bye", "goodbye", "see you"
        }

        user_query = query.lower().strip()

        if user_query in greetings:
            st.chat_message("assistant").markdown(
                "Hello! 👋 I'm your PDF RAG chatbot. Ask me anything about the uploaded document."
            )

        elif user_query in thanks:
            st.chat_message("assistant").markdown(
                "You're welcome! 😊"
            )

        elif user_query in bye:
            st.chat_message("assistant").markdown(
                "Goodbye! 👋 Have a great day!"
            )

        
        else:

            documents = st.session_state.vector_db.similarity_search(
                query,
                k=2
            )

            context = ""

            for doc in documents:
                context += doc.page_content + "\n\n"

            prompt = f"""
You are a helpful AI assistant that answers questions about an uploaded PDF.

Instructions:
- Use the provided context to answer the user's question.
- If the answer is not present in the context, reply:
  "I couldn't find that information in the uploaded document."
- Do not make up information.

Context:
{context}

Question:
{query}

Answer:
"""

            response = llm.invoke(prompt)

            st.chat_message("assistant").markdown(
                response.content[0]["text"]
            )

