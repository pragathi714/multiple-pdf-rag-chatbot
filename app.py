
import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

load_dotenv()
def get_api_key():
    try:
        return st.secrets["GOOGLE_API_KEY"]
    except:
        return os.getenv("GOOGLE_API_KEY")    

st.set_page_config(page_title="Multiple PDF RAG Chatbot")
st.title("📚 Multiple PDF RAG Chatbot")
st.write("Upload PDFs and ask questions from them")

pdfs = st.file_uploader(
    "Upload your PDFs",
    type="pdf",
    accept_multiple_files=True
)

if pdfs:
    st.success(f"{len(pdfs)} PDF(s) uploaded")

    if st.button("Process PDFs"):
        with st.spinner("Processing PDFs..."):
            all_text = ""
            for pdf in pdfs:
                reader = PdfReader(pdf)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        all_text += text

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_text(all_text)

            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=get_api_key()
            )

            vectorstore = FAISS.from_texts(chunks, embeddings)
            st.session_state.vectorstore = vectorstore

        st.success(f"Done! {len(chunks)} chunks created and saved in FAISS")
        
st.divider()
question = st.text_input("Ask a question from your PDFs")

if question:
    if "vectorstore" not in st.session_state:
        st.warning("First upload PDFs and click Process PDFs")
    else:
        with st.spinner("Searching and thinking..."):
            docs = st.session_state.vectorstore.similarity_search(question, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])

            llm = ChatGoogleGenerativeAI(
                model="gemini-3.5-flash-lite",
                google_api_key=get_api_key()
            )

            prompt = f"""
Answer the question using only the context below.
If the answer is not in the context, say: I don't know from the PDFs.

Context:
{context}

Question:
{question}
"""
            answer = llm.invoke(prompt)

        st.subheader("Answer")
        content = answer.content
        if isinstance(content, list):
            text = content[0].get("text", "")
        else:
            text = content
        st.write(text)
