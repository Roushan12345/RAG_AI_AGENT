from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from tools import pdf_reader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda
from langchain_chroma import Chroma
from rich import print
import os

load_dotenv()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=300
)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


chunks = RunnableLambda(text_splitter.split_documents)
print(chunks)

vector_db = RunnableLambda(
    lambda chunks:Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_DB"
))


final_embedding = pdf_reader | chunks |  vector_db

if __name__ == "__main__":
    pdf_path = input("Enter PDF path: ")
    final_embedding.invoke(pdf_path)
    print("Documents stored successfully!")