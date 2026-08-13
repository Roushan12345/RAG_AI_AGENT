from langchain.agents import create_agent
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from tools import web_search
from langchain_chroma import Chroma
from langchain_core.tools import tool
import os
load_dotenv()


def web_search_Agent():
    return create_agent(model=llm,
                        tools=[web_search])


@tool
def question_embedding(query: str)-> str:
    """
    embedding the Question"""
    vectorestore = Chroma(
            persist_directory="chroma_DB",
            embedding_function= embeddings_model
        )
    embedding = embeddings_model.embed_query(query)
    # print(embedding)
    # return vectorestore.similarity_search(embedding, k=3)
    return vectorestore.similarity_search_by_vector(embedding)

embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatMistralAI(model='mistral-small-2506')
