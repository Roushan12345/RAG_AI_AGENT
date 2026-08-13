from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv
from tavily import TavilyClient
from rich import print
import os

load_dotenv()

@tool
def pdf_reader(file_path: str) -> str:
    """ Read a PDF file and return its extracted text.
    Args:
        file_path: Path of the PDF file.
    """

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    return documents

# print(pdf_reader.invoke("pdf_files/research_report.pdf"))


tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


@tool
def web_search(query: str) -> str:
    """
    Search the web using Tavily and return the top 5 results
    with title, URL, and up to 300 words of content from each result.
    """
        
    result = tavily.search(
        query=query,
        max_results=3
    )

    output = []

    for item in result["results"]:
        title = item.get("title", "")
        url = item.get("url", "")
        content = item.get("content", "")

        # Limit content to 300 words
        content_300 = " ".join(content.split()[:300])

        output.append(
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Content:\n{content_300}\n"
            f"{'-' * 80}"
        )

    return "\n\n".join(output)

# print(web_search.invoke("what is Python"))


