import os

from dotenv import load_dotenv

load_dotenv()

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from langchain_voyageai import VoyageAIEmbeddings

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [
    UnstructuredLoader(
        web_url=url, chunking_strategy="basic", max_characters=1000000
    ).load()
    for url in urls
]
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

embedding = VoyageAIEmbeddings(model=os.getenv("VOYAGE_EMBEDDING_MODEL") or "")
chroma_collection_name = os.getenv("CHROMA_COLLECTION_NAME") or "rag-chroma"

# vector_store = Chroma.from_documents(
#     documents=doc_splits,
#     collection_name=chroma_collection_name,
#     embedding=embedding,
#     persist_directory="./.chroma",
# )
retriever = Chroma(
    collection_name=chroma_collection_name,
    embedding_function=embedding,
    persist_directory="./.chroma",
).as_retriever()


print("done")
