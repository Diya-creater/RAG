# python -m pip install langchain_community
# python -m pip install langchain_text_splitters
# python -m pip install pymongo
# python -m pip install pypdf

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings #for Embeddings
from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()

def rag_ingestion(file):

    loader = PyPDFLoader(file)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 100
    )

    docs = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        api_key = os.getenv("OPENAI_API_KEY")
    )

    #Generate Embedding 
    client = MongoClient("mongodb+srv://admin:admin@cluster0.toii2fp.mongodb.net/?appName=Cluster0")

    db = client["LDRP_RAG"]
    collection = db["documents"]

    for doc in docs:
        embedding = embeddings.embed_query(doc.page_content)
        document_data = {
            "text" : doc.page_content,
            "embedding" : embedding
        }
        collection.insert_one(document_data)
    print("Document ingested and embeddings stored in MongoDB")

# Function Call
rag_ingestion("AI_Agents_Study_Notes.pdf")


