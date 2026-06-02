from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()

def rag_ingestion(file):

    loader= PyPDFLoader(file)
    documents= loader.load()

    text_splitter= RecursiveCharacterTextSplitter(
        chunk_size= 500,
        chunk_overlap= 100
    )

    docs = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY")
    )

    client = MongoClient("mongodb+srv://admin:admin@cluster0.toii2fp.mongodb.net/?appName=Cluster0")

    db = client["Practice_rag"]
    collection = db["rag_Practice"]

    for doc in docs:
        vector= embeddings.embed_query(doc.page_content)
        document_data={
            "text" : doc.page_content,
            "embeddings" : vector
        }
        collection.insert_one(document_data)
    print("Documents ingested and embeddings stored in MongoDB")

rag_ingestion("AI_Agents_Study_Notes.pdf")
