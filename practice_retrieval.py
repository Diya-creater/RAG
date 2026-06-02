from langchain_openai import OpenAIEmbeddings
from pymongo import MongoClient
from langchain_openai import ChatOpenAI
from langchain_mongodb import MongoDBAtlasVectorSearch
from dotenv import load_dotenv
import os

load_dotenv()

client= MongoClient("mongodb+srv://admin:admin@cluster0.toii2fp.mongodb.net/?appName=Cluster0")

db = client["Practice_rag"]
collection = db["rag_Practice"]

embeddings= OpenAIEmbeddings(
    api_key= os.getenv("OPENAI_API_KEY")
)

vector_store = MongoDBAtlasVectorSearch(
    collection = collection,
    embedding = embeddings,
    index_name = "rag_index"
)

query = "What are the main topic in the notes?"

ans = vector_store.similarity_search(query = query, k = 3)

# print("top relevent 3 document: ")
# print(ans)

context = " ".join(
    doc.page_content for doc in ans
)

prompt=f"""
Answer only based on following context, say you don't know 

if you don't know the answer , say you don't know

context:{context}
Question: {query}

"""

llm= ChatOpenAI(
    model="gpt-3.5-turbo"
)

response=llm.invoke(prompt)

print(response.content)