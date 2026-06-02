#python -m pip install langchain_mongodb


from pymongo import MongoClient
from langchain_openai import OpenAIEmbeddings 
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_openai import  ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = MongoClient("mongodb+srv://admin:admin@cluster0.toii2fp.mongodb.net/?appName=Cluster0")

#Generate Embedding 
db = client["LDRP_RAG"]
collection = db["documents"]

embeddings = OpenAIEmbeddings(
    api_key = os.getenv("OPENAI_API_KEY")
    )

vector_store = MongoDBAtlasVectorSearch(
    collection= collection,
    embedding= embeddings,
    index_name="rag_diya"
)

   
# query = "Give me email id in my pdf"
query = "what are the main topic mentioned in the notes?"

ans = vector_store.similarity_search(query = query, k = 3)

# print("Top 3 relevant documents: ")
# print(ans)

context = " ".join(
    doc.page_content for doc in ans
)

prompt = f"""
Answer Only based on the following context, say you don't know ans

If answer is not found in the context , say you don't know.

Context:{context}
Question: {query}

"""

llm = ChatOpenAI(
    model="gpt-3.5-turbo"
)

response = llm.invoke(prompt)

print(response.content)