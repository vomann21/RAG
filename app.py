from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os 


load_dotenv() 


#loading the data For that we have pypdf in langchain 
loader = PyPDFLoader("./Documents/IIA HR Policy.pdf")
documents = loader.load()



#split
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

docs = splitter.split_documents(documents)



# embedding the chunk docs
embeddings = OllamaEmbeddings(model="nomic-embed-text")



# storing the embedding to the database Faiss
vectorstore = FAISS.from_documents(docs, embeddings)

vectorstore.save_local("faiss_index")
