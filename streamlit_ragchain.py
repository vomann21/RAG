from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import tempfile
import streamlit as st
import os 
from langchain_core.prompts import ChatPromptTemplate


load_dotenv() 

st.title("RAG APP")


if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

st.title("Upload Document")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash", 
                                 google_api_key=os.getenv("GOOGLE_API_KEY")
                                )
promptTemplate = ChatPromptTemplate.from_template(""" 
          Your are a HR Policy Assistant. 
          You have to answer the query based on the relavant context
          If User greets, Greet the user politly even it is out of context
          If it is not there in the context. Just tell i cannot answer this question or out of context.
          This is the context: {context}
          This is the query: {query}
        """)
    
chain = promptTemplate | llm 
embeddings = OllamaEmbeddings(model="nomic-embed-text")
if uploaded_file and st.session_state.vector_store == None:
    with st.spinner("Processing document"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.read())
            temp_path = temp_file.name
            #loading the data For that we have pypdf in langchain 
            
        st.write("Temp_path is",temp_path)
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
        os.remove(temp_path)
            #split
        splitter = RecursiveCharacterTextSplitter(
                chunk_size = 1000,
                chunk_overlap = 200
            )

        docs = splitter.split_documents(documents)



            # embedding the chunk docs
        



            # storing the embedding to the database Faiss
        vectorstore = FAISS.from_documents(docs, embeddings)
        
        vectorstore.save_local("faiss_index")

        st.session_state.vector_store = vectorstore
        st.success("Now you can query")


st.title("Query")
query = st.text_input("Enter the query")



if st.session_state.vector_store == None:
    if os.path.exists("faiss_index"):
        st.session_state.vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    


if query and st.session_state.vector_store != None:
    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})

    docs = retriever.invoke(query)
    context = "\n".join(doc.page_content for doc in docs)

    result = chain.invoke({
         "context":context,
         "query":query
    })

    st.write(result.content)


