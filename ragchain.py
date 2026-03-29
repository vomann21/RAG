from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

def get_context(query):
    docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in docs])
    return context
    

if __name__ == "__main__":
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

    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    while True:
        query = input("Please enter the query....")
        if query.lower() == "exit":
            break 
        context = get_context(query)
        result = chain.invoke({
            "context":context,
            "query":query 
        })

        print(result.content)    