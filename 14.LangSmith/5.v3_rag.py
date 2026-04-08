from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile")
parser = StrOutputParser()

url = r"F:\langchain\7.document_loader\books\Commonly Asked ML Interview Questions.pdf"

@traceable(name='load_pdf')
def load_docs(path: str):
    loader = PyPDFLoader(path)
    return loader.load()

@traceable(name='split_docs')
def split_docs(docs):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    return text_splitter.split_documents(docs)

@traceable(name='embed_docs')
def embed_docs(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, embeddings)

@traceable(name='setup pipeline')
def setup_pipeline(path: str):
    docs = load_docs(path)
    chunks = split_docs(docs)
    vector_store = embed_docs(chunks)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    return retriever

@traceable(name='main_pipeline')
def main_pipeline(question: str):
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    prompt = ChatPromptTemplate(
        messages=[
            ("system", "You are a helpful assistant that answers questions based on the provided context. If the context does not contain the answer, say you don't know."),
            ("human", "Answer the following question based on the retrieved context: {question}\n\nContext:\n{context}")
        ],
        input_variables=["question", "context"]
    )

    parallel = RunnableParallel({
        'context': setup_pipeline(url) | RunnableLambda(format_docs),
        'question': RunnablePassthrough()
    })

    config = {
        "run_name": "pdf_rag_query"
    }

    chain = parallel | prompt | model | parser
    
    return chain.invoke("is there a question about roc curve?", config=config)


result = main_pipeline("is there a question about roc curve?")
print(result)