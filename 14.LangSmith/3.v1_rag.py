from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile")

parser = StrOutputParser()

loader = PyPDFLoader(r"F:\langchain\7.document_loader\books\Commonly Asked ML Interview Questions.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = text_splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(chunks, embeddings)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt = ChatPromptTemplate(
    messages=[
        ("system", "You are a helpful assistant that answers questions based on the provided context. If the context does not contain the answer, say you don't know."),
        ("human", "Answer the following question based on the retrieved context: {question}\n\nContext:\n{context}")
    ],
    input_variables=["question", "context"]
)

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

parallel = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

chain = parallel | prompt | model | parser

result = chain.invoke("is there a question about decision trees?")

print(result)
