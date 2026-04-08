from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile")

parser = StrOutputParser()

prompt = PromptTemplate.from_template("{question}")

chain = prompt | model | parser

result = chain.invoke({"question": "What is the capital of France?"})

print(result)