from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from dotenv import load_dotenv
import requests

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile")

@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    decision = interrupt(f"should i add {a} and {b}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return a + b
    return "Operation cancelled."

@tool
def subtract(a: int, b: int) -> int:
    """Subtract two numbers."""
    decision = interrupt(f"should i subtract {a} and {b}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return a - b
    return "Operation cancelled."

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@tool
def divide(a: int, b: int) -> int:
    """Divide two numbers."""
    if b == 0:
        return "Error: Division by zero is undefined."
    return a / b

tools_list = [add, subtract, multiply, divide]

llm_with_tools = model.bind_tools(tools_list)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    """A node that generates a response or call a tool based on the conversation history."""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)

    return {'messages': [response]}

tool_node = ToolNode(tools=tools_list)

memory = MemorySaver()

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node('tool_node', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition, {'tools': 'tool_node', '__end__': END})
graph.add_edge('tool_node', 'chat_node')
graph.add_edge('chat_node', END)

config = {'configurable': {'thread_id': '1'}}

workflow = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        
        # state = {"messages": [HumanMessage(content=user_input)]}

        result = workflow.invoke({'messages': [HumanMessage(content=user_input)]}, config=config)

        interrupts = result.get("__interrupt__", [])

        if interrupts:
            # Our interrupt payload is the string we passed to interrupt(...)
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("Your decision: ").strip().lower()

            # Resume graph with the human decision ("yes" / "no" / whatever)
            result = workflow.invoke(
                Command(resume=decision),
                config=config
            )

        messages = result["messages"]
        last_msg = messages[-1]
        print(f"Bot: {last_msg.content}\n")

        