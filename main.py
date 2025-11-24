import asyncio
import operator
import os
import re
from typing import Annotated, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.indexing import InMemoryRecordManager
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph


# from langgraph.checkpoint.
def custom_reducer(left: list[AnyMessage], right: list[AnyMessage]) -> list[AnyMessage]:
    for message in right:
        if not message.id:
            message.id = str(uuid4())
    merged = left.copy()
    for message in right:
        for i, m in enumerate(merged):
            if m.id == message.id:
                merged[i] = message
                break
        else:
            merged.append(message)
    return merged


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], custom_reducer]


class Agent:
    def __init__(self, model, tools, checkpointer, system=""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_llm)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm", self.exists_action, {True: "action", False: END}
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile(
            checkpointer=checkpointer, interrupt_before=["action"]
        )
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def call_llm(self, state: AgentState):
        messages = state["messages"]
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {"messages": [message]}

    def take_action(self, state: AgentState):
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"CALLING: {t}")
            if t["name"] not in self.tools:
                print("BAD TOOL NAME")
                result = "invalid tool name, retry"
            else:
                result = self.tools[t["name"]].invoke(t["args"])
            results.append(
                ToolMessage(tool_call_id=t["id"], name=t["name"], content=str(result))
            )
        return {"messages": results}

    def exists_action(self, state: AgentState):
        return len(state["messages"][-1].tool_calls) > 0

    def invoke(self, query):
        messages = [HumanMessage(content=query)]
        result = self.graph.invoke({"messages": messages})
        return result["messages"][-1].content


prompt = """
You are a smart assistant, You can use search engine to answer queries from tavily, using tavily tool.
You are allowed to make multiple tool calls either in parallel or in sequence.
Try reducing the number of calls as much as possible but for each call only ask for one specific thing, only make tool calls if you are absolutely sure.
If you are not sure and want to ask a question, you are allowed to do that.

Your final output should be verbose and readable and limited to 200 characters.
""".strip()


load_dotenv()
memory = InMemorySaver()
toolTavilySearch = TavilySearch(max_results=2)
model = ChatOllama(
    model="qwen3-coder:480b-cloud", max_tokens=1024, temperature=0, max_retries=2
)
bot = Agent(model, [toolTavilySearch], checkpointer=memory, system=prompt)
thread = {"configurable": {"thread_id": "1"}}
messages = [
    HumanMessage(
        content="What is the weather of the capital of India and the capital of it's neigboring states?"
    )
]


for event in bot.graph.stream({"messages": messages}, thread):
    for v in event.values():
        print(v)
while bot.graph.get_state(thread).next:
    print(bot.graph.get_state(thread))
    _input = input("proceed?")
    if _input[0] != "y":
        print("aborting!")
        break
    for event in bot.graph.stream(None, thread):
        for v in event.values():
            print(v)
    # if event["event"] == "on_chat_model_stream":
    #     content = event["data"]["chunk"].content
    #     if content:
    #         print(content, end="|", flush=True)
