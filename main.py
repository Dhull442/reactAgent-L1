# import asyncio
# import operator
# import os
# import re
# import stat
from typing import TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    system,
)
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from markdown_pdf import MarkdownPdf, Section
from pydantic.main import BaseModel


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
    task: str
    plan: str
    draft: str
    critique: str
    content: list[str]
    revision_number: int
    max_revisions: int


class Agent:
    def __init__(self, model, tools, checkpointer):
        graph = StateGraph(AgentState)
        graph.add_node("plan", self.plan_node)
        graph.add_node("research_plan", self.research_node)
        graph.add_node("generate_report", self.generation_node)
        graph.add_node("reflect", self.reflection_node)
        graph.add_node("critique", self.critique_node)
        graph.add_conditional_edges(
            "generate_report", self.check_revisions, {True: "reflect", False: END}
        )
        graph.add_edge("plan", "research_plan")
        graph.add_edge("research_plan", "generate_report")
        graph.add_edge("reflect", "critique")
        graph.add_edge("critique", "generate_report")
        graph.set_entry_point("plan")
        self.graph = graph.compile(checkpointer=checkpointer)
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def plan_node(self, state: AgentState):
        print("PLANNING...")
        messages = [
            SystemMessage(content=PLAN_PROMPT),
            HumanMessage(content=state["task"]),
        ]
        response = self.model.invoke(messages)
        return {"plan": response.content, "max_revisions": 2}

    def research_node(self, state: AgentState):
        print("RESEARCHING...")
        messages = [
            SystemMessage(content=RESEARCH_PLAN_PROMPT),
            HumanMessage(content=state["task"]),
        ]

        content = state["content"] if "content" in state else []
        response = self.model.invoke(messages)
        content = content + self.tool_call(response)
        return {"content": content}

    def generation_node(self, state: AgentState):
        print("GENERATING...")
        content = "\n\n".join(state["content"])
        userMessage = HumanMessage(
            content=f"Task: {state['task']}\n\nPlan: {state['plan']}\n\n"
        )
        systemMessage = SystemMessage(
            content=GENERATE_REPORT_PROMPT.format(content=content)
        )
        messages = [
            systemMessage,
            userMessage,
        ]
        response = self.model.invoke(messages)
        revision_number = state["revision_number"] if "revision_number" in state else 0
        return {"draft": response.content, "revision_number": revision_number + 1}

    def reflection_node(self, state: AgentState):
        print("REFLECTING...")
        messages = [
            SystemMessage(content=REFLECTION_PROMPT),
            HumanMessage(content=state["draft"]),
        ]
        response = self.model.invoke(messages)
        return {"critique": response.content}

    def critique_node(self, state: AgentState):
        print("CRITIQUEING...")
        messages = [
            SystemMessage(content=CRITIQUE_PROMPT),
            HumanMessage(content=state["critique"]),
        ]
        content = state["content"] if "content" in state else []
        response = self.model.invoke(messages)
        content = content + self.tool_call(response)
        return {"content": content}

    def check_revisions(self, state: AgentState):
        print(
            f"CHECKING REVISIONS...{state['max_revisions']}, {state['revision_number']}"
        )
        return state["revision_number"] < state["max_revisions"]

    def invoke(self, query, thread):
        result = self.graph.invoke({"task": query}, thread)
        return result["draft"]

    def tool_call(self, response):
        tool_results = []
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                if "topic" in tool_args:
                    if tool_args["topic"] not in ["general", "finance", "news"]:
                        tool_args["topic"] = "general"
                if tool_name in self.tools:
                    # print(f"Calling tool {tool_name} with args {tool_args}")
                    result = self.tools[tool_name].invoke(tool_args)
                    if "results" in result:
                        for r in result["results"]:
                            if "content" in r:
                                tool_results.append(r["content"])
                            elif "message" in r:
                                tool_results.append(r["message"])
        return tool_results


class Queries(BaseModel):
    queries: list[str]


class ChatAgent:
    def __init__(self, bot: Agent):
        self.bot = bot
        self.thread = {"configurable": {"thread_id": str(uuid4())}}

    def invoke(self, query):
        return self.bot.invoke(query, self.thread)


PLAN_PROMPT = """
You are an expert writer tasked with writing a high level outline of an essay.
Write an outline for the user provided topic, The outline should contain the structure and topic headlines without containing any actual material.
Give a structured outline along with any relevant notes or instructions.
You don't call any tool. You just generate the outline.
"""
RESEARCH_PLAN_PROMPT = """
You are an expert researcher tasked with finding relevant information for writing an essay on the user provided topic.
Generate a list of maximum 3 search tool calls that will gather all the relevant information required.
Keep the topic of the tool call one of these three general, finance or news.
"""
GENERATE_REPORT_PROMPT = """
You are an essay assistant tasked with generating an essay on the user provided topic.
Use the high level outline of the essay to generate the essay and the relevant information gathered from the search queries, to create a well structured and informed essay.
The essay must have technical depth and use simple language. The sentences should not be long and complex.
The audience for this essay is a undergraduate student. Here is the relevant information below.
Don't generate any tool calls, only generate essay with formatting in html.

---

{content}

Output should be a well structured and informative essay.
"""
REFLECTION_PROMPT = """
You are a professor at University of California, Berkeley grading the generated essay.
Generate critique and recommendations for improvement.
Provide detailed recommendation for improvement including word flow, sentence length, essay structure and content depth.
"""
CRITIQUE_PROMPT = """You are a researcher charged with providing information that can \
be used when making any requested revisions (as outlined below). \
Generate a list of search queries that will gather any relevant information. Only generate 3 search tool calls max."""
load_dotenv()
memory = InMemorySaver()
toolTavilySearch = TavilySearch(max_results=2)
model = ChatOllama(
    model="gpt-oss:20b-cloud", max_tokens=1024, temperature=0.1, max_retries=2
)
bot = Agent(model, [toolTavilySearch], checkpointer=memory)

chat = ChatAgent(bot)
file_content = chat.invoke("delhi pollution rise in the last century")
file_name = "report.html"
with open(file_name, "w", encoding="utf-8") as file:
    file.write(file_content)
