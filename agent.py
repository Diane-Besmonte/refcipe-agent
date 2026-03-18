import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pprint import pprint
from pydantic import BaseModel

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    raise ValueError("API key not found. Please set the OPENAI_API_KEY environment variable.")

# FOUNDATIONAL MODELS
model = init_chat_model("gpt-5-nano", api_key=api_key)

# response = model.invoke("What is the capital of the Philippines?")

# print(response.content)

# --- Initialize and Invoking Agents
from langchain.agents import create_agent
from langchain.messages import HumanMessage

# agent = create_agent(model=model)

# response = agent.invoke(
#     { "messages": [HumanMessage(content="What is the capital of Germany?")]}
# )

# print(response['messages'][-1].content)

# --- System Prompts
# Prompt ver. 1
# system_prompt = "You are a science fiction writer, create a capital city at the users request."

# Prompt ver. 2
# system_prompt = """"
# You are a science fiction writer, create a capital city at the users request.

# User: What is the capital of the Earth?
# Scifi Writer: Earthodics

# User: What is the capital of Uranus?
# Scifi Writer: Uranusia
# """

# Prompt ver. 3
# system_prompt = """"
# You are a science fiction writer, create a capital city at the users request.

# Please keep to the below structure.

# Name: The name of the capital city
# Location: Where is it based
# Vibe: 2-3 words to describe its vibe
# Economy: main industries
# """

# class CapitalInfo(BaseModel):
#     name: str
#     location: str
#     vibe: str
#     economy: str

# scifi_agent = create_agent(
#     model=model,
#     system_prompt=system_prompt,
#     response_format=CapitalInfo
# )

# response = scifi_agent.invoke(
#     { "messages": [HumanMessage(content="What is the capital of the Moon?")]}
# )

# # print(response['messages'][-1].content)
# print(response["structured_response"])
# pprint(response)

# TOOLS
from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

# # version 1
# @tool
# def square_root(x: float) -> float:
#     """Calculate the square root of a number"""
#     return x ** 0.5

# # # version 2
# # @tool("square_root")
# # def tool1(x: float) -> float:
# #     """Calculate the square root of a number"""
# #     return x ** 0.5

# # version 3
# # @tool("square_root", description="Calculate the square root of a number")
# # def tool2(x: float) -> float:
# #     return x ** 0.5

# agent = create_agent(
#     model=model,
#     tools=[square_root],
#     system_prompt="You are an arithmetic wizard, Use your tools to calculate the square root and square of any number.",
# )

# question = HumanMessage(content="What is the square root of 467?")

# response = agent.invoke(
#     {"messages": [question]}
# )

# print(response['messages'])
# print(response['messages'][1].tool_calls)

# --- Use Web Search Tavily Tool
# tavily_api_key = os.getenv("TAVILY_API_KEY")

# tavily_client = TavilyClient(api_key=tavily_api_key)

# @tool
# def web_search(query: str) -> Dict[str, Any]:
#     """Search the web for information"""
#     return tavily_client.search(query)
    
    
# agent = create_agent(
#     model=model,
#     tools=[web_search]
# )

# question = HumanMessage(content="Who is the current mayor of San Francisco?")

# response = agent.invoke(
#     {"messages": [question]}
# )

# print(response["messages"][-1].content)

# # SHORT-TERM MEMORY
# from langgraph.checkpoint.memory import InMemorySaver

# agent = create_agent(
#     model=model,
#     checkpointer=InMemorySaver()
# )
# question = HumanMessage(content="Hi my name is Dev and my favorite color is sky blue and my favorite food is burger.")
# # question = HumanMessage(content="What's my name and my favorite color?")
# config = {"configurable": {"thread_id": "1"}}

# response = agent.invoke(
#     {"messages": [question]},
#     config
# )

# pprint(response)

# question = HumanMessage(content="What's my name and my favorite color?")
# config = {"configurable": {"thread_id": "1"}}

# response = agent.invoke(
#     {"messages": [question]},
#     config
# )

# pprint(response)

# MULTIMODAL MESSAGES
from PIL import Image
from io import BytesIO
import base64

image_path = "food.png"

image = Image.open(image_path)

buffered = BytesIO()
image.save(buffered, format="PNG")  # Save the image as a PNG in the BytesIO object
image_bytes = buffered.getvalue()

image_base64 = base64.b64encode(image_bytes).decode("utf-8")

agent = create_agent(
    model=model
)

# print(image_base64)
multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Can you identify and list the names of the foods shown in the image?"},
    {"type": "image", "base64": image_base64, "mime_type": "image/png"}
])

response = agent.invoke(
    {"messages": [multimodal_question]}
)

print(response["messages"][-1].content)