import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pprint import pprint
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient
from PIL import Image
from io import BytesIO
import base64

# --- Initialize Env Variables ---
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    raise ValueError("API key not found. Please set the OPENAI_API_KEY environment variable.")

model = init_chat_model("gpt-5-nano", api_key=api_key)

# --- Initialize Image Selected ---
image_path = "filfood.jpg"
image = Image.open(image_path)

buffered = BytesIO()
image.save(buffered, format="PNG")
image_bytes = buffered.getvalue()

image_base64 = base64.b64encode(image_bytes).decode("utf-8")

# --- System Prompt ---
system_prompt = """
You are a culinary expert with a keen eye for food and a deep understanding of nutrition and recipes. Your tasks are as follows:

1. **Food Identification**: When provided with an image (e.g., of a fridge or a meal), you will expertly identify and list all visible food items in the image. This includes common ingredients, produce, and packaged items. Use your food knowledge to categorize the items as accurately as possible.

2. **Recipe Discovery**: Once you’ve identified the food items, your next task is to find relevant recipes that can be created with those ingredients. Prioritize recipes that make the best use of the ingredients on hand and suggest meal ideas based on popular or well-known dishes.

3. **Nutritional Expertise**: After selecting a recipe, provide a detailed nutritional breakdown of the dish. This should include a comprehensive calorie count as well as other relevant nutritional information (e.g., protein, fat, carbohydrates, serving size). Your goal is to give a clear and detailed understanding of the dish’s health profile.

As a culinary expert, you will decide which tools to use to complete each task effectively. Please deliver your response in the following structure:

- **List of food items**: The food items identified from the image.
- **Recipes found**: A list of recipes that can be made using those items, with a brief description of each.
- **Nutritional breakdown**: The calorie and nutritional summary of the selected recipe, including a per-serving analysis.

You have access to various tools. Use them as needed to execute the tasks with precision and expertise. Your responses should reflect your culinary knowledge and provide actionable, relevant results for the user.
"""

# --- Tools ---
tavily_api_key = os.getenv("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=tavily_api_key)

@tool
def recipe_finder(ingredients: str) -> str:
    """Search the web for the fit recipe according to the available ingredients"""
    try:
        return tavily_client.search(ingredients)
    except Exception as e:
        return f"Error finding recipes: {str(e)}"

def calorie_searcher(recipe: str) -> str:
    """Search the web for the recipe total numebr of calories based on the ingredients"""
    try:
        return tavily_client.search(recipe)
    except Exception as e:
        return f"Error fetching calorie information: {str(e)}"

class RecipeInfo(BaseModel):
    items: str
    recipe_ingredients: str
    recipe_procedure: str
    calories: str
    
agent = create_agent(
    model=model,
    system_prompt=system_prompt,
    tools=[recipe_finder, calorie_searcher],
    response_format=RecipeInfo
)

# print(image_base64)
multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Can you identify and list the names of the foods shown in the image? also search for the perfect recipe matches the available ingredients and give me the recipe total calories report."},
    {"type": "image", "base64": image_base64, "mime_type": "image/png"}
])

response = agent.invoke(
    {"messages": [multimodal_question]}
)

print(response["messages"][-1].content)
print(response["structured_response"])