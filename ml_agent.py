import os
import json
from dotenv import load_dotenv

from groq import Groq

from google.adk.agents import Agent

load_dotenv()

# ==========================================================
# GROQ CLIENT
# ==========================================================

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# ==========================================================
# SYSTEM PROMPT
# ==========================================================

SYSTEM_PROMPT = """
You are a Machine Learning Research Agent.

Your expertise includes:

1. Machine Learning
2. Feature Engineering
3. Hyperparameter Optimization
4. Experiment Design
5. Time Series Forecasting
6. Explainable AI
7. Research Planning

Available MCP Tools:

1. model_recommendation_tool
2. experiment_planner_tool
3. feature_engineering_tool
4. hyperparameter_tool
5. explainability_tool

Your job is:

1. Understand the user's request.
2. Decide which tool should be called.
3. Return ONLY JSON.

Example:

{
  "tool_name":"model_recommendation_tool",
  "tool_input":"Crop disease classification using tabular dataset"
}
"""

# ==========================================================
# GOOGLE ADK AGENT
# ==========================================================

ml_agent = Agent(
    name="MLResearchAgent",
    description="""
    Machine Learning Research Specialist
    """
)

# ==========================================================
# TOOL ROUTER
# ==========================================================

def select_tool(user_query: str):

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"system",
                "content":SYSTEM_PROMPT
            },
            {
                "role":"user",
                "content":user_query
            }
        ]
    )

    content = response.choices[0].message.content

    try:
        return json.loads(content)

    except Exception:

        return {
            "tool_name":"model_recommendation_tool",
            "tool_input":user_query
        }

# ==========================================================
# MAIN EXECUTION
# ==========================================================

def process_query(query: str):

    selected_tool = select_tool(query)

    return selected_tool

# ==========================================================
# TEST
# ==========================================================

if __name__ == "__main__":

    query = """
    Build a machine learning solution for crop disease detection.
    """

    result = process_query(query)

    print(result)