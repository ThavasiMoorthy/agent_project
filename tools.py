from groq import Groq
from fastmcp import FastMCP
import os
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

mcp = FastMCP("ML Research MCP")
@mcp.tool()
async def model_recommendation_tool(
    problem_statement: str
):
    """
    Recommend suitable ML models.
    """

    prompt = f"""
You are a senior machine learning researcher.

Problem:

{problem_statement}

Recommend:

1. Suitable models
2. Why those models
3. Advantages
4. Limitations

Return structured JSON.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    return response.choices[0].message.content

@mcp.tool()
async def feature_engineering_tool(
    dataset_description: str
):

    prompt = f"""
Dataset:

{dataset_description}

Suggest:

- Missing value handling
- Feature transformations
- Encoding
- Scaling
- Feature selection

Return structured output.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    return response.choices[0].message.content


@mcp.tool()
async def experiment_planner_tool(
    research_problem: str
):

    prompt = f"""
Research Problem:

{research_problem}

Generate:

- Dataset suggestions
- Baselines
- Ablation studies
- Metrics
- Evaluation strategy

Return JSON.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    return response.choices[0].message.content

@mcp.tool()
async def hyperparameter_tool(
    model_name: str,
    problem_description: str
):
    """
    Hyperparameter recommendation.
    """

    prompt = f"""
Model:

{model_name}

Problem:

{problem_description}

Suggest:

- Hyperparameters
- Search ranges
- Search strategy

Return JSON.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    return response.choices[0].message.content

@mcp.tool()
async def explainability_tool(
    model_description: str
):

    prompt = f"""
Model:

{model_description}

Suggest explainability techniques.

Include:

- SHAP
- LIME
- Feature Importance

Return recommendations.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    return response.choices[0].message.content