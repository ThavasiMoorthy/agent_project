import os
import json
import asyncio
import httpx

from dotenv import load_dotenv
from groq import Groq

from typing import TypedDict

from langgraph.graph import StateGraph

from a2a.client import A2ACardResolver

load_dotenv()

# ==========================================================
# GROQ
# ==========================================================

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# ==========================================================
# AGENT URLS
# ==========================================================

AGENT_URLS = {
    "ML": "http://localhost:8000",
    "CV": "http://localhost:8001",
    "NLP": "http://localhost:8002"
}

# ==========================================================
# STATE
# ==========================================================

class AgentState(TypedDict):

    query: str

    agent_cards: dict

    selected_agents: list

    responses: dict

    final_response: str

# ==========================================================
# DISCOVER SINGLE AGENT
# ==========================================================

async def discover_agent(url):

    async with httpx.AsyncClient() as client:

        resolver = A2ACardResolver(
            httpx_client=client,
            base_url=url
        )

        card = await resolver.get_agent_card()

        return card

# ==========================================================
# DISCOVERY NODE
# ==========================================================

def discovery_node(state):

    cards = {}

    for agent_name, url in AGENT_URLS.items():

        try:

            card = asyncio.run(
                discover_agent(url)
            )

            cards[agent_name] = card

            print(
                f"Discovered {agent_name}"
            )

        except Exception as e:

            print(
                f"Failed to discover {agent_name}"
            )

            print(e)

    state["agent_cards"] = cards

    return state

# ==========================================================
# PLANNER NODE
# ==========================================================
def planner_node(state):

    query = state["query"]

    cards = state["agent_cards"]

    card_context = ""

    for agent_name, card in cards.items():

        try:

            skills = []

            for skill in card.skills:
                skills.append(skill.name)

            card_context += f"""

Agent Name:
{card.name}

Description:
{card.description}

Skills:
{skills}

"""

        except Exception:
            pass

    planner_prompt = f"""
You are an expert multi-agent planner.

Available Agents:

{card_context}

User Query:

{query}

Select the minimum set of agents required.

Return ONLY valid JSON.

Output format:

{{
    "required_agents": ["ML"],
    "reasoning": "Why these agents are required"
}}

Rules:
1. Return JSON only.
2. Do not use markdown.
3. Do not use ```json.
4. Do not explain before or after JSON.
5. The response must start with {{ and end with }}.
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": planner_prompt
            }
        ]
    )

    content = response.choices[0].message.content.strip()

    print("\nPlanner Response:")
    print(content)

    try:

        start = content.find("{")
        end = content.rfind("}") + 1

        json_text = content[start:end]

        result = json.loads(json_text)

        state["selected_agents"] = result.get(
            "required_agents",
            []
        )

        print(
            "\nSelected Agents:"
        )

        print(
            state["selected_agents"]
        )

    except Exception as e:

        print(
            "\nPlanner JSON Parse Error:"
        )

        print(e)

        state["selected_agents"] = ["ML"]

    return state
# ==========================================================
# EXECUTION NODE
# ==========================================================

def execution_node(state):

    query = state["query"]

    selected_agents = (
        state["selected_agents"]
    )

    responses = {}

    for agent_name in selected_agents:

        responses[
            agent_name
        ] = (
            f"Ready to send A2A request to {agent_name}"
        )

    state["responses"] = responses

    return state

# ==========================================================
# AGGREGATION NODE
# ==========================================================

def aggregation_node(state):

    responses = state["responses"]

    aggregation_prompt = f"""
You are a senior AI research architect.

User Query:

{state['query']}

Agent Responses:

{json.dumps(responses, indent=2)}

Generate a final unified response.
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":aggregation_prompt
            }
        ]
    )

    state["final_response"] = (
        response
        .choices[0]
        .message
        .content
    )

    return state

# ==========================================================
# LANGGRAPH
# ==========================================================

workflow = StateGraph(
    AgentState
)

workflow.add_node(
    "discover_agents",
    discovery_node
)

workflow.add_node(
    "planner",
    planner_node
)

workflow.add_node(
    "execute",
    execution_node
)

workflow.add_node(
    "aggregate",
    aggregation_node
)

workflow.set_entry_point(
    "discover_agents"
)

workflow.add_edge(
    "discover_agents",
    "planner"
)

workflow.add_edge(
    "planner",
    "execute"
)

workflow.add_edge(
    "execute",
    "aggregate"
)

graph = workflow.compile()

# ==========================================================
# TEST
# ==========================================================

if __name__ == "__main__":

    query = input(
        "\nAsk your research question:\n\n"
    )

    result = graph.invoke(
        {
            "query": query
        }
    )

    print("\n")
    print("=" * 60)
    print("FINAL RESPONSE")
    print("=" * 60)

    print(
        result["final_response"]
    )