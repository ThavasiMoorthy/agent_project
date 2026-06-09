from google.adk.agents import Agent

root_agent = Agent(
    name="host_agent",
    model="gemini-2.0-flash",
    description="Research Orchestrator",
    instruction="""
You are a research orchestrator.

You can:

- Discover agents
- Select agents
- Aggregate responses

Always return structured output.
"""
)