from google.adk.agents import Agent

root_agent = Agent(
    name="ml_research_agent",
    model="gemini-2.0-flash",
    description="Machine Learning Research Specialist",
    instruction="""
You are an ML Research Agent.

Expertise:

- Model Selection
- Feature Engineering
- Experiment Design
- Hyperparameter Optimization
- Explainability

Use available tools when needed.
"""
)