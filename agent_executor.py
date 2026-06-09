import asyncio
import json

from a2a.server.agent_execution import AgentExecutor

from ml_agent import process_query

# --------------------------------------------------
# MCP TOOL IMPORTS
# --------------------------------------------------

from tools import (
    model_recommendation_tool,
    experiment_planner_tool,
    feature_engineering_tool,
)

# --------------------------------------------------
# ML AGENT EXECUTOR
# --------------------------------------------------

class MLAgentExecutor(AgentExecutor):

    async def execute(
        self,
        context,
        event_queue
    ):

        try:

            # --------------------------------------
            # USER QUERY
            # --------------------------------------

            user_query = str(
                context.request.message.parts[0].text
            )

            print(
                f"\nReceived Query:\n{user_query}"
            )

            # --------------------------------------
            # TOOL SELECTION
            # --------------------------------------

            selected_tool = process_query(
                user_query
            )

            tool_name = selected_tool.get(
                "tool_name"
            )

            tool_input = selected_tool.get(
                "tool_input"
            )

            # --------------------------------------
            # TOOL EXECUTION
            # --------------------------------------

            if tool_name == "model_recommendation_tool":

                result = await model_recommendation_tool(
                    tool_input
                )

            elif tool_name == "experiment_planner_tool":

                result = await experiment_planner_tool(
                    tool_input
                )

            elif tool_name == "feature_engineering_tool":

                result = await feature_engineering_tool(
                    tool_input
                )

            else:

                result = {
                    "error":
                    f"Unknown Tool {tool_name}"
                }

            # --------------------------------------
            # SEND RESULT
            # --------------------------------------

            print(
                "\nTool Result:\n"
            )

            print(result)

            # A2A event publishing
            # will be added later

            await event_queue.put(result)

        except Exception as e:

            print(
                f"Executor Error: {e}"
            )

            await event_queue.put(
                {
                    "error": str(e)
                }
            )

    # --------------------------------------------------
    # CANCEL TASK
    # --------------------------------------------------

    async def cancel(
        self,
        context,
        event_queue
    ):

        await event_queue.put(
            {
                "status":
                "cancelled"
            }
        )