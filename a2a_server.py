from fastapi import FastAPI

from a2a.types import (
    AgentCard,
    AgentSkill,
    AgentCapabilities,
    AgentProvider
)

from a2a.server.routes.agent_card_routes import (
    create_agent_card_routes
)

from a2a.server.routes.rest_routes import (
    create_rest_routes
)

from a2a.server.routes.fastapi_routes import (
    add_a2a_routes_to_fastapi
)

from a2a.server.tasks.inmemory_task_store import (
    InMemoryTaskStore
)

from a2a.server.request_handlers.default_request_handler import (
    LegacyRequestHandler
)

from agent_executor import MLAgentExecutor


# =====================================================
# APP
# =====================================================

app = FastAPI(
    title="ML Research Agent"
)

# =====================================================
# PROVIDER
# =====================================================

provider = AgentProvider()

provider.url = "http://localhost:8000"

provider.organization = (
    "Research Assistant Ecosystem"
)

# =====================================================
# CAPABILITIES
# =====================================================

capabilities = AgentCapabilities()

capabilities.streaming = True

capabilities.push_notifications = True

capabilities.extended_agent_card = False

# =====================================================
# SKILLS
# =====================================================

skill_1 = AgentSkill()

skill_1.id = "model_recommendation"

skill_1.name = "Model Recommendation"

skill_1.description = (
    "Recommend ML models"
)

skill_2 = AgentSkill()

skill_2.id = "experiment_planning"

skill_2.name = "Experiment Planning"

skill_2.description = (
    "Generate ML experiment plans"
)

skill_3 = AgentSkill()

skill_3.id = "feature_engineering"

skill_3.name = "Feature Engineering"

skill_3.description = (
    "Feature engineering guidance"
)

# =====================================================
# AGENT CARD
# =====================================================

agent_card = AgentCard()

agent_card.name = (
    "ML Research Agent"
)

agent_card.description = (
    "Machine Learning Research Specialist"
)

agent_card.version = "1.0.0"

agent_card.provider.CopyFrom(
    provider
)

agent_card.capabilities.CopyFrom(
    capabilities
)

agent_card.skills.extend(
    [
        skill_1,
        skill_2,
        skill_3
    ]
)

# =====================================================
# TASK STORE
# =====================================================

task_store = InMemoryTaskStore()

# =====================================================
# EXECUTOR
# =====================================================

executor = MLAgentExecutor()

# =====================================================
# REQUEST HANDLER
# =====================================================

handler = LegacyRequestHandler(
    agent_executor=executor,
    task_store=task_store,
    agent_card=agent_card
)

# =====================================================
# ROUTES
# =====================================================

agent_card_routes = (
    create_agent_card_routes(
        agent_card
    )
)

rest_routes = (
    create_rest_routes(
        request_handler=handler
    )
)

# =====================================================
# REGISTER A2A ROUTES
# =====================================================

add_a2a_routes_to_fastapi(
    app,
    agent_card_routes=agent_card_routes,
    rest_routes=rest_routes
)

# =====================================================
# HEALTH
# =====================================================

@app.get("/")
async def health():

    return {
        "agent":
        "ML Research Agent",

        "status":
        "running"
    }