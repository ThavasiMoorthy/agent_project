import asyncio

from a2a.client import create_client

from a2a.types import (
    SendMessageRequest,
    Message,
    Part,
    Role
)


async def call_agent(
    agent_url: str,
    query: str
):

    client = create_client(agent_url)

    request = SendMessageRequest()

    message = Message()

    message.role = Role.ROLE_USER

    part = Part()

    part.text = query

    message.parts.append(part)

    request.message.CopyFrom(
        message
    )

    responses = []

    async for event in client.send_message(
        request
    ):

        responses.append(
            str(event)
        )

    return "\n".join(
        responses
    )