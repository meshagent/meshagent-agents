import copy

import pytest

from meshagent.agents.messages import (
    AGENT_MESSAGE_THREAD_START,
    AGENT_MESSAGE_TURN_START,
    StartThread,
    TurnStart,
    scrub_agent_message_for_storage,
)


@pytest.mark.parametrize(
    "message_type", [AGENT_MESSAGE_THREAD_START, AGENT_MESSAGE_TURN_START]
)
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "headers",
    [
        {"aUtHoRiZaTiOn": "Bearer account-token", "X-Client": "keep"},
        [
            {"name": "AUTHORIZATION", "value": "Bearer account-token"},
            {"name": "X-Client", "value": "keep"},
        ],
    ],
)
def test_storage_redacts_mcp_credentials_without_mutating_live_message(
    message_type, legacy, headers
):
    server = {
        "server_label": "mcp",
        "server_url": "https://api.example/proxy-request",
        "authorization": "msp1.capability",
        "headers": headers,
    }
    data = {"type": message_type, "thread_id": "thread"}
    if legacy:
        data["toolkits"] = {
            "mcp": {"client_options": {"servers": [server], "other_option": True}}
        }
    else:
        data["mcp"] = {"servers": [server]}
    cls = StartThread if message_type == AGENT_MESSAGE_THREAD_START else TurnStart
    message = cls.model_validate(data)
    before = copy.deepcopy(message.model_dump())
    stored = scrub_agent_message_for_storage(message)
    assert "account-token" not in stored.model_dump_json()
    assert "msp1.capability" not in stored.model_dump_json()
    assert "keep" in stored.model_dump_json()
    assert "https://api.example/proxy-request" in stored.model_dump_json()
    assert message.model_dump() == before
    assert scrub_agent_message_for_storage(stored) is stored


@pytest.mark.parametrize(
    "servers",
    [
        None,
        [],
        [
            {
                "server_label": "mcp",
                "server_url": "https://mcp.example.com",
                "use_proxy_secret": "secret",
            }
        ],
    ],
)
@pytest.mark.parametrize(
    "message_type", [AGENT_MESSAGE_THREAD_START, AGENT_MESSAGE_TURN_START]
)
def test_storage_redacts_legacy_proxy_options_with_or_without_servers(
    servers, message_type
):
    options = {
        "meshagent_proxy_config": {
            "api_url": "https://api.example.com",
            "api_key": "account-token",
            "user": "owner",
        },
        "other_option": True,
    }
    if servers is not None:
        options["servers"] = servers
    cls = StartThread if message_type == AGENT_MESSAGE_THREAD_START else TurnStart
    message = cls.model_validate(
        {
            "type": message_type,
            "thread_id": "thread",
            "toolkits": {"mcp": {"client_options": options}},
        }
    )
    before = copy.deepcopy(message.model_dump())
    stored = scrub_agent_message_for_storage(message)
    assert "account-token" not in stored.model_dump_json()
    assert stored.toolkits["mcp"].client_options["other_option"] is True
    assert message.model_dump() == before
