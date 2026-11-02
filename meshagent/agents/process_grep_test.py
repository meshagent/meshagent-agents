from unittest.mock import AsyncMock

import pytest

from meshagent.agents.process import AgentSupervisor
from meshagent.agents.thread_storage import ThreadListEntry, ThreadListPage
from meshagent.api import bounded_regex, Participant
from meshagent.api.bounded_regex import RegexLimitError
from meshagent.api.messaging import JsonContent
from meshagent.tools import ToolContext


@pytest.mark.asyncio
async def test_supervisor_grep_bounds_regex_and_preserves_errors(monkeypatch):
    monkeypatch.setattr(bounded_regex, "_TIMEOUT_SECONDS", 0.25)
    supervisor = AgentSupervisor()
    page = ThreadListPage(
        threads=[
            ThreadListEntry("a" * 128 + "!", "thread/path", "created", "modified")
        ],
        total=1,
        offset=0,
        limit=200,
    )
    monkeypatch.setattr(supervisor, "list_threads", AsyncMock(return_value=page))
    toolkit = supervisor._make_thread_list_toolkit()
    context = ToolContext(caller=Participant(id="caller", attributes={}))
    with pytest.raises(RegexLimitError, match="time limit"):
        await toolkit.invoke(
            context=context,
            name="grep_thread_list",
            input=JsonContent(json={"pattern": r"(a+)+$"}),
        )
    invalid = await toolkit.invoke(
        context=context,
        name="grep_thread_list",
        input=JsonContent(json={"pattern": "["}),
    )
    assert invalid.json["error"] == "invalid_regex_pattern"
    result = await toolkit.invoke(
        context=context,
        name="grep_thread_list",
        input=JsonContent(json={"pattern": "PATH"}),
    )
    assert result.json["total_matches"] == 1
    assert result.json["threads"][0]["path"] == "thread/path"
