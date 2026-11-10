import asyncio

import pytest

from meshagent.agents.dataset_thread_ownership import DatasetThreadOwnership
from meshagent.agents.dataset_thread_ownership_test import _Datasets
from meshagent.agents.messages import (
    AGENT_MESSAGE_THREAD_CLOSE,
    AGENT_MESSAGE_THREAD_DELETE,
    AGENT_MESSAGE_THREAD_LIST,
    AGENT_MESSAGE_THREAD_OPEN,
    AGENT_MESSAGE_THREAD_RENAME,
    AGENT_MESSAGE_TURN_START,
    AgentTextContent,
    CloseThread,
    DeleteThread,
    ListThreads,
    OpenThread,
    RenameThread,
    TurnStart,
)
from meshagent.agents.process import ChannelParticipant, Message, ParticipantInfo
from meshagent.agents.process_test import _ThreadCreatingSupervisor, _ThreadParticipant
from meshagent.agents.thread_ownership import SqliteThreadOwnership
from meshagent.agents.thread_ownership_test import _ListedRepository
from meshagent.agents.thread_storage import ThreadListEntry, ThreadListPage


class _LegacyRepository(_ListedRepository):
    def __init__(self, ownership: SqliteThreadOwnership | DatasetThreadOwnership):
        super().__init__()
        self.ownership = ownership

    async def get_thread_owner(self, *, path: str) -> str | None:
        return await self.ownership.get_thread_owner(path=path)

    async def claim_thread_owner(self, *, path: str, owner_id: str) -> None:
        await self.ownership.claim_thread_owner(path=path, owner_id=owner_id)


@pytest.fixture(params=["sqlite", "dataset"])
def repository_factory(request, tmp_path):
    if request.param == "sqlite":
        return lambda: _LegacyRepository(SqliteThreadOwnership(tmp_path / "owners.db"))
    client = _Datasets()
    return lambda: _LegacyRepository(
        DatasetThreadOwnership(client=client, namespace=["threads"])
    )


def _supervisor(repository):
    supervisor = _ThreadCreatingSupervisor(thread_isolation="participant")
    supervisor._thread_storage_repository = repository
    return supervisor


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_first_legacy_open_persists_owner_before_use_and_across_restart(
    repository_factory, resume
):
    repository = repository_factory()
    supervisor = _supervisor(repository)
    owner = _ThreadParticipant(name="Any first requester", participant_id="first")
    payload = (
        TurnStart(
            type=AGENT_MESSAGE_TURN_START,
            thread_id="legacy-private",
            content=[AgentTextContent(type="text", text="resume")],
        )
        if resume
        else OpenThread(type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private")
    )
    await supervisor.start()
    try:
        await supervisor.route(Message(sender=owner, data=payload))
        assert await repository.get_thread_owner(path="legacy-private") == owner.id
        assert len(supervisor.created_processes) == 1
        assert supervisor.thread_namespace(thread_id="legacy-private") == owner.id
    finally:
        await supervisor.stop()

    # Recreate both the repository and supervisor, retaining only durable storage.
    restarted = _supervisor(repository_factory())
    await restarted.start()
    try:
        for participant_id, expected_processes in [("other", 0), ("first", 1)]:
            participant = _ThreadParticipant(
                name="Any first requester", participant_id=participant_id
            )
            await restarted.route(
                Message(
                    sender=participant,
                    data=OpenThread(
                        type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                    ),
                )
            )
            assert len(restarted.created_processes) == expected_processes
            page = await restarted.list_threads(
                list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST),
                sender=participant,
            )
            assert [entry.path for entry in page.threads] == (
                ["legacy-private"] if participant_id == "first" else []
            )
            record = ChannelParticipant(
                channel_id=1, participant=ParticipantInfo.from_participant(participant)
            )
            restarted._participants_by_client_id[record.key] = record
            assert restarted.can_receive_thread_events(
                channel_id=1,
                participant_id=participant_id,
                thread_id="legacy-private",
            ) == (participant_id == "first")
    finally:
        await restarted.stop()


@pytest.mark.asyncio
async def test_legacy_listing_and_event_subscription_do_not_claim(repository_factory):
    repository = repository_factory()
    supervisor = _supervisor(repository)
    caller = _ThreadParticipant(name="Caller", participant_id="caller")
    page = await supervisor.list_threads(
        list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST), sender=caller
    )
    record = ChannelParticipant(
        channel_id=1, participant=ParticipantInfo.from_participant(caller)
    )
    supervisor._participants_by_client_id[record.key] = record
    assert page.total == 0 and page.threads == []
    assert not supervisor.can_receive_thread_events(
        channel_id=1, participant_id=caller.id, thread_id="legacy-private"
    )
    assert await repository.get_thread_owner(path="legacy-private") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        CloseThread(type=AGENT_MESSAGE_THREAD_CLOSE, thread_id="legacy-private"),
        DeleteThread(type=AGENT_MESSAGE_THREAD_DELETE, thread_id="legacy-private"),
        RenameThread(
            type=AGENT_MESSAGE_THREAD_RENAME, thread_id="legacy-private", name="rename"
        ),
    ],
)
async def test_legacy_management_does_not_claim(repository_factory, payload):
    repository = repository_factory()
    supervisor = _supervisor(repository)
    result = await supervisor._ensure_thread_access_for_message(
        thread_id="legacy-private",
        message=Message(
            sender=_ThreadParticipant(name="Caller", participant_id="caller"),
            data=payload,
        ),
    )
    assert result is not None and result.code == "thread_not_available"
    assert await repository.get_thread_owner(path="legacy-private") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["read", "list", "claim", "unpersisted"])
async def test_failed_legacy_lookup_or_claim_never_opens_thread(failure):
    class BrokenRepository(_ListedRepository):
        async def get_thread_owner(self, *, path):
            if failure == "read":
                raise OSError("ownership unavailable")
            return None

        async def list_threads(self, **kwargs):
            if failure == "list":
                raise OSError("catalog unavailable")
            return await super().list_threads(**kwargs)

        async def claim_thread_owner(self, **kwargs):
            if failure != "unpersisted":
                raise OSError("ownership unavailable")

    supervisor = _supervisor(BrokenRepository())
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=_ThreadParticipant(name="Caller", participant_id="caller"),
                data=OpenThread(
                    type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                ),
            )
        )
        assert not supervisor.created_processes
        assert supervisor.thread_namespace(thread_id="legacy-private") is None
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_competing_sqlite_legacy_opens_have_one_durable_owner(tmp_path):
    supervisors = [
        _supervisor(_LegacyRepository(SqliteThreadOwnership(tmp_path / "owners.db")))
        for _ in range(2)
    ]
    await asyncio.gather(*(supervisor.start() for supervisor in supervisors))
    try:
        await asyncio.gather(
            *(
                supervisor.route(
                    Message(
                        sender=_ThreadParticipant(
                            name="Same name", participant_id=str(i)
                        ),
                        data=OpenThread(
                            type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                        ),
                    )
                )
                for i, supervisor in enumerate(supervisors)
            )
        )
        owner = await SqliteThreadOwnership(tmp_path / "owners.db").get_thread_owner(
            path="legacy-private"
        )
        assert owner in {"0", "1"}
        assert [len(s.created_processes) for s in supervisors] == (
            [1, 0] if owner == "0" else [0, 1]
        )
    finally:
        await asyncio.gather(*(supervisor.stop() for supervisor in supervisors))


@pytest.mark.asyncio
@pytest.mark.parametrize("corruption", ["malformed", "conflicting"])
async def test_invalid_dataset_claims_are_not_replaced_by_legacy_fallback(corruption):
    client = _Datasets()
    ownership = DatasetThreadOwnership(client=client, namespace=["threads"])
    await ownership.claim_thread_owner(path="legacy-private", owner_id="original")
    key = next(iter(client.tables))
    if corruption == "malformed":
        client.tables[key] = client.tables[key].slice(0, 0)
    else:
        client.tables[(key[0], key[1] + "_conflict")] = client.tables[key]
    original_records = {key: table.to_pylist() for key, table in client.tables.items()}
    supervisor = _supervisor(_LegacyRepository(ownership))
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=_ThreadParticipant(name="Caller", participant_id="caller"),
                data=OpenThread(
                    type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                ),
            )
        )
        assert not supervisor.created_processes
        assert supervisor.thread_namespace(thread_id="legacy-private") is None
        assert {
            key: table.to_pylist() for key, table in client.tables.items()
        } == original_records
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("advances", [False, True])
async def test_legacy_lookup_requires_matching_catalog_entry_and_progress(advances):
    class PagedRepository(_ListedRepository):
        async def list_threads(self, *, limit=20, offset=0):
            if offset == 1 and advances:
                return await super().list_threads(limit=limit, offset=0)
            return ThreadListPage(
                threads=[
                    ThreadListEntry(
                        path="other", name="Other", created_at="", modified_at=""
                    )
                ],
                total=2,
                limit=limit,
                offset=0,
            )

    repository = PagedRepository()
    supervisor = _supervisor(repository)
    result = await supervisor._ensure_thread_access_for_message(
        thread_id="legacy-private",
        message=Message(
            sender=_ThreadParticipant(name="Caller", participant_id="caller"),
            data=OpenThread(type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"),
        ),
    )
    assert (result is None) == advances
    assert await repository.get_thread_owner(path="legacy-private") == (
        "caller" if advances else None
    )
