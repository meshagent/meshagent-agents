import pytest

from meshagent.agents.messages import (
    AGENT_MESSAGE_THREAD_LIST,
    AGENT_MESSAGE_TURN_START,
    AgentTextContent,
    ListThreads,
    TurnStart,
)
from meshagent.agents.process import Message
from meshagent.agents.process_test import (
    _ThreadCreatingSupervisor,
    _ThreadParticipant,
)
from meshagent.agents.thread_storage import (
    NoopThreadStorageRepository,
    ThreadListEntry,
    ThreadListPage,
)


@pytest.mark.asyncio
async def test_unknown_thread_is_not_adopted_by_first_caller():
    supervisor = _ThreadCreatingSupervisor(thread_isolation="participant")
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=_ThreadParticipant(name="Owner", participant_id="attacker"),
                data=TurnStart(
                    type=AGENT_MESSAGE_TURN_START,
                    thread_id="legacy-private",
                    content=[AgentTextContent(type="text", text="read history")],
                ),
            )
        )
        assert supervisor.created_processes == []
        assert supervisor.thread_namespace(thread_id="legacy-private") is None
    finally:
        await supervisor.stop()


class _ListedRepository(NoopThreadStorageRepository):
    async def list_threads(self, *, limit=20, offset=0):
        entries = [
            ThreadListEntry(
                path="legacy-private",
                name="Private preview",
                created_at="",
                modified_at="",
            )
        ]
        return ThreadListPage(
            threads=entries[offset : offset + limit],
            total=len(entries),
            offset=offset,
            limit=limit,
        )


@pytest.mark.asyncio
async def test_unknown_owner_thread_metadata_is_hidden():
    supervisor = _ThreadCreatingSupervisor(thread_isolation="participant")
    supervisor._thread_storage_repository = _ListedRepository()
    page = await supervisor.list_threads(
        list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST),
        sender=_ThreadParticipant(name="Owner", participant_id="attacker"),
    )
    assert page.threads == []
    assert page.total == 0


class _NewThreadSupervisor(_ThreadCreatingSupervisor):
    async def create_thread_id(self, *, start_thread, sender):
        return "new-thread"


@pytest.mark.asyncio
async def test_start_claims_owner_before_use_and_mutable_name_cannot_impersonate():
    from meshagent.agents.messages import AGENT_MESSAGE_THREAD_START, StartThread
    from meshagent.agents.process_test import _wait_for

    supervisor = _NewThreadSupervisor(thread_isolation="participant")
    owner = _ThreadParticipant(name="", participant_id="owner-id")
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=owner,
                data=StartThread(
                    type=AGENT_MESSAGE_THREAD_START,
                    content=[AgentTextContent(type="text", text="hello")],
                ),
            )
        )
        assert (
            await supervisor.thread_storage_repository.get_thread_owner(
                path="new-thread"
            )
            == owner.id
        )
        await _wait_for(lambda: len(supervisor.created_processes[0].received) == 1)
        process = supervisor.created_processes[0]
        owner._attributes["name"] = "renamed"
        for participant in [
            _ThreadParticipant(name="renamed", participant_id="attacker"),
            owner,
        ]:
            await supervisor.route(
                Message(
                    sender=participant,
                    data=TurnStart(
                        type=AGENT_MESSAGE_TURN_START,
                        thread_id="new-thread",
                        content=[AgentTextContent(type="text", text="follow-up")],
                    ),
                )
            )
        await _wait_for(lambda: len(process.received) == 2)
        assert [message.sender.id for message in process.received] == [
            owner.id,
            owner.id,
        ]
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_failed_claim_never_announces_or_starts_thread():
    from meshagent.agents.messages import (
        AGENT_MESSAGE_THREAD_START,
        StartThread,
        TurnStartRejected,
        ThreadCreated,
        ThreadStarted,
    )
    from meshagent.agents.process_test import _RecordingChannel, _wait_for

    class BrokenRepository(NoopThreadStorageRepository):
        async def claim_thread_owner(self, *, path, owner_id):
            raise OSError("storage unavailable")

    supervisor = _NewThreadSupervisor(thread_isolation="participant")
    supervisor._thread_storage_repository = BrokenRepository()
    channel = _RecordingChannel()
    supervisor.add_channel(channel)
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=_ThreadParticipant(name="Owner", participant_id="owner"),
                data=StartThread(
                    type=AGENT_MESSAGE_THREAD_START,
                    content=[AgentTextContent(type="text", text="hello")],
                ),
            )
        )
        await _wait_for(
            lambda: any(isinstance(m.data, TurnStartRejected) for m in channel.received)
        )
        assert not any(
            isinstance(m.data, (ThreadCreated, ThreadStarted)) for m in channel.received
        )
        assert not supervisor.created_processes
        assert not supervisor._pending_thread_metadata_tasks
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_empty_identity_cannot_create_backend_thread():
    from meshagent.agents.messages import AGENT_MESSAGE_THREAD_START, StartThread

    class NeverCreate(_ThreadCreatingSupervisor):
        async def create_thread_id(self, **kwargs):
            pytest.fail("missing identity reached backend")

    supervisor = NeverCreate(thread_isolation="participant")
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=_ThreadParticipant(name="Named", participant_id=""),
                data=StartThread(type=AGENT_MESSAGE_THREAD_START),
            )
        )
        assert not supervisor.created_processes
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_durable_owner_survives_restart_and_rejects_reassignment(tmp_path):
    import asyncio
    from meshagent.agents.thread_ownership import SqliteThreadOwnership

    path = tmp_path / "owners.sqlite3"
    store = SqliteThreadOwnership(path)
    outcomes = await asyncio.gather(
        store.claim_thread_owner(path="thread", owner_id="owner-a"),
        store.claim_thread_owner(path="thread", owner_id="owner-b"),
        return_exceptions=True,
    )
    assert sum(result is None for result in outcomes) == 1
    restarted = SqliteThreadOwnership(path)
    owner = await restarted.get_thread_owner(path="thread")
    assert owner in {"owner-a", "owner-b"}
    with pytest.raises(Exception):
        await restarted.claim_thread_owner(path="thread", owner_id=owner)
    assert await restarted.get_thread_owner(path="thread") == owner
    assert await restarted.get_thread_owner(path="unknown") is None


@pytest.mark.asyncio
async def test_restarted_supervisor_checks_persistent_owners_before_backend_access(
    tmp_path,
):
    from meshagent.agents.thread_ownership import SqliteThreadOwnership
    from meshagent.agents.messages import AGENT_MESSAGE_THREAD_OPEN, OpenThread

    db = tmp_path / "owners.sqlite3"
    await SqliteThreadOwnership(db).claim_thread_owner(path="thread", owner_id="owner")
    supervisor = _ThreadCreatingSupervisor(thread_isolation="participant")
    supervisor._thread_storage_repository = SqliteThreadOwnership(db)
    await supervisor.start()
    try:
        for participant_id in ["attacker", "owner"]:
            await supervisor.route(
                Message(
                    sender=_ThreadParticipant(
                        name="same name", participant_id=participant_id
                    ),
                    data=OpenThread(type=AGENT_MESSAGE_THREAD_OPEN, thread_id="thread"),
                )
            )
            assert len(supervisor.created_processes) == (
                1 if participant_id == "owner" else 0
            )
        assert supervisor.thread_namespace(thread_id="thread") == "owner"
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_listing_filters_before_pagination_and_total():
    class ManyThreads(NoopThreadStorageRepository):
        async def list_threads(self, *, limit=20, offset=0):
            entries = [
                ThreadListEntry(
                    path=str(n), name=f"preview-{n}", created_at="", modified_at=""
                )
                for n in range(205)
            ]
            return ThreadListPage(
                threads=entries[offset : offset + limit],
                total=len(entries),
                offset=offset,
                limit=limit,
            )

    repository = ManyThreads()
    for path in ["0", "201", "204"]:
        await repository.claim_thread_owner(path=path, owner_id="owner")
    await repository.claim_thread_owner(path="202", owner_id="attacker")
    supervisor = _ThreadCreatingSupervisor(thread_isolation="participant")
    supervisor._thread_storage_repository = repository
    page = await supervisor.list_threads(
        list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST, limit=1, offset=1),
        sender=_ThreadParticipant(name="same name", participant_id="owner"),
    )
    assert [t.path for t in page.threads] == ["201"]
    assert (page.total, page.offset, page.limit) == (3, 1, 1)
    page = await supervisor.list_threads(
        list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST), sender=None
    )
    assert page.total == 0 and page.threads == []
