import pytest

from meshagent.api import Participant, RoomMessage
from meshagent.api.participant import AuthenticatedIdentity
from meshagent.agents.chat_channel import (
    MessagingChatChannel,
    MESSAGING_CHAT_THREAD_SUBSCRIBE_TYPE,
)
from meshagent.agents.chat_channel_test import (
    _FakeRoom,
    _FakeIncomingMessagingStreamRequest,
    _wait_until,
)
from meshagent.agents.external_process_channel import ExternalProcessChannel
from meshagent.agents.legacy_thread_ownership_test import (
    _supervisor,
    repository_factory as repository_factory,
)
from meshagent.agents.messages import (
    AGENT_EVENT_TEXT_CONTENT_DELTA,
    AGENT_MESSAGE_THREAD_LIST,
    AGENT_MESSAGE_THREAD_OPEN,
    ListThreads,
    OpenThread,
    AgentTextContentDelta,
)
from meshagent.agents.process import ChannelParticipant, Message, ParticipantInfo
from meshagent.agents.thread_identity import participant_owns_thread, thread_owner_key
from meshagent.agents.thread_storage import ThreadListEntry
from meshagent.agents.web_participant import WebParticipant


def _authenticated(
    connection_id, *, subject="alice", kind="user", project="project", room="room"
):
    return Participant(
        id=connection_id,
        attributes={"name": "Alice"},
        authenticated_identity=AuthenticatedIdentity(
            project_id=project, subject_type=kind, subject_id=subject
        ),
        authenticated_room_name=room,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["user", "service_account"])
@pytest.mark.parametrize("legacy", [False, True])
async def test_account_retains_thread_access_after_reconnect_and_restart(
    repository_factory, kind, legacy
):
    repository = repository_factory()
    first = _authenticated("connection-1", kind=kind)
    supervisor = _supervisor(repository)
    if legacy:
        owner = thread_owner_key(first)
        assert owner is not None
        await repository.claim_thread_owner(path="legacy-private", owner_id=owner)
    else:
        await supervisor.register_new_thread(thread_id="legacy-private", sender=first)
    await supervisor.start()
    try:
        await supervisor.route(
            Message(
                sender=first,
                data=OpenThread(
                    type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                ),
            )
        )
        assert len(supervisor.created_processes) == 1
        owner = await repository.get_thread_owner(path="legacy-private")
        assert owner == thread_owner_key(first) and owner != first.id
    finally:
        await supervisor.stop()

    restarted = _supervisor(repository_factory())
    await restarted.start()
    try:
        second = _authenticated("connection-2", kind=kind)
        second._attributes["name"] = "Changed name"
        await restarted.route(
            Message(
                sender=second,
                data=OpenThread(
                    type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                ),
            )
        )
        assert len(restarted.created_processes) == 1
        assert (
            await restarted.thread_storage_repository.get_thread_owner(
                path="legacy-private"
            )
            == owner
        )
        page = await restarted.list_threads(
            list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST), sender=second
        )
        assert [entry.path for entry in page.threads] == ["legacy-private"]
        record = ChannelParticipant(
            channel_id=2, participant=ParticipantInfo.from_participant(second)
        )
        restarted._participants_by_client_id[record.key] = record
        assert restarted.can_receive_thread_events(
            channel_id=2, participant_id=second.id, thread_id="legacy-private"
        )
    finally:
        await restarted.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["user", "service_account"])
async def test_other_accounts_remain_isolated(repository_factory, kind):
    supervisor = _supervisor(repository_factory())
    first = _authenticated("connection-1")
    await supervisor.register_new_thread(thread_id="legacy-private", sender=first)
    other = _authenticated("connection-2", subject="bob", kind=kind)
    record = ChannelParticipant(
        channel_id=1, participant=ParticipantInfo.from_participant(other)
    )
    supervisor._participants_by_client_id[record.key] = record
    error = await supervisor._ensure_thread_access_for_message(
        thread_id="legacy-private",
        message=Message(
            sender=other,
            data=OpenThread(type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"),
        ),
    )
    assert error is not None and error.code == "thread_not_available"
    page = await supervisor.list_threads(
        list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST), sender=other
    )
    assert page.threads == [] and page.total == 0
    assert not supervisor.can_receive_thread_events(
        channel_id=1, participant_id=other.id, thread_id="legacy-private"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "service_account"},
        {"project": "other-authorized-project"},
        {"room": "other-authorized-room"},
    ],
)
async def test_ownership_uses_only_the_verified_account_id(repository_factory, changes):
    supervisor = _supervisor(repository_factory())
    first = _authenticated("connection-1")
    await supervisor.register_new_thread(thread_id="legacy-private", sender=first)
    # These participants have already passed transport authentication and
    # room/project authorization. That context is not an ownership component.
    reconnect = _authenticated("connection-2", **changes)
    assert thread_owner_key(reconnect) == thread_owner_key(first)
    error = await supervisor._ensure_thread_access_for_message(
        thread_id="legacy-private",
        message=Message(
            sender=reconnect,
            data=OpenThread(type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"),
        ),
    )
    assert error is None
    page = await supervisor.list_threads(
        list_threads=ListThreads(type=AGENT_MESSAGE_THREAD_LIST), sender=reconnect
    )
    assert [entry.path for entry in page.threads] == ["legacy-private"]
    record = ChannelParticipant(
        channel_id=1, participant=ParticipantInfo.from_participant(reconnect)
    )
    supervisor._participants_by_client_id[record.key] = record
    assert supervisor.can_receive_thread_events(
        channel_id=1, participant_id=reconnect.id, thread_id="legacy-private"
    )


@pytest.mark.parametrize("room", [None, "", " "])
def test_account_ownership_still_requires_authenticated_room_context(room):
    owner = _authenticated("connection-1")
    incomplete = _authenticated("connection-2", room=room)
    assert thread_owner_key(incomplete) == "connection-2"
    assert not participant_owns_thread(incomplete, thread_owner_key(owner))


def test_mutable_attributes_and_raw_participant_ids_cannot_claim_account_ownership():
    owner = _authenticated("connection-1")
    key = thread_owner_key(owner)
    for raw_id in ["connection-2", owner.authenticated_identity.subject_id, key]:
        forged = Participant(
            id=raw_id,
            attributes={
                "name": "Alice",
                "authenticated_identity": owner.authenticated_identity.model_dump(),
                "authenticated_room_name": "room",
                "meshagent.authenticated_identity": owner.authenticated_identity.model_dump(),
            },
        )
        assert not participant_owns_thread(forged, key)
    anonymous = Participant(id="anonymous-1", attributes={"name": "Alice"})
    assert thread_owner_key(anonymous) == "anonymous-1"
    assert not participant_owns_thread(
        Participant(id="anonymous-2", attributes=anonymous.attributes), "anonymous-1"
    )
    # Only the complete reserved account-key format is excluded from raw IDs.
    named_connection = Participant(id="authenticated_custom_id", attributes={})
    assert participant_owns_thread(named_connection, "authenticated_custom_id")


@pytest.mark.asyncio
async def test_recorded_connection_owner_is_not_reassigned_or_broadcast_to_account(
    repository_factory, monkeypatch
):
    repository = repository_factory()
    await repository.claim_thread_owner(path="legacy-private", owner_id="connection-1")
    supervisor = _supervisor(repository)
    first = _authenticated("connection-1")
    second = _authenticated("connection-2")
    for caller, allowed in [(first, True), (second, False)]:
        error = await supervisor._ensure_thread_access_for_message(
            thread_id="legacy-private",
            message=Message(
                sender=caller,
                data=OpenThread(
                    type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"
                ),
            ),
        )
        assert (error is None) == allowed
        record = ChannelParticipant(
            channel_id=1, participant=ParticipantInfo.from_participant(caller)
        )
        supervisor._participants_by_client_id[record.key] = record
        supervisor._thread_watchers_by_client_id[record.key] = record
    assert await repository.get_thread_owner(path="legacy-private") == first.id
    received = []
    monkeypatch.setattr(
        supervisor,
        "_send_agent_message_to_channel_participant",
        lambda *, participant, payload: received.append(participant.participant_id),
    )
    supervisor._emit_thread_updated(
        entry=ThreadListEntry(
            path="legacy-private", name="private", created_at="", modified_at=""
        ),
        sender=first,
    )
    assert received == [first.id]


@pytest.mark.asyncio
async def test_account_thread_lifecycle_reaches_only_same_account_watchers(
    repository_factory, monkeypatch
):
    supervisor = _supervisor(repository_factory())
    first = _authenticated("connection-1")
    await supervisor.register_new_thread(thread_id="legacy-private", sender=first)
    for caller in [
        first,
        _authenticated("connection-2"),
        _authenticated("connection-3", subject="bob"),
    ]:
        record = ChannelParticipant(
            channel_id=1, participant=ParticipantInfo.from_participant(caller)
        )
        supervisor._participants_by_client_id[record.key] = record
        supervisor._thread_watchers_by_client_id[record.key] = record
    received = []
    monkeypatch.setattr(
        supervisor,
        "_send_agent_message_to_channel_participant",
        lambda *, participant, payload: received.append(participant.participant_id),
    )
    supervisor._emit_thread_deleted(path="legacy-private", sender=first)
    assert set(received) == {"connection-1", "connection-2"}


def test_trusted_identity_survives_channel_snapshots_web_connections_and_ipc():
    original = _authenticated("room-connection")
    snapshot = ParticipantInfo.from_participant(original).to_participant()
    first = WebParticipant(participant=snapshot, connection_id="web-1")
    second = WebParticipant(participant=snapshot, connection_id="web-2")
    message = Message(
        sender=first,
        data=OpenThread(type=AGENT_MESSAGE_THREAD_OPEN, thread_id="legacy-private"),
    )
    restored = ExternalProcessChannel._message_from_wire(
        ExternalProcessChannel._message_to_wire(message), source=None
    ).sender
    assert restored.authenticated_identity == original.authenticated_identity
    assert (
        thread_owner_key(original)
        == thread_owner_key(restored)
        == thread_owner_key(second)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_reconnected_room_channel_replays_and_streams_only_to_same_account(
    repository_factory, stream
):
    original = _authenticated("connection-1")
    reconnected = _authenticated("connection-2")
    outsider = _authenticated("connection-3", subject="bob")
    room = _FakeRoom(participants=[reconnected, outsider], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _supervisor(repository_factory())
    await supervisor.register_new_thread(thread_id="legacy-private", sender=original)
    supervisor.add_channel(channel)
    await supervisor.start()
    streams = {}
    try:
        await _wait_until(lambda: len(supervisor._participants_by_client_id) == 2)
        channel._event_buffer_by_thread["legacy-private"] = [
            {
                "type": AGENT_EVENT_TEXT_CONTENT_DELTA,
                "thread_id": "legacy-private",
                "turn_id": "turn",
                "item_id": "item",
                "text": "secret replay",
            }
        ]
        for caller in [reconnected, outsider]:
            payload = {
                "type": AGENT_MESSAGE_THREAD_OPEN,
                "thread_id": "legacy-private",
                "load": False,
            }
            if stream:
                request = _FakeIncomingMessagingStreamRequest(
                    stream_id=caller.id,
                    from_participant_id=caller.id,
                    type=MESSAGING_CHAT_THREAD_SUBSCRIBE_TYPE,
                    message=payload,
                )
                streams[caller.id] = request.stream
                room.messaging.emit_stream_request(request)
                await _wait_until(
                    lambda: (caller.id, "legacy-private") in channel._thread_streams
                )
            else:
                room.messaging.emit_message(
                    RoomMessage(
                        from_participant_id=caller.id,
                        type="agent-message",
                        message=payload,
                    )
                )

        def texts(participant_id):
            messages = (
                streams[participant_id].sent_messages
                if stream
                else [
                    item
                    for item in room.messaging.sent_messages
                    if item["to"].id == participant_id
                ]
            )
            return [
                item["message"].get("text")
                for item in messages
                if "text" in item["message"]
            ]

        await _wait_until(lambda: "secret replay" in texts(reconnected.id))
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="legacy-private",
                    turn_id="turn",
                    item_id="item",
                    text="secret live",
                )
            )
        )
        assert texts(reconnected.id) == ["secret replay", "secret live"]
        assert texts(outsider.id) == []
    finally:
        await supervisor.stop()
