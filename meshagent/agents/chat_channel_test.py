import asyncio
import uuid
from unittest import mock

import pytest
from aiohttp import WSMessage, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from meshagent.agents.adapter import LLMAdapter
from meshagent.agents import chat_channel as chat_channel_module
from meshagent.agents.chat_channel import (
    LegacyMessagingChatChannel,
    MESSAGING_CHAT_THREAD_SUBSCRIBE_TYPE,
    MessagingChatChannel,
    MsgpackWebSocketChatEncoding,
    WebSocketChatChannel,
)
from meshagent.agents.web_participant import WebParticipant
import meshagent.agents.thread_storage as thread_storage_module
from meshagent.agents.thread_schema import thread_list_schema
from meshagent.agents.messages import (
    AGENT_EVENT_FILE_CONTENT_DELTA,
    AGENT_EVENT_FILE_CONTENT_ENDED,
    AGENT_EVENT_FILE_CONTENT_STARTED,
    AGENT_EVENT_AUDIO_GENERATION_DELTA,
    AGENT_EVENT_AUDIO_INPUT_SPEECH_STARTED,
    AGENT_EVENT_THREAD_CLEARED,
    AGENT_EVENT_THREAD_CREATED,
    AGENT_EVENT_THREAD_STARTED,
    AGENT_EVENT_THREAD_STATUS,
    AGENT_EVENT_TEXT_CONTENT_DELTA,
    AGENT_EVENT_TEXT_CONTENT_ENDED,
    AGENT_EVENT_TEXT_CONTENT_STARTED,
    AGENT_EVENT_TOOL_CALL_ENDED,
    AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
    AGENT_EVENT_TOOL_CALL_PENDING,
    AGENT_EVENT_TURN_ENDED,
    AGENT_EVENT_TURN_START_ACCEPTED,
    AGENT_EVENT_TURN_START_REJECTED,
    AGENT_EVENT_TURN_STEER_ACCEPTED,
    AGENT_EVENT_TURN_STEERED,
    AGENT_EVENT_TURN_INTERRUPTED,
    AGENT_EVENT_TURN_STARTED,
    AGENT_EVENT_USAGE_UPDATED,
    AGENT_MESSAGE_CAPABILITIES_REQUEST,
    AGENT_MESSAGE_MODELS_REQUEST,
    AGENT_MESSAGE_MODELS_RESPONSE,
    AGENT_MESSAGE_REALTIME_AUDIO_CHUNK,
    AGENT_MESSAGE_REALTIME_AUDIO_COMMIT,
    AGENT_MESSAGE_THREAD_CLOSE,
    AGENT_MESSAGE_THREAD_CLEAR,
    AGENT_MESSAGE_THREAD_OPEN,
    AGENT_MESSAGE_THREAD_START,
    AGENT_MESSAGE_TOOL_CALL_APPROVE,
    AGENT_MESSAGE_TURN_INTERRUPT,
    AGENT_MESSAGE_TURN_START,
    AGENT_MESSAGE_TURN_STEER,
    AgentFileContent,
    AgentFileContentDelta,
    AgentFileContentEnded,
    AgentFileContentStarted,
    AgentAudioGenerationDelta,
    AgentAudioInputSpeechStarted,
    AgentError,
    AgentTextContent,
    AgentTextContentDelta,
    AgentTextContentEnded,
    AgentTextContentStarted,
    AgentThreadStatus,
    AgentToolCallArgumentsDelta,
    AgentToolCallEnded,
    AgentToolCallPending,
    AgentUsageUpdated,
    ApproveAgentToolCall,
    CapabilitiesRequest,
    ClearThread,
    CloseThread,
    AgentContextWindowUsage,
    AgentConnectionStatus,
    AgentModelInfo,
    AgentProviderInfo,
    AgentRealtimeAudioChunk,
    AgentRealtimeAudioCommit,
    AgentRealtimeConnectionInfo,
    OpenThread,
    ParticipantConnect,
    ParticipantDisconnect,
    ModelsRequest,
    ModelsResponse,
    StartThread,
    ThreadCleared,
    ThreadStarted,
    TurnEnded,
    TurnInterrupted,
    TurnInterrupt,
    TurnSteered,
    TurnStart,
    TurnStarted,
    TurnSteer,
)
from meshagent.agents.process import AgentSupervisor, ChatBackend, Message
from meshagent.agents.thread_storage import ThreadListEntry, ThreadListPage
from meshagent.api import Participant, RoomException, RoomMessage
from meshagent.api.messaging import EmptyContent, TextContent
from meshagent.tools import ToolContext


class _FakeParticipant(Participant):
    def __init__(self, *, name: str, participant_id: str) -> None:
        super().__init__(id=participant_id, attributes={"name": name})


class _FakeLocalParticipant(_FakeParticipant):
    def __init__(self) -> None:
        super().__init__(name="assistant", participant_id="assistant-id")
        self.set_attribute_calls: list[tuple[str, object]] = []

    async def set_attribute(self, name: str, value) -> None:
        self._attributes[name] = value
        self.set_attribute_calls.append((name, value))


class _FakeThreadListElement:
    def __init__(self, *, tag_name: str, attributes: dict[str, str]) -> None:
        self.tag_name = tag_name
        self._attributes = dict(attributes)

    def get_attribute(self, name: str):
        return self._attributes.get(name)

    def set_attribute(self, name: str, value) -> None:
        self._attributes[name] = value


class _FakeThreadListRoot:
    def __init__(self) -> None:
        self._children: list[_FakeThreadListElement] = []

    def get_children(self) -> list[_FakeThreadListElement]:
        return [*self._children]

    def append_child(
        self,
        *,
        tag_name: str,
        attributes: dict[str, str],
    ) -> _FakeThreadListElement:
        element = _FakeThreadListElement(tag_name=tag_name, attributes=attributes)
        self._children.append(element)
        return element


class _FakeThreadListDocument:
    def __init__(self) -> None:
        self.root = _FakeThreadListRoot()


class _FakeSync:
    def __init__(self) -> None:
        self.document = _FakeThreadListDocument()
        self.open_calls: list[dict[str, object]] = []
        self.close_calls: list[str] = []

    async def open(
        self,
        *,
        path: str,
        schema=None,
    ) -> _FakeThreadListDocument:
        self.open_calls.append({"path": path, "schema": schema})
        return self.document

    async def close(self, *, path: str) -> None:
        self.close_calls.append(path)


class _FakeDatasets:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.list_tables_calls: list[dict[str, object]] = []
        self.inspect_calls: list[dict[str, object]] = []
        self.create_calls: list[dict[str, object]] = []
        self.merge_calls: list[dict[str, object]] = []

    async def list_tables(self, *, namespace=None) -> list[str]:
        self.list_tables_calls.append({"namespace": namespace})
        return []

    async def inspect(self, *, table: str, namespace=None):
        self.inspect_calls.append({"table": table, "namespace": namespace})
        raise RoomException("missing table")

    async def create_table_with_schema(
        self,
        *,
        name: str,
        schema=None,
        mode=None,
        namespace=None,
    ) -> None:
        self.create_calls.append(
            {"name": name, "schema": schema, "mode": mode, "namespace": namespace}
        )

    async def merge(self, *, table: str, namespace=None, on: str, records) -> None:
        self.merge_calls.append(
            {"table": table, "namespace": namespace, "on": on, "records": records}
        )
        for record in records:
            self.records = [
                existing
                for existing in self.records
                if existing.get(on) != record.get(on)
            ]
            self.records.append(dict(record))


class _FakeStorage:
    def __init__(self, *, existing_paths: set[str] | None = None) -> None:
        self._existing_paths = set(existing_paths or [])
        self.exists_calls: list[str] = []

    async def exists(self, *, path: str) -> bool:
        self.exists_calls.append(path)
        return path in self._existing_paths


class _HangingStorage(_FakeStorage):
    async def exists(self, *, path: str) -> bool:
        self.exists_calls.append(path)
        await asyncio.Event().wait()
        return False


class _FakeMessagingStream:
    def __init__(self, *, stream_id: str, remote_participant_id: str) -> None:
        self.stream_id = stream_id
        self.remote_participant_id = remote_participant_id
        self.closed = False
        self.sent_messages: list[dict] = []
        self._events: asyncio.Queue[RoomMessage | None] = asyncio.Queue()

    def send_message_nowait(
        self,
        *,
        type: str,
        message: dict,
        attachment=None,
    ) -> None:
        sent = {"type": type, "message": message}
        if attachment is not None:
            sent["attachment"] = attachment
        self.sent_messages.append(sent)

    def push(self, message: RoomMessage) -> None:
        self._events.put_nowait(message)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._events.put_nowait(None)

    def __aiter__(self):
        async def events():
            while True:
                event = await self._events.get()
                if event is None:
                    return
                yield event

        return events()


class _FakeIncomingMessagingStreamRequest:
    def __init__(
        self,
        *,
        stream_id: str,
        from_participant_id: str,
        message: dict,
        type: str = "agent-message",
    ) -> None:
        self.stream_id = stream_id
        self.from_participant_id = from_participant_id
        self.type = type
        self.message = message
        self.attachment = None
        self.rejection: str | None = None
        self.stream = _FakeMessagingStream(
            stream_id=stream_id,
            remote_participant_id=from_participant_id,
        )

    async def accept(self) -> _FakeMessagingStream:
        return self.stream

    async def reject(self, *, message: str | None = None) -> None:
        self.rejection = message


class _FakeMessaging:
    def __init__(
        self,
        *,
        participants: list[Participant] | None = None,
        is_enabled: bool = False,
    ) -> None:
        self._participants = {
            participant.id: participant for participant in participants or []
        }
        self._handlers: dict[str, list] = {}
        self._is_enabled = is_enabled
        self.enable_calls = 0
        self.sent_messages: list[dict] = []

    @property
    def is_enabled(self) -> bool:
        return self._is_enabled

    async def enable(self) -> None:
        self.enable_calls += 1
        self._is_enabled = True
        for handler in self._handlers.get("messaging_enabled", []):
            handler()

    def on(self, event_name: str, func) -> None:
        handlers = self._handlers.setdefault(event_name, [])
        handlers.append(func)

    def off(self, event_name: str, func) -> None:
        handlers = self._handlers.get(event_name)
        if handlers is None:
            return
        handlers.remove(func)

    def handler_counts(self) -> dict[str, int]:
        return {
            event_name: len(handlers) for event_name, handlers in self._handlers.items()
        }

    def get_participant(self, participant_id: str) -> Participant | None:
        return self._participants.get(participant_id)

    def get_participants(self) -> list[Participant]:
        return list(self._participants.values())

    def send_message_nowait(
        self,
        *,
        to: Participant,
        type: str,
        message: dict,
        attachment=None,
    ) -> None:
        sent_message = {"to": to, "type": type, "message": message}
        if attachment is not None:
            sent_message["attachment"] = attachment
        self.sent_messages.append(sent_message)

    def emit_message(self, message: RoomMessage) -> None:
        for handler in self._handlers.get("message", []):
            handler(message=message)

    def emit_stream_request(self, request: _FakeIncomingMessagingStreamRequest) -> None:
        for handler in self._handlers.get("stream_requested", []):
            handler(request=request)

    def add_participant(self, participant: Participant) -> None:
        self._participants[participant.id] = participant
        for handler in self._handlers.get("participant_added", []):
            handler(participant=participant)

    def remove_participant(self, participant_id: str) -> None:
        participant = self._participants.pop(participant_id, None)
        if participant is None:
            return
        for handler in self._handlers.get("participant_removed", []):
            handler(participant=participant)


class _FakeRoom:
    def __init__(
        self,
        *,
        participants: list[Participant] | None = None,
        messaging_enabled: bool = False,
        sync: _FakeSync | None = None,
        storage: _FakeStorage | None = None,
        datasets: _FakeDatasets | None = None,
    ) -> None:
        self.local_participant = _FakeLocalParticipant()
        self.messaging = _FakeMessaging(
            participants=participants,
            is_enabled=messaging_enabled,
        )
        self.sync = sync if sync is not None else _FakeSync()
        self.storage = storage if storage is not None else _FakeStorage()
        self.datasets = datasets if datasets is not None else _FakeDatasets()


async def _wait_until(predicate, *, timeout: float = 1.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise TimeoutError("condition was not met before timeout")
        await asyncio.sleep(0.01)


class _RecordingSupervisor(AgentSupervisor):
    def __init__(self) -> None:
        super().__init__()
        self.sent: list[Message] = []
        self.lifecycle: list[Message] = []
        self.validated_turn_starts: list[TurnStart] = []

    def send(self, message: Message) -> None:
        if isinstance(message.data, ParticipantConnect | ParticipantDisconnect):
            self.lifecycle.append(message)
            return
        self.sent.append(message)

    async def validate_turn_start(self, turn_start: TurnStart) -> AgentError | None:
        self.validated_turn_starts.append(turn_start)
        return None


class _ThreadListRepository:
    def __init__(self) -> None:
        self.entries: dict[str, ThreadListEntry] = {}

    async def list_threads(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> ThreadListPage:
        entries = list(self.entries.values())
        return ThreadListPage(
            threads=entries[offset : offset + limit],
            total=len(entries),
            offset=offset,
            limit=limit,
        )

    async def upsert_thread(
        self,
        *,
        path: str,
        name: str | None = None,
        created_at: str | None = None,
        modified_at: str | None = None,
    ) -> ThreadListEntry | None:
        entry = ThreadListEntry(
            path=path,
            name=name or "New Chat",
            created_at=created_at or "2026-01-01T00:00:00Z",
            modified_at=modified_at or "2026-01-01T00:00:00Z",
        )
        self.entries[path] = entry
        return entry

    async def delete_thread(
        self,
        *,
        path: str,
        delete_storage: bool = True,
    ) -> None:
        del delete_storage
        self.entries.pop(path, None)

    async def rename_thread(
        self,
        *,
        path: str,
        name: str,
    ) -> ThreadListEntry | None:
        existing = self.entries.get(path)
        if existing is None:
            return None
        renamed = ThreadListEntry(
            path=existing.path,
            name=name,
            created_at=existing.created_at,
            modified_at="2026-01-02T00:00:00Z",
        )
        self.entries[path] = renamed
        return renamed


class _RejectingStartSupervisor(_RecordingSupervisor):
    async def validate_turn_start(self, turn_start: TurnStart) -> AgentError | None:
        self.validated_turn_starts.append(turn_start)
        return AgentError(message="unknown model", code="unknown_model")


class _ThreadIdSupervisor(_RecordingSupervisor):
    async def create_thread_id(
        self,
        *,
        start_thread: StartThread,
        sender: Participant | None,
    ) -> str:
        del start_thread
        del sender
        return "/threads/custom.thread"


class _RealtimeConnectionSupervisor(_RecordingSupervisor):
    def __init__(self) -> None:
        super().__init__()
        self.realtime_connection_requests: list[dict[str, object]] = []

    async def create_realtime_connection(
        self,
        *,
        thread_id: str,
        start_thread: StartThread,
        sender: Participant | None,
    ) -> AgentRealtimeConnectionInfo:
        self.realtime_connection_requests.append(
            {
                "thread_id": thread_id,
                "protocol": start_thread.realtime_protocol,
                "provider": start_thread.provider,
                "model": start_thread.model,
                "sender": sender,
            }
        )
        return AgentRealtimeConnectionInfo(
            protocol="webrtc",
            url="https://api.openai.test/v1/realtime/calls?model=gpt-realtime",
            headers={"Authorization": "Bearer test"},
            web_only_protocol="openai-realtime",
        )


class _FakeThreadNameAdapter(LLMAdapter):
    def __init__(self, *, generated_thread_name: str) -> None:
        self.generated_thread_name = generated_thread_name
        self.prompts: list[str] = []

    def default_model(self) -> str:
        return "thread-name-model"

    async def create_response(
        self,
        *,
        context,
        caller,
        toolkits,
        output_schema=None,
        event_handler=None,
        steering_callback=None,
        model=None,
        on_behalf_of=None,
        options=None,
    ):
        del caller
        del toolkits
        del output_schema
        del event_handler
        del steering_callback
        del model
        del on_behalf_of
        del options
        self.prompts = [
            message["content"]
            for message in context.messages
            if isinstance(message, dict) and isinstance(message.get("content"), str)
        ]
        return {"thread_name": self.generated_thread_name}


async def _drain_background_tasks() -> None:
    await asyncio.sleep(0)
    await asyncio.sleep(0)


def _assert_uuid_thread_path(*, path: str, prefix: str) -> None:
    assert path.startswith(prefix)
    assert path.endswith(".thread")
    basename = path[len(prefix) : -len(".thread")]
    parsed = uuid.UUID(basename)
    assert str(parsed) == basename


def _assert_uuid_thread_table_url(*, path: str, prefix: str) -> None:
    assert path.startswith(prefix)
    basename = path[len(prefix) :]
    parsed = uuid.UUID(basename)
    assert str(parsed) == basename


@pytest.mark.asyncio
async def test_chat_channel_provides_attach_file_turn_tool_without_thread_tools() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        assert (
            room.local_participant.get_attribute("supports_messaging_streams") is True
        )
        agent_toolkits = channel.get_turn_toolkits(
            thread_id="/threads/test.thread",
            turn_id="turn-1",
        )
        assert len(agent_toolkits) == 1
        agent_tool_names = {tool.name for tool in agent_toolkits[0].tools}
        assert agent_tool_names == {"attach_file"}

        remote_toolkit = channel.make_toolkit()
        assert remote_toolkit.tools == []
        assert remote_toolkit.validation_mode == "content_types"
        assert channel.get_exposed_toolkits() == []
    finally:
        await channel.stop(supervisor)


def test_supervisor_get_turn_toolkits_has_single_chat_toolkit_with_websocket_and_chat_channels() -> (
    None
):
    room = _FakeRoom(messaging_enabled=True, sync=_FakeSync())
    supervisor = AgentSupervisor()
    supervisor.add_channel(
        MessagingChatChannel(
            room=room,
            threading_mode="default-new",
            thread_dir="/threads/chat",
        )
    )
    supervisor.add_channel(
        WebSocketChatChannel(
            room=room,
            threading_mode="default-new",
            thread_dir="/threads/chat",
        )
    )

    toolkits = supervisor.get_turn_toolkits(
        thread_id="/threads/test.thread",
        turn_id="turn-1",
    )

    assert [toolkit.name for toolkit in toolkits] == ["chat"]
    assert {tool.name for tool in toolkits[0].tools} == {"attach_file"}


@pytest.mark.asyncio
@pytest.mark.parametrize("isolation", ["global", "participant"])
async def test_chat_channel_start_thread_message_allocates_thread_and_routes_turn(
    isolation,
) -> None:
    caller = _FakeParticipant(name="Jesse", participant_id="caller-id")
    sync = _FakeSync()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()
    supervisor.set_thread_isolation(isolation)

    await channel.start(supervisor)
    try:
        # The recording supervisor queues lifecycle messages without routing them.
        for lifecycle in supervisor.lifecycle:
            await supervisor._route(lifecycle)
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "sender_name": "spoofed-client-name",
                        "provider": "anthropic",
                        "model": "claude-sonnet-4-5",
                        "content": [
                            {"type": "text", "text": "Plan this friendly thread"},
                            {"type": "file", "url": "uploads/plan.md"},
                        ],
                    }
                },
            )
        )

        await channel._wait_for_thread_list_background_tasks()
        await _drain_background_tasks()

        assert len(room.messaging.sent_messages) == 2
        response_payload = room.messaging.sent_messages[0]["message"]
        assert response_payload["type"] == AGENT_EVENT_THREAD_STARTED
        assert response_payload["source_message_id"] == "start-thread-1"
        result_path = response_payload["thread_id"]
        if isolation == "participant":
            assert (
                await supervisor.thread_storage_repository.get_thread_owner(
                    path=result_path
                )
                == caller.id
            )
        assert isinstance(result_path, str)
        _assert_uuid_thread_path(path=result_path, prefix="/threads/chat/")
        status_payload = room.messaging.sent_messages[1]["message"]
        assert status_payload["type"] == AGENT_EVENT_THREAD_STATUS
        assert status_payload["thread_id"] == result_path
        assert status_payload["status"] == "Starting a thread"
        assert status_payload["turn_id"] is not None

        assert len(supervisor.sent) == 1
        sent = supervisor.sent[0]
        assert sent.sender is caller
        assert sent.source is channel
        turn = sent.data
        assert isinstance(turn, TurnStart)
        assert turn.message_id == "start-thread-1"
        assert turn.thread_id == result_path
        assert turn.turn_id == status_payload["turn_id"]
        assert turn.sender_name == "Jesse"
        assert turn.provider == "anthropic"
        assert turn.model == "claude-sonnet-4-5"
        assert turn.content == [
            AgentTextContent(type="text", text="Plan this friendly thread"),
            AgentFileContent(type="file", url="room:///uploads/plan.md"),
        ]

        assert channel._open_participant_ids_by_thread == {result_path: {caller.id}}
        entries = sync.document.root.get_children()
        assert len(entries) == 1
        assert entries[0].get_attribute("path") == result_path
        assert entries[0].get_attribute("name") == "Plan this friendly thread"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_messaging_chat_channel_start_thread_with_backend_publishes_thread_created() -> (
    None
):
    sender = _FakeParticipant(name="Sender", participant_id="sender-id")
    viewer = _FakeParticipant(name="Viewer", participant_id="viewer-id")
    room = _FakeRoom(
        participants=[sender, viewer],
        messaging_enabled=True,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )

    async def create_thread_id(
        start_thread: StartThread,
        sender: Participant | None,
    ) -> str:
        del start_thread
        del sender
        return "/threads/chat/created.thread"

    supervisor = AgentSupervisor(
        agent_backends=[ChatBackend(thread_id_factory=create_thread_id)],
        thread_storage_repository=_ThreadListRepository(),
    )
    supervisor.add_channel(channel)

    await supervisor.start()
    try:
        await _wait_until(
            lambda: (
                supervisor.is_participant_connected(participant_id=sender.id)
                and supervisor.is_participant_connected(participant_id=viewer.id)
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=sender.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )

        await _wait_until(
            lambda: any(
                sent["message"]["type"] == AGENT_EVENT_THREAD_CREATED
                for sent in room.messaging.sent_messages
                if sent["to"] is sender
            )
        )

        created_messages = [
            sent
            for sent in room.messaging.sent_messages
            if sent["message"]["type"] == AGENT_EVENT_THREAD_CREATED
        ]
        assert {sent["to"].id for sent in created_messages} == {sender.id}
        assert all(
            sent["message"]["thread"]["path"] == "/threads/chat/created.thread"
            for sent in created_messages
        )
        assert any(
            sent["to"] is sender
            and sent["message"]["type"] == AGENT_EVENT_THREAD_STARTED
            and sent["message"]["thread_id"] == "/threads/chat/created.thread"
            for sent in room.messaging.sent_messages
        )
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_chat_channel_replaces_start_thread_sender_name_before_supervisor_route() -> (
    None
):
    caller = _FakeParticipant(name="Jesse", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _ThreadIdSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "sender_name": "spoofed-client-name",
                        "content": [
                            {"type": "text", "text": "Plan this friendly thread"},
                        ],
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        routed = supervisor.sent[0].data
        assert isinstance(routed, StartThread)
        assert routed.sender_name == "Jesse"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_thread_started_from_supervisor_opens_thread_for_sender() -> (
    None
):
    caller = _FakeParticipant(name="Jesse", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        await channel.on_message(
            Message(
                data=ThreadStarted(
                    type=AGENT_EVENT_THREAD_STARTED,
                    source_message_id="start-thread-1",
                    thread_id="dataset://agents/test/threads/one",
                ),
                sender=caller,
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="dataset://agents/test/threads/one",
                    turn_id="turn-1",
                    item_id="final",
                    text="real server final answer",
                    phase="final_answer",
                )
            )
        )

        assert channel._open_participant_ids_by_thread == {
            "dataset://agents/test/threads/one": {caller.id}
        }
        assert [sent["message"]["type"] for sent in room.messaging.sent_messages] == [
            AGENT_EVENT_THREAD_STARTED,
            AGENT_EVENT_TEXT_CONTENT_DELTA,
        ]
        assert room.messaging.sent_messages[1]["to"] is caller
        assert room.messaging.sent_messages[1]["message"]["text"] == (
            "real server final answer"
        )
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_start_thread_message_allows_realtime_audio_thread() -> None:
    caller = _FakeParticipant(name="Jesse", participant_id="caller-id")
    sync = _FakeSync()
    room = _FakeRoom(participants=[caller], messaging_enabled=True, sync=sync)
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "provider": "openai",
                        "model": "gpt-realtime",
                        "content": None,
                        "name": "Audio message",
                    }
                },
            )
        )
        await _drain_background_tasks()

        assert supervisor.sent == []
        assert supervisor.validated_turn_starts == []
        assert len(room.messaging.sent_messages) == 1
        response_payload = room.messaging.sent_messages[0]["message"]
        assert response_payload["type"] == AGENT_EVENT_THREAD_STARTED
        result_path = response_payload["thread_id"]
        assert isinstance(result_path, str)
        assert channel._open_participant_ids_by_thread == {result_path: {caller.id}}
        entries = sync.document.root.get_children()
        assert len(entries) == 1
        assert entries[0].get_attribute("path") == result_path
        assert entries[0].get_attribute("name") == "Audio message"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_REALTIME_AUDIO_CHUNK,
                        "thread_id": result_path,
                        "message_id": "audio-chunk-1",
                        "format": {"type": "audio/pcm", "sample_rate": 24000},
                    }
                },
                attachment=b"\x01\x02\x03\x04",
            )
        )

        assert len(supervisor.sent) == 1
        sent = supervisor.sent[0]
        assert sent.sender is caller
        assert sent.source is channel
        chunk = sent.data
        assert isinstance(chunk, AgentRealtimeAudioChunk)
        assert chunk.thread_id == result_path
        assert chunk.data == b"\x01\x02\x03\x04"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "type": AGENT_MESSAGE_REALTIME_AUDIO_COMMIT,
                    "thread_id": result_path,
                    "message_id": "audio-commit-1",
                    "turn_id": "turn-1",
                },
            )
        )

        assert len(supervisor.sent) == 2
        sent = supervisor.sent[1]
        assert sent.sender is caller
        assert sent.source is channel
        commit = sent.data
        assert isinstance(commit, AgentRealtimeAudioCommit)
        assert commit.thread_id == result_path
        assert commit.turn_id == "turn-1"

        await channel._wait_for_thread_list_background_tasks()
        await _drain_background_tasks()
        entries = sync.document.root.get_children()
        assert len(entries) == 1
        assert entries[0].get_attribute("path") == result_path
        assert entries[0].get_attribute("name") == "Audio message"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_start_thread_message_returns_realtime_connection() -> None:
    caller = _FakeParticipant(name="Jesse", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RealtimeConnectionSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "type": AGENT_MESSAGE_THREAD_START,
                    "message_id": "start-thread-1",
                    "provider": "openai-realtime",
                    "model": "gpt-realtime",
                    "content": None,
                    "name": "Audio message",
                    "realtime_protocol": "webrtc",
                },
            )
        )
        await _drain_background_tasks()

        assert len(supervisor.realtime_connection_requests) == 1
        request = supervisor.realtime_connection_requests[0]
        assert request["protocol"] == "webrtc"
        assert request["provider"] == "openai-realtime"
        assert request["model"] == "gpt-realtime"
        assert request["sender"] is caller
        assert len(room.messaging.sent_messages) == 1
        response_payload = room.messaging.sent_messages[0]["message"]
        assert response_payload["type"] == AGENT_EVENT_THREAD_STARTED
        assert response_payload["source_message_id"] == "start-thread-1"
        assert response_payload["realtime_connection"] == {
            "protocol": "webrtc",
            "url": "https://api.openai.test/v1/realtime/calls?model=gpt-realtime",
            "headers": {"Authorization": "Bearer test"},
            "web_only_protocol": "openai-realtime",
        }
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_start_thread_rejection_does_not_create_thread() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    room = _FakeRoom(participants=[caller], messaging_enabled=True, sync=sync)
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RejectingStartSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "provider": "openai",
                        "model": "not-a-model",
                        "content": [
                            {"type": "text", "text": "Plan this friendly thread"},
                        ],
                    }
                },
            )
        )

        await _drain_background_tasks()

        assert supervisor.sent == []
        assert len(room.messaging.sent_messages) == 1
        payload = room.messaging.sent_messages[0]["message"]
        assert payload["type"] == AGENT_EVENT_TURN_START_REJECTED
        assert payload["source_message_id"] == "start-thread-1"
        assert payload["error"]["code"] == "unknown_model"
        assert channel._open_participant_ids_by_thread == {}
        assert sync.document.root.get_children() == []
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_start_thread_message_responds_when_storage_exists_stalls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        thread_storage_module,
        "THREAD_PATH_EXISTS_TIMEOUT_SECONDS",
        0.01,
    )
    caller = _FakeParticipant(name="Jesse", participant_id="caller-id")
    storage = _HangingStorage()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        storage=storage,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="agents/assistant/threads",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "content": [{"type": "text", "text": "hello"}],
                        "output_modalities": ["audio"],
                    }
                },
            )
        )

        await channel._wait_for_thread_list_background_tasks()
        await _drain_background_tasks()

        assert len(room.messaging.sent_messages) == 2
        response_payload = room.messaging.sent_messages[0]["message"]
        assert response_payload["type"] == AGENT_EVENT_THREAD_STARTED
        assert response_payload["source_message_id"] == "start-thread-1"
        result_path = response_payload["thread_id"]
        assert isinstance(result_path, str)
        _assert_uuid_thread_path(path=result_path, prefix="agents/assistant/threads/")
        status_payload = room.messaging.sent_messages[1]["message"]
        assert status_payload["type"] == AGENT_EVENT_THREAD_STATUS
        assert status_payload["thread_id"] == result_path
        assert status_payload["status"] == "Starting a thread"
        assert storage.exists_calls == []
        assert len(supervisor.sent) == 1
        assert supervisor.sent[0].data.thread_id == result_path
        assert supervisor.sent[0].data.output_modalities == ["audio"]
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_agent_chat_channel_dataset_thread_urls_are_canonical() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    storage = _FakeStorage()
    datasets = _FakeDatasets()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
        storage=storage,
        datasets=datasets,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/agents/dataset/threads",
        thread_url_scheme="dataset",
        thread_path_extension="",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )
        await channel._wait_for_thread_list_background_tasks()
        await _drain_background_tasks()

        result_path = room.messaging.sent_messages[0]["message"]["thread_id"]
        assert isinstance(result_path, str)
        assert len(supervisor.sent) == 1
        assert supervisor.sent[0].data.message_id == "start-thread-1"
        _assert_uuid_thread_table_url(
            path=result_path,
            prefix="dataset://agents/dataset/threads/",
        )
        assert "dataset:///" not in result_path
        assert storage.exists_calls == []

        assert sync.document.root.get_children() == []
        assert len(datasets.records) == 1
        assert datasets.records[0]["path"] == result_path
        assert datasets.merge_calls[0]["table"] == "index"
        assert datasets.merge_calls[0]["namespace"] == [
            "agents",
            "dataset",
            "threads",
        ]
        assert (
            room.local_participant.get_attribute("meshagent.chatbot.thread-dir")
            == "dataset://agents/dataset/threads"
        )
        assert (
            room.local_participant.get_attribute("meshagent.chatbot.thread-list")
            == "dataset://agents/dataset/threads/index"
        )
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_dataset_non_threading_publishes_thread_path() -> None:
    sync = _FakeSync()
    room = _FakeRoom(
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode=None,
        thread_dir="/agents/dataset/threads",
        thread_url_scheme="dataset",
        thread_path_extension="",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        assert (
            room.local_participant.get_attribute("meshagent.chatbot.thread-path")
            == "dataset://agents/dataset/threads/main"
        )
        assert (
            room.local_participant.get_attribute("meshagent.chatbot.thread-dir") is None
        )
        assert (
            room.local_participant.get_attribute("meshagent.chatbot.thread-list")
            is None
        )
        assert sync.open_calls == []
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_agent_chat_channel_tmp_thread_urls_are_canonical() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    storage = _FakeStorage()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
        storage=storage,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/agents/tmp/threads",
        thread_url_scheme="tmp",
        thread_path_extension="",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )
        await channel._wait_for_thread_list_background_tasks()
        await _drain_background_tasks()

        result_path = room.messaging.sent_messages[0]["message"]["thread_id"]
        assert isinstance(result_path, str)
        _assert_uuid_thread_table_url(
            path=result_path,
            prefix="tmp://agents/tmp/threads/",
        )
        assert "tmp:///" not in result_path
        assert storage.exists_calls == []

        entries = sync.document.root.get_children()
        assert len(entries) == 1
        assert entries[0].get_attribute("path") == result_path
        assert (
            room.local_participant.get_attribute("meshagent.chatbot.thread-dir")
            == "tmp://agents/tmp/threads"
        )
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_start_thread_uses_message_text_and_attachment_names_for_llm_naming() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    adapter = _FakeThreadNameAdapter(generated_thread_name="Release Plan")
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
        llm_adapter=adapter,
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_START,
                        "message_id": "start-thread-1",
                        "content": [
                            {"type": "text", "text": "Plan the release work"},
                            {"type": "file", "url": "uploads/release-plan.md"},
                            {"type": "file", "url": "uploads/screenshot.png"},
                        ],
                    }
                },
            )
        )

        await channel._wait_for_thread_list_background_tasks()
        assert len(room.messaging.sent_messages) >= 1
        result_path = room.messaging.sent_messages[0]["message"]["thread_id"]
        assert isinstance(result_path, str)
        assert adapter.prompts == [
            "Message:\nPlan the release work\n\nAttachments:\n- release-plan.md\n- screenshot.png"
        ]

        entries = sync.document.root.get_children()
        assert len(entries) == 1
        assert entries[0].get_attribute("name") == "Release Plan"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_does_not_expose_new_thread_tool() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        turn_tool_names = {
            tool.name
            for tool in channel.get_turn_toolkits(
                thread_id="/threads/test.thread",
                turn_id="turn-1",
            )[0].tools
        }
        assert "new_thread" not in turn_tool_names
        assert "new_thread" not in {tool.name for tool in channel.make_toolkit().tools}
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_attach_file_emits_file_content_events() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        storage=_FakeStorage(existing_paths={"docs/report.pdf"}),
    )
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        attach_file_tool = next(
            tool
            for tool in channel.get_turn_toolkits(
                thread_id="/threads/test.thread",
                turn_id="turn-1",
            )[0].tools
            if tool.name == "attach_file"
        )

        result = await attach_file_tool.execute(
            context=ToolContext(caller=caller),
            path="docs/report.pdf",
        )

        assert isinstance(result, EmptyContent)
        assert room.storage.exists_calls == ["docs/report.pdf"]
        assert len(supervisor.sent) == 3

        started = supervisor.sent[0]
        delta = supervisor.sent[1]
        ended = supervisor.sent[2]
        assert started.sender is caller
        assert delta.sender is caller
        assert ended.sender is caller

        started_payload = started.data
        delta_payload = delta.data
        ended_payload = ended.data
        assert isinstance(started_payload, AgentFileContentStarted)
        assert started_payload.type == AGENT_EVENT_FILE_CONTENT_STARTED
        assert started_payload.thread_id == "/threads/test.thread"
        assert started_payload.turn_id == "turn-1"
        assert isinstance(delta_payload, AgentFileContentDelta)
        assert delta_payload.type == AGENT_EVENT_FILE_CONTENT_DELTA
        assert delta_payload.thread_id == "/threads/test.thread"
        assert delta_payload.turn_id == "turn-1"
        assert delta_payload.url == "room:///docs/report.pdf"
        assert isinstance(ended_payload, AgentFileContentEnded)
        assert ended_payload.type == AGENT_EVENT_FILE_CONTENT_ENDED
        assert ended_payload.thread_id == "/threads/test.thread"
        assert ended_payload.turn_id == "turn-1"
        assert started_payload.item_id == delta_payload.item_id
        assert delta_payload.item_id == ended_payload.item_id
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_attach_file_publishes_file_content_to_open_participants() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        storage=_FakeStorage(existing_paths={"docs/report.pdf"}),
    )
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        attach_file_tool = next(
            tool
            for tool in channel.get_turn_toolkits(
                thread_id="/threads/test.thread",
                turn_id="turn-1",
            )[0].tools
            if tool.name == "attach_file"
        )

        await attach_file_tool.execute(
            context=ToolContext(caller=caller),
            path="docs/report.pdf",
        )

        payloads = [
            sent["message"]
            for sent in room.messaging.sent_messages
            if sent["type"] == "agent-message"
        ]
        assert [payload["type"] for payload in payloads] == [
            AGENT_EVENT_FILE_CONTENT_STARTED,
            AGENT_EVENT_FILE_CONTENT_DELTA,
            AGENT_EVENT_FILE_CONTENT_ENDED,
        ]
        assert payloads[1]["url"] == "room:///docs/report.pdf"
        assert payloads[0]["item_id"] == payloads[1]["item_id"]
        assert payloads[1]["item_id"] == payloads[2]["item_id"]
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_attach_file_raises_for_missing_room_file() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        attach_file_tool = next(
            tool
            for tool in channel.get_turn_toolkits(
                thread_id="/threads/test.thread",
                turn_id="turn-1",
            )[0].tools
            if tool.name == "attach_file"
        )

        with pytest.raises(
            RoomException,
            match=r"attach_file could not find a room file at docs/missing\.pdf",
        ):
            await attach_file_tool.execute(
                context=ToolContext(caller=caller),
                path="docs/missing.pdf",
            )

        assert room.storage.exists_calls == ["docs/missing.pdf"]
        assert supervisor.sent == []
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_default_new_publishes_thread_list_attrs_without_explicit_thread_dir() -> (
    None
):
    sync = _FakeSync()
    room = _FakeRoom(messaging_enabled=True, sync=sync)
    channel = MessagingChatChannel(room=room, threading_mode="default-new")
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        tool_names = {
            tool.name
            for tool in channel.get_turn_toolkits(
                thread_id="/threads/test.thread",
                turn_id="turn-1",
            )[0].tools
        }
        assert tool_names == {"attach_file"}
        assert channel.make_toolkit().validation_mode == "content_types"
        assert (
            "meshagent.chatbot.thread-list",
            ".threads/assistant/index.threadl",
        ) in room.local_participant.set_attribute_calls
        assert (
            "meshagent.chatbot.thread-dir",
            ".threads/assistant",
        ) in room.local_participant.set_attribute_calls
        assert sync.open_calls == [
            {
                "path": ".threads/assistant/index.threadl",
                "schema": thread_list_schema,
            }
        ]
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_ignores_legacy_chat_messages() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller])
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        assert room.messaging.enable_calls == 1

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="chat",
                message={
                    "path": "/threads/test.thread",
                    "attachments": [
                        {"path": "room://docs/report.pdf"},
                        {"path": "https://example.com/image.png"},
                    ],
                },
            )
        )

        assert supervisor.sent == []
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_agent_chat_channel_translates_capabilities_request_agent_message() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_CAPABILITIES_REQUEST,
                        "thread_id": "/threads/test.thread",
                        "message_id": "capabilities-1",
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        sent = supervisor.sent[0]
        assert sent.sender is caller
        assert sent.source is channel

        request = sent.data
        assert isinstance(request, CapabilitiesRequest)
        assert request.type == AGENT_MESSAGE_CAPABILITIES_REQUEST
        assert request.thread_id == "/threads/test.thread"
        assert request.message_id == "capabilities-1"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_agent_chat_channel_passes_model_messages_through() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    viewer = _FakeParticipant(name="viewer", participant_id="viewer-id")
    room = _FakeRoom(participants=[caller, viewer], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_MODELS_REQUEST,
                        "message_id": "models-request-1",
                        "thread_id": "/threads/legacy.thread",
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        assert isinstance(supervisor.sent[0].data, ModelsRequest)
        assert "thread_id" not in supervisor.sent[0].data.model_dump(mode="json")

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )
        room.messaging.sent_messages.clear()

        await channel.on_message(
            Message(
                data=ModelsResponse(
                    type=AGENT_MESSAGE_MODELS_RESPONSE,
                    source_message_id="models-request-1",
                    providers=[
                        AgentProviderInfo(
                            name="openai",
                            friendly_name="OpenAI",
                            default_model="gpt-5.4",
                            models=[
                                AgentModelInfo(name="gpt-5.4", active=True),
                                AgentModelInfo(name="gpt-5.5"),
                            ],
                        )
                    ],
                ),
                sender=viewer,
            )
        )

        assert len(room.messaging.sent_messages) == 1
        sent = room.messaging.sent_messages[0]
        assert sent["to"] == viewer
        payload = sent["message"]
        assert payload["type"] == AGENT_MESSAGE_MODELS_RESPONSE
        assert [model["name"] for model in payload["providers"][0]["models"]] == [
            "gpt-5.4",
            "gpt-5.5",
        ]
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_agent_chat_channel_does_not_bump_thread_index_on_capabilities_request() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    existing_entry = sync.document.root.append_child(
        tag_name="thread",
        attributes={
            "path": "/threads/chat/example.thread",
            "name": "Example",
            "created_at": "2024-01-01T00:00:00Z",
            "modified_at": "2024-01-01T00:00:00Z",
        },
    )
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_CAPABILITIES_REQUEST,
                        "thread_id": "/threads/chat/example.thread",
                        "message_id": "capabilities-1",
                    }
                },
            )
        )

        assert existing_entry.get_attribute("modified_at") == "2024-01-01T00:00:00Z"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_agent_chat_channel_bumps_thread_index_on_turn_start() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    existing_entry = sync.document.root.append_child(
        tag_name="thread",
        attributes={
            "path": "/threads/chat/example.thread",
            "name": "Example",
            "created_at": "2024-01-01T00:00:00Z",
            "modified_at": "2024-01-01T00:00:00Z",
        },
    )
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_START,
                        "thread_id": "/threads/chat/example.thread",
                        "message_id": "turn-1",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )

        assert existing_entry.get_attribute("modified_at") != "2024-01-01T00:00:00Z"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_translates_agent_steer_cancel_and_approval() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        assert room.messaging.enable_calls == 0

        await channel.on_message(
            Message(
                data=TurnStarted(
                    type=AGENT_EVENT_TURN_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    source_message_id="source-1",
                )
            )
        )
        assert channel._active_turn_ids_by_thread == {"/threads/test.thread": "turn-1"}

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_STEER,
                        "thread_id": "/threads/test.thread",
                        "turn_id": "turn-1",
                        "message_id": "steer-1",
                        "content": [{"type": "text", "text": "keep going"}],
                    }
                },
            )
        )

        steer_message = supervisor.sent[0].data
        assert isinstance(steer_message, TurnSteer)
        assert steer_message.type == AGENT_MESSAGE_TURN_STEER
        assert steer_message.thread_id == "/threads/test.thread"
        assert steer_message.turn_id == "turn-1"
        assert steer_message.content == [
            AgentTextContent(type="text", text="keep going")
        ]

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TOOL_CALL_APPROVE,
                        "thread_id": "/threads/test.thread",
                        "turn_id": "turn-1",
                        "item_id": "approval-1",
                        "message_id": "approve-1",
                    }
                },
            )
        )

        approval_message = supervisor.sent[1].data
        assert isinstance(approval_message, ApproveAgentToolCall)
        assert approval_message.type == AGENT_MESSAGE_TOOL_CALL_APPROVE
        assert approval_message.thread_id == "/threads/test.thread"
        assert approval_message.turn_id == "turn-1"
        assert approval_message.item_id == "approval-1"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_INTERRUPT,
                        "thread_id": "/threads/test.thread",
                        "turn_id": "turn-1",
                        "message_id": "interrupt-1",
                    }
                },
            )
        )

        interrupt_message = supervisor.sent[2].data
        assert isinstance(interrupt_message, TurnInterrupt)
        assert interrupt_message.type == AGENT_MESSAGE_TURN_INTERRUPT
        assert interrupt_message.thread_id == "/threads/test.thread"
        assert interrupt_message.turn_id == "turn-1"

        await channel.on_message(
            Message(
                data=TurnEnded(
                    type=AGENT_EVENT_TURN_ENDED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    error=None,
                )
            )
        )

        assert len(supervisor.sent) == 3
        assert channel._active_turn_ids_by_thread == {}
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_sends_agent_text_events_to_open_participants() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="opened",
                message={"path": "/threads/test.thread"},
            )
        )

        assert supervisor.sent == []

        await channel.on_message(
            Message(
                data=AgentTextContentStarted(
                    type=AGENT_EVENT_TEXT_CONTENT_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                    text="hello",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentEnded(
                    type=AGENT_EVENT_TEXT_CONTENT_ENDED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                )
            )
        )

        assert [sent["type"] for sent in room.messaging.sent_messages] == [
            "agent-message",
            "agent-message",
            "agent-message",
        ]
        assert [sent["message"]["type"] for sent in room.messaging.sent_messages] == [
            AGENT_EVENT_TEXT_CONTENT_STARTED,
            AGENT_EVENT_TEXT_CONTENT_DELTA,
            AGENT_EVENT_TEXT_CONTENT_ENDED,
        ]
        assert room.messaging.sent_messages[1]["message"]["text"] == "hello"

        room.messaging.remove_participant(caller.id)

        await channel.on_message(
            Message(
                data=AgentTextContentStarted(
                    type=AGENT_EVENT_TEXT_CONTENT_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-2",
                    item_id="assistant-2",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-2",
                    item_id="assistant-2",
                    text="goodbye",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentEnded(
                    type=AGENT_EVENT_TEXT_CONTENT_ENDED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-2",
                    item_id="assistant-2",
                )
            )
        )

        assert len(room.messaging.sent_messages) == 3
        assert channel._open_participant_ids_by_thread == {}
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_sends_usage_updates_to_open_participants() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert room.messaging.sent_messages == []

        await channel.on_message(
            Message(
                data=AgentUsageUpdated(
                    type=AGENT_EVENT_USAGE_UPDATED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    usage={
                        "input_tokens": 120,
                        "output_tokens": 30,
                    },
                    context_window=AgentContextWindowUsage(
                        used_tokens=480,
                        total_tokens=128000,
                        compaction_mode="auto",
                        compaction_threshold=64000,
                    ),
                )
            )
        )

        assert len(room.messaging.sent_messages) == 1
        sent = room.messaging.sent_messages[0]
        assert sent["to"] is caller
        assert sent["type"] == "agent-message"
        assert sent["message"] == {
            "type": AGENT_EVENT_USAGE_UPDATED,
            "thread_id": "/threads/test.thread",
            "turn_id": "turn-1",
            "message_id": sent["message"]["message_id"],
            "usage": {
                "input_tokens": 120.0,
                "output_tokens": 30.0,
            },
            "context_window": {
                "used_tokens": 480,
                "total_tokens": 128000,
                "compaction_mode": "auto",
                "compaction_threshold": 64000,
            },
        }
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_forwards_realtime_speech_and_interruption_events_to_open_participants() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        await channel.on_message(
            Message(
                data=AgentAudioInputSpeechStarted(
                    type=AGENT_EVENT_AUDIO_INPUT_SPEECH_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="input-audio-1",
                    audio_start_ms=120,
                )
            )
        )
        await channel.on_message(
            Message(
                data=TurnInterrupted(
                    type=AGENT_EVENT_TURN_INTERRUPTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    source_message_id="interrupt-1",
                )
            )
        )

        payloads = [
            sent["message"]
            for sent in room.messaging.sent_messages
            if sent["type"] == "agent-message"
        ]
        assert [payload["type"] for payload in payloads] == [
            AGENT_EVENT_AUDIO_INPUT_SPEECH_STARTED,
            AGENT_EVENT_TURN_INTERRUPTED,
        ]
        assert payloads[0]["item_id"] == "input-audio-1"
        assert payloads[0]["audio_start_ms"] == 120
        assert payloads[1]["source_message_id"] == "interrupt-1"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_sends_audio_generation_delta_as_attachment() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        await channel.on_message(
            Message(
                data=AgentAudioGenerationDelta(
                    type=AGENT_EVENT_AUDIO_GENERATION_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="audio-1",
                    data=b"\xf7\x00\x01",
                )
            )
        )

        assert len(room.messaging.sent_messages) == 1
        sent = room.messaging.sent_messages[0]
        assert sent["attachment"] == b"\xf7\x00\x01"
        payload = sent["message"]
        assert payload["type"] == AGENT_EVENT_AUDIO_GENERATION_DELTA
        assert payload["thread_id"] == "/threads/test.thread"
        assert "data" not in payload
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_messaging_chat_channel_direct_send_methods_delegate_to_room_messaging() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        first = channel.send_agent_message_to_participant(
            participant=caller,
            payload=AgentThreadStatus(
                type=AGENT_EVENT_THREAD_STATUS,
                thread_id="/threads/test.thread",
                status="Thinking",
            ),
        )
        second = await channel.send_agent_message_to_participant_and_wait(
            participant=caller,
            payload=AgentThreadStatus(
                type=AGENT_EVENT_THREAD_STATUS,
                thread_id="/threads/test.thread",
                status="Done",
            ),
        )
    finally:
        await channel.stop(supervisor)

    assert first is True
    assert second is True
    assert [sent["to"] for sent in room.messaging.sent_messages] == [caller, caller]
    assert [sent["type"] for sent in room.messaging.sent_messages] == [
        "agent-message",
        "agent-message",
    ]
    assert [sent["message"]["type"] for sent in room.messaging.sent_messages] == [
        AGENT_EVENT_THREAD_STATUS,
        AGENT_EVENT_THREAD_STATUS,
    ]
    assert [sent["message"]["status"] for sent in room.messaging.sent_messages] == [
        "Thinking",
        "Done",
    ]
    assert [sent["message"]["thread_id"] for sent in room.messaging.sent_messages] == [
        "/threads/test.thread",
        "/threads/test.thread",
    ]
    assert [sent["message"]["turn_id"] for sent in room.messaging.sent_messages] == [
        None,
        None,
    ]
    assert ["attachment" not in sent for sent in room.messaging.sent_messages] == [
        True,
        True,
    ]


def test_messaging_chat_channel_agent_message_from_room_message_uses_attachment_bytes() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)

    parsed = channel._agent_message_from_room_message(
        message=RoomMessage(
            from_participant_id=caller.id,
            type="agent-message",
            message={
                "payload": {
                    "type": AGENT_EVENT_AUDIO_GENERATION_DELTA,
                    "thread_id": "/threads/test.thread",
                    "turn_id": "turn-1",
                    "item_id": "audio-1",
                    "data": "ignored-json-data",
                }
            },
            attachment=b"\xf7\x00\x01",
        )
    )

    assert isinstance(parsed, AgentAudioGenerationDelta)
    assert parsed.data == b"\xf7\x00\x01"


@pytest.mark.asyncio
async def test_chat_channel_agent_open_replays_buffered_events_and_close_unsubscribes() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                    text="hello",
                )
            )
        )
        assert room.messaging.sent_messages == []

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(room.messaging.sent_messages) == 1
        assert room.messaging.sent_messages[0]["message"]["type"] == (
            AGENT_EVENT_TEXT_CONTENT_DELTA
        )
        assert room.messaging.sent_messages[0]["message"]["text"] == "hello"
        assert len(supervisor.sent) == 1
        assert supervisor.sent[0].sender is caller
        assert supervisor.sent[0].source is channel
        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert supervisor.sent[0].data.thread_id == "/threads/test.thread"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_CLOSE,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )
        assert len(supervisor.sent) == 2
        assert isinstance(supervisor.sent[1].data, CloseThread)
        assert supervisor.sent[1].data.thread_id == "/threads/test.thread"

        await channel.on_message(
            Message(
                data=AgentTextContentEnded(
                    type=AGENT_EVENT_TEXT_CONTENT_ENDED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                )
            )
        )
        await channel.on_message(
            Message(
                data=TurnEnded(
                    type=AGENT_EVENT_TURN_ENDED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    error=None,
                )
            )
        )
        assert len(room.messaging.sent_messages) == 1

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )
        assert len(room.messaging.sent_messages) == 1
        assert len(supervisor.sent) == 3
        assert isinstance(supervisor.sent[2].data, OpenThread)
        assert supervisor.sent[2].data.thread_id == "/threads/test.thread"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_CLOSE,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )
        assert len(supervisor.sent) == 4
        assert isinstance(supervisor.sent[3].data, CloseThread)
        assert supervisor.sent[3].data.thread_id == "/threads/test.thread"

        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-2",
                    item_id="assistant-2",
                    text="ignored",
                )
            )
        )

        assert len(room.messaging.sent_messages) == 1
        assert channel._open_participant_ids_by_thread == {}
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_agent_open_with_load_does_not_replay_buffered_events() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                    text="hello",
                )
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                        "load": True,
                        "since_turn": "turn-1",
                    }
                },
            )
        )

        assert room.messaging.sent_messages == []
        assert len(supervisor.sent) == 1
        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert supervisor.sent[0].data.load is True
        assert supervisor.sent[0].data.since_turn == "turn-1"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_agent_open_replays_coalesced_tool_argument_delta() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        await channel.on_message(
            Message(
                data=AgentToolCallPending(
                    type=AGENT_EVENT_TOOL_CALL_PENDING,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="tool-1",
                    toolkit="storage",
                    tool="write_file",
                    arguments={"path": "src/app.py"},
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentToolCallArgumentsDelta(
                    type=AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="tool-1",
                    delta="abc",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentToolCallArgumentsDelta(
                    type=AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="tool-1",
                    delta="def",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentThreadStatus(
                    type=AGENT_EVENT_THREAD_STATUS,
                    thread_id="/threads/test.thread",
                    status="Preparing",
                    mode="busy",
                    started_at="2026-05-07T16:00:00Z",
                    turn_id="turn-1",
                    pending_item_id="tool-1",
                )
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        payloads = [sent["message"] for sent in room.messaging.sent_messages]
        assert [payload["type"] for payload in payloads] == [
            AGENT_EVENT_TOOL_CALL_PENDING,
            AGENT_EVENT_THREAD_STATUS,
            AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
        ]
        assert payloads[1]["status"] == "Preparing"
        assert payloads[1]["pending_item_id"] == "tool-1"
        assert payloads[2]["item_id"] == "tool-1"
        assert payloads[2]["delta"] == "abcdef"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_agent_open_replays_status_total_bytes_with_coalesced_delta() -> (
    None
):
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        await channel.on_message(
            Message(
                data=AgentToolCallPending(
                    type=AGENT_EVENT_TOOL_CALL_PENDING,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="tool-1",
                    toolkit="storage",
                    tool="write_file",
                    arguments={"path": "src/app.py"},
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentToolCallArgumentsDelta(
                    type=AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="tool-1",
                    delta="x" * 120,
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentThreadStatus(
                    type=AGENT_EVENT_THREAD_STATUS,
                    thread_id="/threads/test.thread",
                    status="Preparing to write src/app.py",
                    mode="busy",
                    started_at="2026-05-07T16:00:00Z",
                    turn_id="turn-1",
                    pending_item_id="tool-1",
                    total_bytes=120,
                )
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        payloads = [sent["message"] for sent in room.messaging.sent_messages]
        assert [payload["type"] for payload in payloads] == [
            AGENT_EVENT_TOOL_CALL_PENDING,
            AGENT_EVENT_THREAD_STATUS,
            AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
        ]
        assert payloads[1]["status"] == "Preparing to write src/app.py"
        assert payloads[1]["pending_item_id"] == "tool-1"
        assert payloads[1]["total_bytes"] == 120
        assert payloads[2]["item_id"] == "tool-1"
        assert payloads[2]["delta"] == "x" * 120
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_agent_open_replays_current_thread_status() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        await channel.on_message(
            Message(
                data=AgentThreadStatus(
                    type=AGENT_EVENT_THREAD_STATUS,
                    thread_id="/threads/test.thread",
                    status="Thinking",
                    mode="steerable",
                    started_at="2026-05-07T16:00:00Z",
                    turn_id="turn-1",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentThreadStatus(
                    type=AGENT_EVENT_THREAD_STATUS,
                    thread_id="/threads/test.thread",
                    status="Generating image",
                    mode="steerable",
                    started_at="2026-05-07T16:00:05Z",
                    turn_id="turn-1",
                )
            )
        )
        assert room.messaging.sent_messages == []

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(room.messaging.sent_messages) == 1
        payload = room.messaging.sent_messages[0]["message"]
        assert payload["type"] == AGENT_EVENT_THREAD_STATUS
        assert payload["thread_id"] == "/threads/test.thread"
        assert payload["status"] == "Generating image"
        assert payload["mode"] == "steerable"
        assert payload["started_at"] == "2026-05-07T16:00:05Z"
        assert payload["turn_id"] == "turn-1"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_CLOSE,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        await channel.on_message(
            Message(
                data=AgentThreadStatus(
                    type=AGENT_EVENT_THREAD_STATUS,
                    thread_id="/threads/test.thread",
                    status=None,
                    mode=None,
                    started_at=None,
                    turn_id=None,
                )
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(room.messaging.sent_messages) == 1
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_publishes_turn_started_with_tracked_input_to_open_participants() -> (
    None
):
    sender = _FakeParticipant(name="sender", participant_id="sender-id")
    viewer = _FakeParticipant(name="viewer", participant_id="viewer-id")
    late_viewer = _FakeParticipant(name="late", participant_id="late-id")
    room = _FakeRoom(participants=[sender, viewer, late_viewer], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=sender.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_START,
                        "thread_id": "/threads/test.thread",
                        "message_id": "user-message-1",
                        "sender_name": "spoofed-client-name",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )

        assert len(supervisor.sent) == 2
        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert isinstance(supervisor.sent[1].data, TurnStart)
        assert supervisor.sent[1].data.sender_name == "sender"
        assert len(room.messaging.sent_messages) == 1
        input_payload = room.messaging.sent_messages[0]["message"]
        assert room.messaging.sent_messages[0]["to"] == viewer
        assert input_payload["type"] == AGENT_MESSAGE_TURN_START
        assert input_payload["message_id"] == "user-message-1"
        assert input_payload["content"] == [{"type": "text", "text": "hello"}]
        assert input_payload["sender_name"] == "sender"

        await channel.on_message(
            Message(
                data=TurnStarted(
                    type=AGENT_EVENT_TURN_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    source_message_id="user-message-1",
                )
            )
        )

        assert len(room.messaging.sent_messages) == 2
        sent_payload = room.messaging.sent_messages[1]["message"]
        assert room.messaging.sent_messages[1]["to"] == viewer
        assert sent_payload["type"] == AGENT_EVENT_TURN_STARTED
        assert sent_payload["source_message_id"] == "user-message-1"
        assert sent_payload["content"] == [{"type": "text", "text": "hello"}]
        assert sent_payload["sender_name"] == "sender"

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=late_viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(room.messaging.sent_messages) == 4
        replayed_input_payload = room.messaging.sent_messages[2]["message"]
        replayed_payload = room.messaging.sent_messages[3]["message"]
        assert room.messaging.sent_messages[2]["to"] == late_viewer
        assert replayed_input_payload["type"] == AGENT_MESSAGE_TURN_START
        assert replayed_input_payload["message_id"] == "user-message-1"
        assert replayed_input_payload["content"] == [{"type": "text", "text": "hello"}]
        assert room.messaging.sent_messages[3]["to"] == late_viewer
        assert replayed_payload["type"] == AGENT_EVENT_TURN_STARTED
        assert replayed_payload["source_message_id"] == "user-message-1"
        assert replayed_payload["content"] == [{"type": "text", "text": "hello"}]
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_with_chat_backend_sends_turn_to_open_participant() -> None:
    sender = _FakeParticipant(name="sender", participant_id="sender-id")
    viewer = _FakeParticipant(name="viewer", participant_id="viewer-id")
    room = _FakeRoom(participants=[sender, viewer], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)

    async def create_thread_id(
        start_thread: StartThread,
        sender: Participant | None,
    ) -> str:
        del start_thread
        del sender
        return "/threads/test.thread"

    supervisor = AgentSupervisor(
        agent_backends=[ChatBackend(thread_id_factory=create_thread_id)]
    )
    supervisor.add_channel(channel)

    await supervisor.start()
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                        "backend": "chat",
                    }
                },
            )
        )

        await _wait_until(
            lambda: any(
                process.thread_id == "/threads/test.thread"
                and process.state == "started"
                for process in supervisor.processes
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=sender.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_START,
                        "thread_id": "/threads/test.thread",
                        "backend": "chat",
                        "provider": "chat",
                        "model": "none",
                        "message_id": "user-message-1",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )

        def viewer_payloads() -> list[dict]:
            return [
                sent["message"]
                for sent in room.messaging.sent_messages
                if sent["to"] == viewer
            ]

        await _wait_until(lambda: len(viewer_payloads()) >= 4)

        payloads = viewer_payloads()
        assert [payload["type"] for payload in payloads] == [
            AGENT_MESSAGE_TURN_START,
            AGENT_EVENT_TURN_START_ACCEPTED,
            AGENT_EVENT_TURN_STARTED,
            AGENT_EVENT_TURN_ENDED,
        ]

        input_payload = payloads[0]
        assert input_payload["message_id"] == "user-message-1"
        assert input_payload["content"] == [{"type": "text", "text": "hello"}]
        assert input_payload["sender_name"] == "sender"

        accepted_payload = payloads[1]
        assert accepted_payload["source_message_id"] == "user-message-1"
        assert accepted_payload["content"] == [{"type": "text", "text": "hello"}]
        assert accepted_payload["sender_name"] == "sender"
        assert isinstance(accepted_payload["turn_id"], str)
        assert accepted_payload["turn_id"].strip() != ""

        assert payloads[2]["turn_id"] == accepted_payload["turn_id"]
        assert payloads[3]["turn_id"] == accepted_payload["turn_id"]
    finally:
        await supervisor.stop()


@pytest.mark.asyncio
async def test_chat_channel_agent_open_replays_pending_turn_start_as_accepted() -> None:
    sender = _FakeParticipant(name="sender", participant_id="sender-id")
    viewer = _FakeParticipant(name="viewer", participant_id="viewer-id")
    room = _FakeRoom(participants=[sender, viewer], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=sender.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_START,
                        "thread_id": "/threads/test.thread",
                        "message_id": "user-message-1",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        assert isinstance(supervisor.sent[0].data, TurnStart)

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(room.messaging.sent_messages) == 2
        input_payload = room.messaging.sent_messages[0]["message"]
        payload = room.messaging.sent_messages[1]["message"]
        assert room.messaging.sent_messages[0]["to"] == viewer
        assert input_payload["type"] == AGENT_MESSAGE_TURN_START
        assert input_payload["message_id"] == "user-message-1"
        assert input_payload["content"] == [{"type": "text", "text": "hello"}]
        assert input_payload["sender_name"] == "sender"
        assert room.messaging.sent_messages[1]["to"] == viewer
        assert payload["type"] == AGENT_EVENT_TURN_START_ACCEPTED
        assert payload["source_message_id"] == "user-message-1"
        assert "content" not in payload
        assert "sender_name" not in payload or payload["sender_name"] is None
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_agent_open_replays_pending_turn_steer_as_accepted() -> None:
    sender = _FakeParticipant(name="sender", participant_id="sender-id")
    viewer = _FakeParticipant(name="viewer", participant_id="viewer-id")
    room = _FakeRoom(participants=[sender, viewer], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=sender.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_STEER,
                        "thread_id": "/threads/test.thread",
                        "turn_id": "turn-1",
                        "message_id": "user-message-2",
                        "sender_name": "spoofed-client-name",
                        "content": [{"type": "text", "text": "wait"}],
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        assert isinstance(supervisor.sent[0].data, TurnSteer)

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        assert len(room.messaging.sent_messages) == 2
        input_payload = room.messaging.sent_messages[0]["message"]
        payload = room.messaging.sent_messages[1]["message"]
        assert room.messaging.sent_messages[0]["to"] == viewer
        assert input_payload["type"] == AGENT_MESSAGE_TURN_STEER
        assert input_payload["message_id"] == "user-message-2"
        assert input_payload["turn_id"] == "turn-1"
        assert input_payload["content"] == [{"type": "text", "text": "wait"}]
        assert input_payload["sender_name"] == "sender"
        assert room.messaging.sent_messages[1]["to"] == viewer
        assert payload["type"] == AGENT_EVENT_TURN_STEER_ACCEPTED
        assert payload["source_message_id"] == "user-message-2"
        assert payload["turn_id"] == "turn-1"
        assert "content" not in payload
        assert "sender_name" not in payload or payload["sender_name"] is None
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_publishes_turn_steered_with_tracked_input_to_open_participants() -> (
    None
):
    sender = _FakeParticipant(name="sender", participant_id="sender-id")
    viewer = _FakeParticipant(name="viewer", participant_id="viewer-id")
    room = _FakeRoom(participants=[sender, viewer], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=viewer.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_OPEN,
                        "thread_id": "/threads/test.thread",
                    }
                },
            )
        )

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=sender.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_TURN_STEER,
                        "thread_id": "/threads/test.thread",
                        "turn_id": "turn-1",
                        "message_id": "user-message-2",
                        "content": [{"type": "text", "text": "wait"}],
                    }
                },
            )
        )

        assert len(supervisor.sent) == 2
        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert isinstance(supervisor.sent[1].data, TurnSteer)
        assert supervisor.sent[1].data.sender_name == "sender"
        assert len(room.messaging.sent_messages) == 1
        input_payload = room.messaging.sent_messages[0]["message"]
        assert room.messaging.sent_messages[0]["to"] == viewer
        assert input_payload["type"] == AGENT_MESSAGE_TURN_STEER
        assert input_payload["message_id"] == "user-message-2"
        assert input_payload["content"] == [{"type": "text", "text": "wait"}]
        assert input_payload["sender_name"] == "sender"

        await channel.on_message(
            Message(
                data=TurnSteered(
                    type=AGENT_EVENT_TURN_STEERED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    source_message_id="user-message-2",
                )
            )
        )

        assert len(room.messaging.sent_messages) == 2
        sent_payload = room.messaging.sent_messages[1]["message"]
        assert room.messaging.sent_messages[1]["to"] == viewer
        assert sent_payload["type"] == AGENT_EVENT_TURN_STEERED
        assert sent_payload["source_message_id"] == "user-message-2"
        assert sent_payload["content"] == [{"type": "text", "text": "wait"}]
        assert sent_payload["sender_name"] == "sender"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_sends_agent_file_events_to_open_participants() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="opened",
                message={"path": "/threads/test.thread"},
            )
        )

        await channel.on_message(
            Message(
                data=AgentFileContentStarted(
                    type=AGENT_EVENT_FILE_CONTENT_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-file-1",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentFileContentDelta(
                    type=AGENT_EVENT_FILE_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-file-1",
                    url="room:///docs/report.pdf",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentFileContentEnded(
                    type=AGENT_EVENT_FILE_CONTENT_ENDED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-file-1",
                )
            )
        )

        assert [sent["type"] for sent in room.messaging.sent_messages] == [
            "agent-message",
            "agent-message",
            "agent-message",
        ]
        assert [sent["message"]["type"] for sent in room.messaging.sent_messages] == [
            AGENT_EVENT_FILE_CONTENT_STARTED,
            AGENT_EVENT_FILE_CONTENT_DELTA,
            AGENT_EVENT_FILE_CONTENT_ENDED,
        ]
        assert (
            room.messaging.sent_messages[1]["message"]["url"]
            == "room:///docs/report.pdf"
        )
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_translates_agent_clear_messages() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "payload": {
                        "type": AGENT_MESSAGE_THREAD_CLEAR,
                        "thread_id": "/threads/test.thread",
                        "message_id": "clear-1",
                    }
                },
            )
        )

        assert len(supervisor.sent) == 1
        clear_message = supervisor.sent[0].data
        assert isinstance(clear_message, ClearThread)
        assert clear_message.type == AGENT_MESSAGE_THREAD_CLEAR
        assert clear_message.thread_id == "/threads/test.thread"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_notifies_open_participants_when_thread_is_cleared() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="opened",
                message={"path": "/threads/test.thread"},
            )
        )

        await channel.on_message(
            Message(
                data=TurnStarted(
                    type=AGENT_EVENT_TURN_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    source_message_id="source-1",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentStarted(
                    type=AGENT_EVENT_TEXT_CONTENT_STARTED,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                )
            )
        )
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="/threads/test.thread",
                    turn_id="turn-1",
                    item_id="assistant-1",
                    text="partial",
                )
            )
        )
        room.messaging.sent_messages.clear()

        await channel.on_message(
            Message(
                data=ThreadCleared(
                    type=AGENT_EVENT_THREAD_CLEARED,
                    thread_id="/threads/test.thread",
                    source_message_id="clear-source-1",
                )
            )
        )

        assert room.messaging.sent_messages == [
            {
                "to": caller,
                "type": "agent-message",
                "message": {
                    "type": AGENT_EVENT_THREAD_CLEARED,
                    "thread_id": "/threads/test.thread",
                    "message_id": room.messaging.sent_messages[0]["message"][
                        "message_id"
                    ],
                    "source_message_id": "clear-source-1",
                },
            }
        ]
        assert channel._active_turn_ids_by_thread == {}
        assert channel._open_participant_ids_by_thread == {
            "/threads/test.thread": {caller.id}
        }
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_chat_channel_sets_threading_attributes_and_tracks_thread_list() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    pending_started = asyncio.Event()

    async def _pending_thread_list_task() -> None:
        pending_started.set()
        await asyncio.Event().wait()

    pending_task = asyncio.create_task(_pending_thread_list_task())
    channel._track_thread_list_background_task(task=pending_task)
    channel._pending_thread_list_paths.add("/threads/chat/pending.thread")
    channel._active_turn_ids_by_thread["/threads/chat/example.thread"] = "turn-1"
    channel._open_participant_ids_by_thread["/threads/chat/example.thread"] = {
        caller.id
    }
    channel._event_buffer_by_thread["/threads/chat/example.thread"] = [{"type": "x"}]
    channel._tool_argument_delta_buffer_by_thread_item[
        ("/threads/chat/example.thread", "item-1")
    ] = {"arguments": "partial"}
    channel._thread_status_by_thread["/threads/chat/example.thread"] = {
        "status": "Working"
    }
    channel._turn_input_payloads_by_message_id["message-1"] = {"type": "input"}
    await pending_started.wait()
    try:
        assert room.local_participant.set_attribute_calls == [
            ("supports_messaging_streams", True),
            ("meshagent.chatbot.threading", "default-new"),
            ("meshagent.chatbot.thread-dir", "/threads/chat"),
            ("meshagent.chatbot.thread-list", "/threads/chat/index.threadl"),
            ("empty_state_title", "How can I help you?"),
            ("supports_agent_messages", True),
        ]
        assert sync.open_calls == [
            {
                "path": "/threads/chat/index.threadl",
                "schema": thread_list_schema,
            }
        ]

        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="opened",
                message={"path": "/threads/chat/example.thread"},
            )
        )

        assert sync.document.root.get_children() == []
        assert room.messaging.sent_messages == []
    finally:
        await channel.stop(supervisor)

    assert pending_task.cancelled()
    assert channel._thread_list_background_tasks == set()
    assert channel._pending_thread_list_paths == set()
    assert channel._active_turn_ids_by_thread == {}
    assert channel._open_participant_ids_by_thread == {}
    assert channel._event_buffer_by_thread == {}
    assert channel._tool_argument_delta_buffer_by_thread_item == {}
    assert channel._thread_status_by_thread == {}
    assert channel._turn_input_payloads_by_message_id == {}
    assert room.local_participant.set_attribute_calls[-1] == (
        "supports_agent_messages",
        None,
    )
    assert sync.close_calls == ["/threads/chat/index.threadl"]


@pytest.mark.asyncio
async def test_chat_channel_does_not_bump_thread_index_on_open() -> None:
    caller = _FakeParticipant(name="caller", participant_id="caller-id")
    sync = _FakeSync()
    existing_entry = sync.document.root.append_child(
        tag_name="thread",
        attributes={
            "path": "/threads/chat/example.thread",
            "name": "Example",
            "created_at": "2024-01-01T00:00:00Z",
            "modified_at": "2024-01-01T00:00:00Z",
        },
    )
    room = _FakeRoom(
        participants=[caller],
        messaging_enabled=True,
        sync=sync,
    )
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="opened",
                message={"path": "/threads/chat/example.thread"},
            )
        )
        assert existing_entry.get_attribute("modified_at") == "2024-01-01T00:00:00Z"
    finally:
        await channel.stop(supervisor)


def test_chat_channel_bump_thread_forces_modified_at_forward_when_clock_does_not_advance() -> (
    None
):
    existing_modified_at = "2024-01-01T00:00:00Z"
    sync = _FakeSync()
    existing_entry = sync.document.root.append_child(
        tag_name="thread",
        attributes={
            "path": "/threads/chat/example.thread",
            "name": "Example",
            "created_at": existing_modified_at,
            "modified_at": existing_modified_at,
        },
    )
    room = _FakeRoom(sync=sync)
    channel = MessagingChatChannel(
        room=room,
        threading_mode="default-new",
        thread_dir="/threads/chat",
    )
    channel._thread_list_document = sync.document

    with mock.patch.object(channel, "_utc_now_iso", return_value=existing_modified_at):
        channel.bump_thread(path="/threads/chat/example.thread")

    updated_modified_at = existing_entry.get_attribute("modified_at")
    assert isinstance(updated_modified_at, str)
    assert channel._parse_iso_datetime(
        value=updated_modified_at
    ) > channel._parse_iso_datetime(value=existing_modified_at)


@pytest.mark.asyncio
async def test_websocket_chat_channel_default_authorization_uses_headers() -> None:
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room)
    request = make_mocked_request(
        "GET",
        "/agent",
        headers={
            "X-Meshagent-Participant-Id": "caller-id",
            "X-Meshagent-Participant-Name": "Caller",
        },
    )

    result = await channel._authorize_request(request)

    assert isinstance(result, Participant)
    assert result.id == "caller-id"
    assert result.get_attribute("name") == "Caller"


def test_websocket_chat_channel_does_not_expose_legacy_chat_toolkit() -> None:
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room)

    assert channel.get_exposed_toolkits() == []
    assert (
        channel.get_turn_toolkits(thread_id="/threads/test.thread", turn_id="turn-1")
        == []
    )


def test_websocket_chat_channel_accepts_token_subprotocols_for_response() -> None:
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room, protocols=("meshagent-msgpack",))
    request = make_mocked_request(
        "GET",
        "/agent",
        headers={
            "Sec-WebSocket-Protocol": (
                "meshagent-agent.jwt-value, meshagent-token.legacy-token, bearer.other-token, ignored"
            ),
        },
    )

    assert channel._response_protocols(request) == (
        "meshagent-msgpack",
        "meshagent-agent.jwt-value",
        "meshagent-token.legacy-token",
        "bearer.other-token",
    )


def test_websocket_chat_channel_advertises_msgpack_subprotocols_by_default() -> None:
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room)
    request = make_mocked_request("GET", "/agent")

    assert channel._response_protocols(request) == ("meshagent-msgpack",)


def test_websocket_chat_channel_uses_canonical_msgpack_subprotocol() -> None:
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room, protocols=("meshagent-msgpack",))
    request = make_mocked_request(
        "GET",
        "/agent",
        headers={"Sec-WebSocket-Protocol": "meshagent-msgpack"},
    )

    assert channel._response_protocols(request) == ("meshagent-msgpack",)


def test_websocket_chat_channel_assigns_connection_participant_id() -> None:
    participant = Participant(
        id="caller-id",
        attributes={"name": "Caller", "role": "user"},
    )

    first = WebSocketChatChannel._participant_for_websocket_connection(participant)
    second = WebSocketChatChannel._participant_for_websocket_connection(participant)

    assert isinstance(first, WebParticipant)
    assert isinstance(second, WebParticipant)
    assert first.id != "caller-id"
    assert second.id != "caller-id"
    assert first.id != second.id
    assert first.id == first.get_attribute("websocket_connection_id")
    assert first.get_attribute("websocket_connection_id") != second.get_attribute(
        "websocket_connection_id"
    )
    assert first.get_attribute("base_participant_id") == "caller-id"
    assert first.get_attribute("name") == "Caller"
    assert first.get_attribute("role") == "user"


def test_websocket_chat_connection_is_storage_only_dataclass() -> None:
    participant = _FakeParticipant(name="Caller", participant_id="caller-id")
    websocket = _FakeWebSocket()

    connection = chat_channel_module._WebSocketChatConnection(
        participant=participant,
        websocket=websocket,
    )

    assert connection.participant is participant
    assert connection.websocket is websocket
    assert set(connection.__dataclass_fields__) == {"participant", "websocket"}


def test_msgpack_websocket_chat_encoding_round_trips_agent_message() -> None:
    encoding = MsgpackWebSocketChatEncoding()
    message = TurnStart(
        type=AGENT_MESSAGE_TURN_START,
        thread_id="thread-1",
        content=[AgentTextContent(type="text", text="hello")],
    )

    encoded = encoding.encode(message)
    decoded = encoding.decode(WSMessage(WSMsgType.BINARY, encoded, None))

    assert isinstance(decoded, TurnStart)
    assert decoded.thread_id == "thread-1"
    assert decoded.content == message.content


def test_msgpack_websocket_chat_encoding_serializes_tool_result_content() -> None:
    encoding = MsgpackWebSocketChatEncoding()
    message = AgentToolCallEnded(
        type=AGENT_EVENT_TOOL_CALL_ENDED,
        thread_id="thread-1",
        turn_id="turn-1",
        item_id="tool-call-1",
        result=TextContent(text="done"),
    )

    encoded = encoding.encode(message)
    decoded = encoding.decode(WSMessage(WSMsgType.BINARY, encoded, None))

    assert isinstance(decoded, AgentToolCallEnded)
    assert isinstance(decoded.result, TextContent)
    assert decoded.result.text == "done"


class _RecordingWebSocketEncoding:
    def __init__(self) -> None:
        self.encoded_messages: list[AgentThreadStatus] = []

    def encode(self, message):
        self.encoded_messages.append(message)
        return b"encoded"

    def decode(self, message):
        del message
        raise NotImplementedError


class _FakeWebSocket:
    def __init__(self, *, send_delay: float = 0) -> None:
        self.closed = False
        self.sent_bytes: list[bytes] = []
        self.sent_strings: list[str] = []
        self.send_delay = send_delay

    async def send_bytes(self, data: bytes) -> None:
        if self.send_delay > 0:
            await asyncio.sleep(self.send_delay)
        self.sent_bytes.append(data)

    async def send_str(self, data: str) -> None:
        if self.send_delay > 0:
            await asyncio.sleep(self.send_delay)
        self.sent_strings.append(data)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_websocket_chat_channel_uses_swappable_encoding_for_outbound_messages() -> (
    None
):
    encoding = _RecordingWebSocketEncoding()
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    websocket = _FakeWebSocket()
    channel = WebSocketChatChannel(room=_FakeRoom(), encoding=encoding)
    channel._register_connection(
        connection=chat_channel_module._WebSocketChatConnection(
            participant=caller,
            websocket=websocket,
        )
    )

    channel.send_agent_message_to_participant(
        participant=caller,
        payload=AgentThreadStatus(
            type=AGENT_EVENT_THREAD_STATUS,
            thread_id="thread-1",
            status="Thinking",
        ),
    )
    await asyncio.sleep(0)

    assert websocket.sent_bytes == [b"encoded"]
    assert len(encoding.encoded_messages) == 1
    assert encoding.encoded_messages[0].thread_id == "thread-1"


@pytest.mark.asyncio
async def test_websocket_chat_channel_sends_outbound_messages_in_order() -> None:
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    websocket = _FakeWebSocket(send_delay=0.01)
    channel = WebSocketChatChannel(room=_FakeRoom())
    channel._register_connection(
        connection=chat_channel_module._WebSocketChatConnection(
            participant=caller,
            websocket=websocket,
        )
    )

    first = AgentThreadStatus(
        type=AGENT_EVENT_THREAD_STATUS,
        thread_id="thread-1",
        status="first",
    )
    second = AgentThreadStatus(
        type=AGENT_EVENT_THREAD_STATUS,
        thread_id="thread-1",
        status="second",
    )
    channel.send_agent_message_to_participant(participant=caller, payload=first)
    channel.send_agent_message_to_participant(participant=caller, payload=second)

    await asyncio.gather(*channel._send_tasks)

    encoding = MsgpackWebSocketChatEncoding()
    decoded = [
        encoding.decode(WSMessage(WSMsgType.BINARY, payload, None))
        for payload in websocket.sent_bytes
    ]
    assert [message.status for message in decoded] == ["first", "second"]


@pytest.mark.asyncio
async def test_websocket_chat_channel_routes_decoded_agent_message_with_participant() -> (
    None
):
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        channel._handle_websocket_agent_message(
            sender=caller,
            agent_message=TurnStart(
                type=AGENT_MESSAGE_TURN_START,
                thread_id="thread-1",
                sender_name="spoofed-client-name",
                content=[AgentTextContent(type="text", text="hello")],
            ),
        )
    finally:
        await channel.stop(supervisor)

    assert len(supervisor.sent) == 1
    assert supervisor.sent[0].sender is caller
    assert isinstance(supervisor.sent[0].data, TurnStart)
    assert supervisor.sent[0].data.sender_name == "Caller"


@pytest.mark.asyncio
async def test_websocket_chat_channel_rejects_before_channel_is_started() -> None:
    room = _FakeRoom()
    channel = WebSocketChatChannel(
        room=room,
        authorize=lambda request: _FakeParticipant(
            name="Caller",
            participant_id="caller-id",
        ),
    )
    request = make_mocked_request("GET", "/messages")

    with pytest.raises(web.HTTPBadRequest) as exc:
        await channel.websocket_handler(request)

    assert exc.value.reason == "chat channel is not started"


@pytest.mark.asyncio
async def test_websocket_chat_channel_handler_receives_msgpack_agent_message() -> None:
    room = _FakeRoom()
    count_updates: list[dict[str, int]] = []
    channel = WebSocketChatChannel(
        room=room,
        on_participant_counts_changed=count_updates.append,
    )
    supervisor = _RecordingSupervisor()
    app = web.Application()
    app.router.add_get("/agent", channel.websocket_handler)
    client = TestClient(TestServer(app))

    await channel.start(supervisor)
    await client.start_server()
    try:
        websocket = await client.ws_connect(
            "/agent",
            headers={
                "X-Meshagent-Participant-Id": "caller-id",
                "X-Meshagent-Participant-Name": "Caller",
            },
            protocols=("meshagent-msgpack",),
        )

        encoding = MsgpackWebSocketChatEncoding()
        handshake = encoding.decode(await websocket.receive())
        assert isinstance(handshake, AgentConnectionStatus)
        assert handshake.status == "connected"
        assert handshake.participant_id is not None
        assert handshake.participant_id != "caller-id"
        await websocket.send_bytes(
            encoding.encode(
                OpenThread(
                    type=AGENT_MESSAGE_THREAD_OPEN,
                    thread_id="/threads/test.thread",
                )
            )
        )

        await _wait_until(lambda: len(supervisor.sent) == 1)
        await websocket.close()
        await _wait_until(lambda: count_updates == [{"user": 1}, {}])
    finally:
        await client.close()
        await channel.stop(supervisor)

    assert websocket.protocol == "meshagent-msgpack"
    assert [type(message.data) for message in supervisor.lifecycle] == [
        ParticipantConnect,
        ParticipantDisconnect,
    ]
    assert isinstance(supervisor.sent[0].data, OpenThread)
    assert supervisor.sent[0].data.thread_id == "/threads/test.thread"
    assert supervisor.sent[0].sender is not None
    assert supervisor.sent[0].sender.id == handshake.participant_id
    assert supervisor.sent[0].sender.get_attribute("base_participant_id") == "caller-id"
    assert (
        supervisor.sent[0].sender.get_attribute("websocket_connection_id")
        == supervisor.sent[0].sender.id
    )
    assert channel._connections_by_participant_id == {}
    assert channel._participants_by_id == {}


@pytest.mark.asyncio
async def test_websocket_chat_channel_sends_participant_disconnect_on_disconnect() -> (
    None
):
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    room = _FakeRoom()
    count_updates: list[dict[str, int]] = []
    channel = WebSocketChatChannel(
        room=room,
        on_participant_counts_changed=count_updates.append,
    )
    supervisor = _RecordingSupervisor()
    connection = chat_channel_module._WebSocketChatConnection(
        participant=caller,
        websocket=_FakeWebSocket(),
    )

    await channel.start(supervisor)
    try:
        channel._register_connection(connection=connection)
        channel._handle_websocket_agent_message(
            sender=caller,
            agent_message=OpenThread(
                type=AGENT_MESSAGE_THREAD_OPEN,
                thread_id="thread-1",
            ),
        )
        channel._handle_websocket_agent_message(
            sender=caller,
            agent_message=OpenThread(
                type=AGENT_MESSAGE_THREAD_OPEN,
                thread_id="thread-2",
            ),
        )

        channel._unregister_connection(connection=connection)
    finally:
        await channel.stop(supervisor)

    assert [type(message.data) for message in supervisor.lifecycle] == [
        ParticipantConnect,
        ParticipantDisconnect,
    ]
    assert [type(message.data) for message in supervisor.sent] == [
        OpenThread,
        OpenThread,
    ]
    assert count_updates == [{"user": 1}, {}]
    assert channel._open_participant_ids_by_thread == {}


@pytest.mark.asyncio
async def test_messaging_chat_channel_sends_participant_lifecycle_messages() -> None:
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    viewer = _FakeParticipant(name="Viewer", participant_id="viewer-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        assert room.messaging.handler_counts() == {
            "message": 1,
            "participant_added": 1,
            "participant_removed": 1,
            "messaging_enabled": 1,
            "stream_requested": 1,
        }
        channel._handle_agent_control_payload(
            sender=caller,
            payload=OpenThread(
                type=AGENT_MESSAGE_THREAD_OPEN,
                thread_id="thread-1",
            ).model_dump(mode="json"),
        )

        room.messaging.add_participant(viewer)
        room.messaging.remove_participant(caller.id)
    finally:
        await channel.stop(supervisor)

    assert room.messaging.handler_counts() == {
        "message": 0,
        "participant_added": 0,
        "participant_removed": 0,
        "messaging_enabled": 0,
        "stream_requested": 0,
    }
    assert room.local_participant.get_attribute("supports_messaging_streams") is None
    assert [message.data.participant_id for message in supervisor.lifecycle] == [
        "caller-id",
        "viewer-id",
        "caller-id",
        "viewer-id",
    ]
    assert [type(message.data) for message in supervisor.lifecycle] == [
        ParticipantConnect,
        ParticipantConnect,
        ParticipantDisconnect,
        ParticipantDisconnect,
    ]
    assert channel._open_participant_ids_by_thread == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "channel_type",
    [LegacyMessagingChatChannel, MessagingChatChannel],
)
async def test_messaging_chat_channels_match_for_legacy_thread_messages(
    channel_type,
) -> None:
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    room = _FakeRoom(participants=[caller], messaging_enabled=True)
    channel = channel_type(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        expected_stream_support = True if channel_type is MessagingChatChannel else None
        assert (
            room.local_participant.get_attribute("supports_messaging_streams")
            is expected_stream_support
        )
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=caller.id,
                type="agent-message",
                message={
                    "type": AGENT_MESSAGE_THREAD_OPEN,
                    "thread_id": "thread-1",
                    "load": False,
                },
            )
        )
        assert len(supervisor.sent) == 1
        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert supervisor.sent[0].sender is caller
        assert channel._open_participant_ids_by_thread == {"thread-1": {"caller-id"}}
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_current_messaging_chat_channel_handles_stream_and_legacy_clients_together() -> (
    None
):
    legacy = _FakeParticipant(name="Legacy", participant_id="legacy-id")
    streaming = _FakeParticipant(name="Streaming", participant_id="streaming-id")
    room = _FakeRoom(
        participants=[legacy, streaming],
        messaging_enabled=True,
    )
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()
    request = _FakeIncomingMessagingStreamRequest(
        stream_id="stream-1",
        from_participant_id=streaming.id,
        message={
            "type": AGENT_MESSAGE_THREAD_OPEN,
            "thread_id": "stream-thread",
            "load": False,
        },
        type=MESSAGING_CHAT_THREAD_SUBSCRIBE_TYPE,
    )

    await channel.start(supervisor)
    try:
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=legacy.id,
                type="agent-message",
                message={
                    "type": AGENT_MESSAGE_THREAD_OPEN,
                    "thread_id": "legacy-thread",
                    "load": False,
                },
            )
        )
        room.messaging.emit_stream_request(request)
        await _wait_until(
            lambda: (streaming.id, "stream-thread") in channel._thread_streams
        )

        channel._send_agent_payload_nowait(
            participant=streaming,
            payload={
                "type": AGENT_EVENT_TEXT_CONTENT_DELTA,
                "thread_id": "stream-thread",
                "turn_id": "turn-1",
                "item_id": "item-1",
                "delta": "hello",
            },
        )
        assert [
            message["message"]["delta"] for message in request.stream.sent_messages
        ] == ["hello"]
        assert [message.data.thread_id for message in supervisor.sent] == [
            "legacy-thread",
            "stream-thread",
        ]

        await request.stream.close()
        await _wait_until(
            lambda: (streaming.id, "stream-thread") not in channel._thread_streams
        )
        assert isinstance(supervisor.sent[-1].data, CloseThread)
        assert supervisor.sent[-1].data.thread_id == "stream-thread"
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_thread_subscription_processes_open_before_immediate_live_message() -> (
    None
):
    streaming = _FakeParticipant(name="Streaming", participant_id="streaming-id")
    room = _FakeRoom(participants=[streaming], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()
    request = _FakeIncomingMessagingStreamRequest(
        stream_id="stream-ordering",
        from_participant_id=streaming.id,
        type=MESSAGING_CHAT_THREAD_SUBSCRIBE_TYPE,
        message={
            "type": AGENT_MESSAGE_THREAD_OPEN,
            "thread_id": "ordered-thread",
            "load": False,
        },
    )

    await channel.start(supervisor)
    try:
        room.messaging.emit_stream_request(request)
        request.stream.push(
            RoomMessage(
                from_participant_id=streaming.id,
                type="agent-message",
                message={
                    "type": AGENT_MESSAGE_TURN_START,
                    "thread_id": "ordered-thread",
                    "content": [],
                },
            )
        )
        await _wait_until(lambda: len(supervisor.sent) >= 2)

        assert isinstance(supervisor.sent[0].data, OpenThread)
        assert isinstance(supervisor.sent[1].data, TurnStart)
    finally:
        await request.stream.close()
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_websocket_chat_channel_drops_client_lifecycle_messages() -> None:
    caller = _FakeParticipant(name="Caller", participant_id="caller-id")
    room = _FakeRoom()
    channel = WebSocketChatChannel(room=room)
    supervisor = _RecordingSupervisor()

    await channel.start(supervisor)
    try:
        channel._handle_websocket_agent_message(
            sender=caller,
            agent_message=ParticipantDisconnect(
                type="meshagent.agent.participant.disconnect",
                participant_id=caller.id,
            ),
        )
        channel._handle_websocket_agent_message(
            sender=caller,
            agent_message=ParticipantConnect(
                type="meshagent.agent.participant.connect",
                participant_id=caller.id,
            ),
        )
    finally:
        await channel.stop(supervisor)

    assert supervisor.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["legacy", "open", "load", "stream", "websocket"])
@pytest.mark.parametrize("isolation", ["participant", "global"])
async def test_thread_subscription_delivery_requires_current_authorization(
    transport, isolation
):
    from meshagent.agents.process import ChannelParticipant, ParticipantInfo

    owner = _FakeParticipant(name="Owner", participant_id="owner-id")
    outsider = _FakeParticipant(name="Outsider", participant_id="outsider-id")
    room = _FakeRoom(participants=[owner, outsider], messaging_enabled=True)
    channel = (
        WebSocketChatChannel(room=room)
        if transport == "websocket"
        else MessagingChatChannel(room=room)
    )
    supervisor = _RecordingSupervisor()
    supervisor.set_thread_isolation(isolation)
    await channel.start(supervisor)
    sockets = {}
    streams = {}
    try:
        for participant in [owner, outsider]:
            record = ChannelParticipant(
                channel_id=channel.channel_id,
                participant=ParticipantInfo.from_participant(participant),
            )
            supervisor._participants_by_client_id[record.key] = record
            if transport == "websocket":
                websocket = _FakeWebSocket()
                sockets[participant.id] = websocket
                channel._register_connection(
                    connection=chat_channel_module._WebSocketChatConnection(
                        participant=participant, websocket=websocket
                    )
                )
        await supervisor.register_new_thread(thread_id="private-thread", sender=owner)
        channel._event_buffer_by_thread["private-thread"] = [
            {
                "type": AGENT_EVENT_TEXT_CONTENT_DELTA,
                "thread_id": "private-thread",
                "turn_id": "turn-1",
                "item_id": "item-1",
                "text": "secret replay",
            }
        ]
        channel._thread_status_by_thread["private-thread"] = {
            "type": AGENT_EVENT_THREAD_STATUS,
            "thread_id": "private-thread",
            "status": "private status",
        }
        channel._tool_argument_delta_buffer_by_thread_item[
            ("private-thread", "tool-1")
        ] = {
            "type": AGENT_EVENT_TOOL_CALL_ARGUMENTS_DELTA,
            "thread_id": "private-thread",
            "turn_id": "turn-1",
            "item_id": "tool-1",
            "delta": "secret argument",
        }
        channel._turn_input_payloads_by_message_id["pending-1"] = {
            "type": AGENT_MESSAGE_TURN_START,
            "thread_id": "private-thread",
            "content": [],
        }
        # Changing a live display name cannot replace the registered identity.
        outsider._attributes["name"] = "Owner"
        for participant in [owner, outsider]:
            payload = {
                "type": AGENT_MESSAGE_THREAD_OPEN,
                "thread_id": "private-thread",
                "load": transport == "load",
            }
            if transport == "stream":
                request = _FakeIncomingMessagingStreamRequest(
                    stream_id=participant.id,
                    from_participant_id=participant.id,
                    message=payload,
                    type=MESSAGING_CHAT_THREAD_SUBSCRIBE_TYPE,
                )
                streams[participant.id] = request.stream
                room.messaging.emit_stream_request(request)
                await _wait_until(
                    lambda: (
                        (participant.id, "private-thread") in channel._thread_streams
                    )
                )
            elif transport == "legacy":
                room.messaging.emit_message(
                    RoomMessage(
                        from_participant_id=participant.id,
                        type="opened",
                        message={"path": "private-thread"},
                    )
                )
            elif transport == "websocket":
                channel._handle_agent_control_payload(
                    payload=payload, sender=participant
                )
            else:
                room.messaging.emit_message(
                    RoomMessage(
                        from_participant_id=participant.id,
                        type="agent-message",
                        message={"payload": payload},
                    )
                )
        if isolation == "participant" and transport != "legacy":
            for participant in [owner, outsider]:
                await supervisor._route(
                    Message(
                        data=OpenThread(
                            type=AGENT_MESSAGE_THREAD_OPEN,
                            thread_id="private-thread",
                            load=transport == "load",
                        ),
                        sender=participant,
                        source=channel,
                    )
                )
        await channel.on_message(
            Message(
                data=AgentTextContentDelta(
                    type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                    thread_id="private-thread",
                    turn_id="turn-1",
                    item_id="item-1",
                    text="secret live",
                )
            )
        )
        channel._publish_thread_status_to_open_participants(
            thread_id="private-thread",
            status=AgentThreadStatus(
                type=AGENT_EVENT_THREAD_STATUS,
                thread_id="private-thread",
                status="private live status",
            ),
        )
        channel._broadcast_inbound_turn_input(
            message=TurnStart(
                type=AGENT_MESSAGE_TURN_START,
                thread_id="private-thread",
                content=[AgentTextContent(type="text", text="secret input")],
            ),
            sender=owner,
        )
        if transport == "websocket":
            await asyncio.gather(*channel._send_tasks)
            counts = {
                key: len(value.sent_bytes) + len(value.sent_strings)
                for key, value in sockets.items()
            }
        elif transport == "stream":
            counts = {key: len(value.sent_messages) for key, value in streams.items()}
        else:
            counts = {
                p.id: sum(m["to"].id == p.id for m in room.messaging.sent_messages)
                for p in [owner, outsider]
            }
        assert counts[owner.id] >= 2
        assert (
            counts[outsider.id] == 0
            if isolation == "participant"
            else counts[outsider.id] >= 3
        )
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
async def test_websocket_subscription_rechecks_authorization_after_queued_send():
    from meshagent.agents.process import ChannelParticipant, ParticipantInfo

    caller = _FakeParticipant(name="Owner", participant_id="owner-id")
    channel = WebSocketChatChannel(room=_FakeRoom())
    supervisor = _RecordingSupervisor()
    supervisor.set_thread_isolation("participant")
    await channel.start(supervisor)
    websocket = _FakeWebSocket()
    try:
        channel._register_connection(
            connection=chat_channel_module._WebSocketChatConnection(
                participant=caller, websocket=websocket
            )
        )
        record = ChannelParticipant(
            channel_id=channel.channel_id,
            participant=ParticipantInfo.from_participant(caller),
        )
        supervisor._participants_by_client_id[record.key] = record
        await supervisor.register_new_thread(thread_id="private-thread", sender=caller)
        channel._register_open_participant(
            thread_id="private-thread", participant_id=caller.id
        )
        gate = asyncio.Event()
        previous = asyncio.create_task(gate.wait())
        channel._send_tasks_by_participant_id[caller.id] = previous
        channel._publish_thread_status_to_open_participants(
            thread_id="private-thread",
            status=AgentThreadStatus(
                type=AGENT_EVENT_THREAD_STATUS,
                thread_id="private-thread",
                status="private",
            ),
        )
        supervisor._participants_by_client_id.pop(record.key)
        gate.set()
        await asyncio.gather(*channel._send_tasks)
        assert websocket.sent_bytes == []
        assert websocket.sent_strings == []
    finally:
        await channel.stop(supervisor)


def test_thread_receive_policy_does_not_acquire_unknown_owner():
    from meshagent.agents.process import ChannelParticipant, ParticipantInfo

    supervisor = AgentSupervisor()
    supervisor.set_thread_isolation("participant")
    caller = _FakeParticipant(name="Owner", participant_id="owner-id")
    record = ChannelParticipant(
        channel_id=7, participant=ParticipantInfo.from_participant(caller)
    )
    supervisor._participants_by_client_id[record.key] = record
    assert not supervisor.can_receive_thread_events(
        channel_id=7, participant_id=caller.id, thread_id="unknown"
    )
    assert supervisor.thread_namespace(thread_id="unknown") is None
    supervisor._thread_namespace_by_thread_id["known"] = caller.id
    assert supervisor.can_receive_thread_events(
        channel_id=7, participant_id=caller.id, thread_id="known"
    )
    assert not supervisor.can_receive_thread_events(
        channel_id=8, participant_id=caller.id, thread_id="known"
    )


@pytest.mark.asyncio
async def test_isolated_replay_waits_for_queued_participant_registration():
    owner = _FakeParticipant(name="Owner", participant_id="owner-id")
    room = _FakeRoom(participants=[owner], messaging_enabled=True)
    channel = MessagingChatChannel(room=room)
    supervisor = _RecordingSupervisor()
    supervisor.set_thread_isolation("participant")
    await supervisor.register_new_thread(thread_id="private-thread", sender=owner)
    await channel.start(supervisor)
    try:
        channel._event_buffer_by_thread["private-thread"] = [
            {
                "type": AGENT_EVENT_TEXT_CONTENT_DELTA,
                "thread_id": "private-thread",
                "turn_id": "turn-1",
                "item_id": "item-1",
                "text": "buffered",
            }
        ]
        room.messaging.emit_message(
            RoomMessage(
                from_participant_id=owner.id,
                type="agent-message",
                message={
                    "type": AGENT_MESSAGE_THREAD_OPEN,
                    "thread_id": "private-thread",
                    "load": False,
                },
            )
        )
        assert room.messaging.sent_messages == []
        # Drain the same lifecycle/open order as the real supervisor queue.
        for lifecycle in supervisor.lifecycle:
            await supervisor._route(lifecycle)
        await supervisor._route(supervisor.sent[-1])
        assert [m["message"]["text"] for m in room.messaging.sent_messages] == [
            "buffered"
        ]
    finally:
        await channel.stop(supervisor)


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [False, True])
async def test_loaded_history_rechecks_access_after_queued_websocket_send(revoke):
    from meshagent.agents.process import (
        ChannelParticipant,
        ChatAgentProcess,
        ParticipantInfo,
    )

    owner = _FakeParticipant(name="Owner", participant_id="owner-id")
    channel = WebSocketChatChannel(room=_FakeRoom())
    supervisor = _RecordingSupervisor()
    supervisor.set_thread_isolation("participant")
    await channel.start(supervisor)
    websocket = _FakeWebSocket()
    replay = None
    gate = asyncio.Event()
    try:
        channel._register_connection(
            connection=chat_channel_module._WebSocketChatConnection(
                participant=owner, websocket=websocket
            )
        )
        record = ChannelParticipant(
            channel_id=channel.channel_id,
            participant=ParticipantInfo.from_participant(owner),
        )
        supervisor._participants_by_client_id[record.key] = record
        await supervisor.register_new_thread(thread_id="private-thread", sender=owner)
        process = ChatAgentProcess(thread_id="private-thread")
        process._agent_messages.append(
            AgentTextContentDelta(
                type=AGENT_EVENT_TEXT_CONTENT_DELTA,
                thread_id="private-thread",
                turn_id="turn-1",
                item_id="text-1",
                text="private history",
            )
        )
        channel._send_tasks_by_participant_id[owner.id] = asyncio.create_task(
            gate.wait()
        )
        replay = asyncio.create_task(
            process.on_message(
                Message(
                    data=OpenThread(
                        type=AGENT_MESSAGE_THREAD_OPEN,
                        thread_id="private-thread",
                        load=True,
                    ),
                    sender=owner,
                    source=channel,
                )
            )
        )
        async with asyncio.timeout(2):
            while not channel._send_tasks:
                await asyncio.sleep(0)
        if revoke:
            supervisor._participants_by_client_id.pop(record.key)
        gate.set()
        await replay
        if revoke:
            assert websocket.sent_strings == []
            assert websocket.sent_bytes == []
        else:
            messages = [
                channel._encoding.decode(
                    WSMessage(type=WSMsgType.BINARY, data=value, extra=None)
                )
                for value in websocket.sent_bytes
            ]
            assert [message.type for message in messages] == [
                AGENT_EVENT_TEXT_CONTENT_DELTA,
                "meshagent.agent.thread.loaded",
            ]
            assert messages[0].text == "private history"
    finally:
        gate.set()
        if replay is not None:
            await replay
        await channel.stop(supervisor)
