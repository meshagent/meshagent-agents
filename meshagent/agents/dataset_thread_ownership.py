"""Write-once ownership stored alongside dataset thread metadata."""

import hashlib
import uuid

import pyarrow as pa

from meshagent.api.room_server_client import DatasetsClient


class DatasetThreadOwnership:
    def __init__(self, *, client: DatasetsClient, namespace: list[str]) -> None:
        self._client = client
        self._namespace = namespace

    @staticmethod
    def _prefix(path: str) -> str:
        # No participant-controlled spelling becomes a dataset path component.
        return "_thread_owner_" + hashlib.sha256(path.encode("utf-8")).hexdigest() + "_"

    async def _claims(self, path: str) -> list[str]:
        prefix = self._prefix(path)
        return [
            table
            for table in await self._client.list_tables(namespace=self._namespace)
            if table.startswith(prefix)
        ]

    async def get_thread_owner(self, *, path: str) -> str | None:
        claims = await self._claims(path)
        # The dataset catalog does not provide compare-and-set. Preserve every
        # competing claim in a unique table and deny conflicting ownership.
        if len(claims) != 1:
            return None
        rows = (
            await self._client.search(
                table=claims[0],
                namespace=self._namespace,
                limit=2,
            )
        ).to_pylist()
        if len(rows) != 1 or rows[0].get("path") != path:
            return None
        owner = rows[0].get("owner_id")
        return owner if isinstance(owner, str) and owner else None

    async def claim_thread_owner(self, *, path: str, owner_id: str) -> None:
        if not owner_id or not path:
            raise ValueError("thread path and owner ID are required")
        if await self._claims(path):
            raise ValueError("thread ownership cannot be reassigned")
        schema = pa.schema(
            [
                pa.field("path", pa.string(), nullable=False),
                pa.field("owner_id", pa.string(), nullable=False),
            ]
        )
        await self._client.create_table_with_schema(
            name=self._prefix(path) + uuid.uuid4().hex,
            schema=schema,
            data=pa.Table.from_pylist(
                [{"path": path, "owner_id": owner_id}], schema=schema
            ),
            mode="create",
            namespace=self._namespace,
        )
        if await self.get_thread_owner(path=path) != owner_id:
            raise ValueError("conflicting thread ownership claims")
