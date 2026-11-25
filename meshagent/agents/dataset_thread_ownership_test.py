import asyncio

import pyarrow as pa
import pytest

from meshagent.agents.dataset_thread_ownership import DatasetThreadOwnership
from meshagent.agents.dataset_thread_storage import DatasetThreadStorage


class _Datasets:
    def __init__(self):
        self.tables = {}
        self.concurrent = False
        self.arrivals = 0
        self.both_arrived = asyncio.Event()

    async def list_tables(self, *, namespace):
        return [name for ns, name in self.tables if ns == tuple(namespace)]

    async def create_table_with_schema(self, *, name, schema, data, mode, namespace):
        assert mode == "create"
        assert data.schema == schema
        if self.concurrent:
            self.arrivals += 1
            if self.arrivals == 2:
                self.both_arrived.set()
            await self.both_arrived.wait()
        key = (tuple(namespace), name)
        assert key not in self.tables
        self.tables[key] = data

    async def search(self, *, table, namespace, limit):
        return self.tables[(tuple(namespace), table)].slice(0, limit)


@pytest.mark.asyncio
async def test_dataset_owners_survive_repository_recreation_and_cannot_be_overwritten():
    client = _Datasets()
    first = DatasetThreadStorage(client=client, thread_dir="threads")
    await first.claim_thread_owner(path="dataset://threads/private", owner_id="owner")
    restarted = DatasetThreadStorage(client=client, thread_dir="threads")
    assert await restarted.get_thread_owner(path="dataset://threads/private") == "owner"
    for owner in ["attacker", "owner"]:
        with pytest.raises(ValueError):
            await restarted.claim_thread_owner(
                path="dataset://threads/private", owner_id=owner
            )
    assert len(client.tables) == 1
    assert await restarted.get_thread_owner(path="dataset://threads/legacy") is None
    assert (
        await DatasetThreadStorage(client=client, thread_dir="other").get_thread_owner(
            path="dataset://threads/private"
        )
        is None
    )


@pytest.mark.asyncio
async def test_dataset_concurrent_claims_fail_closed_without_overwriting_records():
    client = _Datasets()
    client.concurrent = True
    stores = [
        DatasetThreadOwnership(client=client, namespace=["threads"]) for _ in range(2)
    ]
    await asyncio.gather(
        stores[0].claim_thread_owner(path="thread", owner_id="first"),
        stores[1].claim_thread_owner(path="thread", owner_id="second"),
        return_exceptions=True,
    )
    assert len(client.tables) == 2
    for store in stores:
        assert await store.get_thread_owner(path="thread") is None
    assert {t.to_pylist()[0]["owner_id"] for t in client.tables.values()} == {
        "first",
        "second",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"path": "wrong", "owner_id": "owner"}],
        [{"path": "thread", "owner_id": ""}],
        [{"path": "thread", "owner_id": "owner"}] * 2,
    ],
)
async def test_malformed_dataset_ownership_is_never_adopted(records):
    client = _Datasets()
    store = DatasetThreadOwnership(client=client, namespace=["threads"])
    await store.claim_thread_owner(path="thread", owner_id="owner")
    key = next(iter(client.tables))
    client.tables[key] = pa.Table.from_pylist(records, schema=client.tables[key].schema)
    assert await store.get_thread_owner(path="thread") is None
    with pytest.raises(ValueError):
        await store.claim_thread_owner(path="thread", owner_id="attacker")
