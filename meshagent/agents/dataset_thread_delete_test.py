from unittest import mock

import pyarrow as pa
import pytest

from meshagent.agents.dataset_thread_storage import DatasetThreadStorage
from meshagent.api.room_server_client import DatasetsClient

pytestmark = pytest.mark.asyncio


@pytest.fixture
def datasets():
    client = mock.create_autospec(DatasetsClient, instance=True)
    client.list_tables.return_value = ["index"]
    return client


@pytest.mark.parametrize(
    "path",
    [
        "dataset://private/payroll",
        "dataset://threads/bob/main",
        "dataset://threads/alice-extra/main",
        "dataset://threads/alice/nested/main",
        "dataset://threads/alice",
        "dataset://threads/alice/index",
        "dataset://threads/alice//index/",
        "dataset://threads/alice/../payroll",
        "dataset://threads/alice/..",
        "dataset://threads/alice/.",
        "dataset://threads/alice/..\\payroll",
        "dataset://threads/alice/in\0dex",
    ],
)
async def test_dataset_thread_delete_rejects_unowned_targets_before_calls(
    datasets, path
):
    storage = DatasetThreadStorage(client=datasets, thread_dir="threads/alice")
    with pytest.raises(ValueError, match="owned thread"):
        await storage.delete_thread(path=path)
    assert datasets.mock_calls == []


@pytest.mark.parametrize(
    "directory", ["threads/alice", "dataset://threads/alice/", " /threads//alice/ "]
)
@pytest.mark.parametrize(
    "name", ["main", "team's-thread", "42e6c2a7-3c5e-4d7a-9000-349fc05ecb18"]
)
async def test_dataset_thread_delete_preserves_owned_names(datasets, directory, name):
    storage = DatasetThreadStorage(client=datasets, thread_dir=directory)
    path = f"dataset://threads/alice/{name}"
    datasets.search.return_value = pa.Table.from_pylist([{"path": path}])
    await storage.delete_thread(path=path)
    datasets.drop_table.assert_awaited_once_with(
        name=name, namespace=["threads", "alice"], ignore_missing=True
    )


async def test_dataset_thread_delete_preserves_generic_catalog_cleanup(datasets):
    storage = DatasetThreadStorage(client=datasets, thread_dir="threads/alice")
    await storage.delete_thread(
        path="stream://threads/alice/main", delete_storage=False
    )
    datasets.delete.assert_awaited_once_with(
        table="index",
        namespace=["threads", "alice"],
        where="path = 'stream://threads/alice/main'",
    )
    datasets.drop_table.assert_not_awaited()


async def test_dataset_thread_delete_preserves_pending_catalog_registration(datasets):
    # Metadata naming publishes the catalog asynchronously after ThreadCreated.
    datasets.search.return_value = pa.Table.from_pylist([])
    storage = DatasetThreadStorage(client=datasets, thread_dir="threads/alice")
    await storage.delete_thread(path="dataset://threads/alice/main")
    datasets.drop_table.assert_awaited_once_with(
        name="main", namespace=["threads", "alice"], ignore_missing=True
    )

    datasets.search.assert_not_awaited()
