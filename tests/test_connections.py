import asyncio, unittest
from unittest import mock

from lab import pool_local
from step_trace.connections import roomy


class Connections(unittest.TestCase):
    """Eight requests hold a connection each. Two more, a second later, wait for an answer to end unless there is room."""
    def accepted(self, connections): return sorted(asyncio.run(pool_local.trial(connections, connections, [0.0] * 8 + [1.0] * 2, [5.0] * 10))[0])
    def test_requests_past_the_limit_wait(self): self.assertGreater(self.accepted(8)[-1], 3.0)
    def test_with_room_none_waits(self): self.assertLess(self.accepted(16)[-1], 2.0)

    def test_heartbeats_and_samples_keep_separate_pools(self):
        from looper_sdk import ServiceClient, service
        pools, real = [], service.httpx.AsyncClient
        def client(**given): pools.append(given["transport"]); return real(**given)
        async def refuse(*_): raise ConnectionError("no network in this test")
        with mock.patch.object(service.httpx, "AsyncClient", client), mock.patch.object(service, "open_session", refuse):
            with self.assertRaises(ConnectionError): asyncio.run(ServiceClient.Config(project="p").build(runtime=roomy(300)))
        self.assertEqual(len(pools), 2); self.assertIsNot(*pools)
        self.assertEqual([p._pool._max_connections for p in pools], [300, 300])
