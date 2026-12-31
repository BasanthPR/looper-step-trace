import asyncio
import unittest
from unittest import mock

from looper_sdk import ServiceClient, service

from lab import pool_local
from step_trace.connections import roomy


class ConnectionLimitTest(unittest.TestCase):
    """Eight requests hold a connection each. Two more arrive a second later."""

    def slowest_acceptance(self, connections):
        starts = [0.0] * 8 + [1.0] * 2
        holds = [5.0] * 10
        accepted, _ = asyncio.run(pool_local.trial(connections, connections, starts, holds))
        return max(accepted)

    def test_requests_past_the_limit_wait_for_an_answer_to_end(self):
        self.assertGreater(self.slowest_acceptance(8), 3.0)

    def test_with_room_none_waits(self):
        self.assertLess(self.slowest_acceptance(16), 2.0)


class RoomyTest(unittest.TestCase):
    def test_heartbeats_and_samples_keep_separate_pools(self):
        pools = []
        real_client = service.httpx.AsyncClient

        def client(**options):
            pools.append(options["transport"])
            return real_client(**options)

        async def refuse(*_):
            raise ConnectionError("no network in this test")

        config = ServiceClient.Config(project="p")
        with (
            mock.patch.object(service.httpx, "AsyncClient", client),
            mock.patch.object(service, "open_session", refuse),
            self.assertRaises(ConnectionError),
        ):
            asyncio.run(config.build(runtime=roomy(300)))
        self.assertEqual(len(pools), 2)
        self.assertIsNot(*pools)
        self.assertEqual([pool._pool._max_connections for pool in pools], [300, 300])


if __name__ == "__main__":
    unittest.main()
