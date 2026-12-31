import asyncio, unittest

from lab import pool_local


class Connections(unittest.TestCase):
    """Eight requests hold a connection each. Two more, a second later, wait for an answer to end unless there is room."""
    def accepted(self, connections): return sorted(asyncio.run(pool_local.trial(connections, connections, [0.0] * 8 + [1.0] * 2, [5.0] * 10))[0])
    def test_requests_past_the_limit_wait(self): self.assertGreater(self.accepted(8)[-1], 3.0)
    def test_with_room_none_waits(self): self.assertLess(self.accepted(16)[-1], 2.0)
