"""An HTTP pool with room for every request in flight.

The SDK builds its client without limits, so httpx's default of 100 connections applies, and each
sample still being waited for holds one. That matters only past 100 requests in flight: the
recipe's default step sends 128 attempts, while the 20-step run here peaked at 64.
lab/pool_local.py reproduces the wait offline.
"""

import httpx

CONNECTIONS = 512


def limits(connections=CONNECTIONS):
    return httpx.Limits(max_connections=connections, max_keepalive_connections=connections)


def roomy(connections=CONNECTIONS):
    """A runtime for ServiceClient.Config.build() whose pools hold this many connections.

    An explicit transport ignores proxy settings in the environment.
    """
    return _Runtime(connections)


class _Runtime:
    """Stands in for ServiceClient.Runtime."""

    storage_transport = None

    def __init__(self, connections):
        self.connections = connections

    @property
    def transport(self):
        # build() reads this once for each of its two pools. Returning a new transport every time
        # keeps heartbeats and training calls out of the pool that long sampling waits fill.
        return httpx.AsyncHTTPTransport(limits=limits(self.connections))
