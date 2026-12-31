"""Room for every request to wait at once. The SDK builds its HTTP client without limits, so httpx's 100 connections
apply, and each sample whose answer is still awaited holds one. The wait starts past 100 requests in flight: a run with fewer gains
nothing here, and the recipe's default step starts 128 attempts. lab/pool_local.py shows the limit is the cause, offline."""
import httpx

CONNECTIONS = 512


def limits(connections=CONNECTIONS):
    return httpx.Limits(max_connections=connections, max_keepalive_connections=connections)


def roomy(connections=CONNECTIONS):
    """What ServiceClient.Config.build(runtime=roomy()) needs: a runtime whose transports have that many connections.
    An explicit transport ignores proxy settings in the environment."""
    return _Runtime(connections)


class _Runtime:
    """Stands in for ServiceClient.Runtime. The SDK reads `transport` once for its heartbeats and training calls and once for
    sampling, so that long waits on samples cannot hold up a heartbeat. A new transport each time keeps the two apart; one shared
    transport would put them back in the same pool."""
    storage_transport = None
    def __init__(self, connections): self.connections = connections
    @property
    def transport(self): return httpx.AsyncHTTPTransport(limits=limits(self.connections))
