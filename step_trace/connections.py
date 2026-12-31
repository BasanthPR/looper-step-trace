"""Room for every request to wait at once. The SDK builds its HTTP client without limits, so httpx's 100 connections
apply, and each sample whose answer is still awaited holds one. The wait starts past 100 requests in flight: a run with fewer gains
nothing here, and the recipe's default step starts 128 attempts. lab/pool_local.py shows the limit is the cause, offline."""
import httpx

CONNECTIONS = 512


def limits(connections=CONNECTIONS):
    return httpx.Limits(max_connections=connections, max_keepalive_connections=connections)


def roomy(connections=CONNECTIONS):
    """A ServiceClient.Runtime whose transport has that many connections: ServiceClient.Config.build(runtime=roomy()).
    An explicit transport ignores proxy settings in the environment. The SDK gives sampling a pool of its own, so that long
    waits cannot hold up its heartbeats; one transport puts both in the same pool, so keep requests well under the limit."""
    from looper_sdk import ServiceClient
    return ServiceClient.Runtime(transport=httpx.AsyncHTTPTransport(limits=limits(connections)))
