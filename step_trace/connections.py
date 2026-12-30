"""Room for every request to wait at once. The SDK builds its HTTP client without limits, so httpx's 100 connections
apply, and each sample whose answer is still awaited holds one. The Code RL recipe starts 128 attempts a step."""
import httpx

CONNECTIONS = 512


def limits(connections=CONNECTIONS):
    return httpx.Limits(max_connections=connections, max_keepalive_connections=connections)


def roomy(connections=CONNECTIONS):
    """A ServiceClient.Runtime whose transport has that many connections: ServiceClient.Config.build(runtime=roomy()).
    An explicit transport ignores proxy settings in the environment."""
    from looper_sdk import ServiceClient
    return ServiceClient.Runtime(transport=httpx.AsyncHTTPTransport(limits=limits(connections)))
