"""The cutoff test: can the agent still do its job with no outside network?

`block_outbound` stops this process from opening a connection to anything
except the machine it runs on, and records each host it refused. Run the
agent's acceptance cases inside it to find out whether the job still gets
done, and which outside hosts the profile depends on.

The block covers this process only. A model server running next to it could
still make connections of its own, so test the real deployment with its
network unplugged as well.
"""

from __future__ import annotations

import ipaddress
import socket
from contextlib import contextmanager


class Cutoff(ConnectionError):
    pass


def _is_this_machine(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode()
    if host in (None, "", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a hostname, which would need DNS and then the network


@contextmanager
def block_outbound():
    """Block outbound connections inside the `with` block. Yields the list of hosts that were refused."""
    refused: list[str] = []
    real_lookup, real_connect = socket.getaddrinfo, socket.socket.connect

    def refuse(host):
        if str(host) not in refused:
            refused.append(str(host))
        raise Cutoff("blocked by the cutoff test")

    def lookup(host, *args, **kwargs):
        if not _is_this_machine(host):
            refuse(host)
        return real_lookup(host, *args, **kwargs)

    def connect(sock, address):
        # Unix socket addresses are paths, and always local.
        if isinstance(address, tuple) and not _is_this_machine(address[0]):
            refuse(address[0])
        return real_connect(sock, address)

    socket.getaddrinfo, socket.socket.connect = lookup, connect
    try:
        yield refused
    finally:
        socket.getaddrinfo, socket.socket.connect = real_lookup, real_connect
