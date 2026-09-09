"""Modal CLI with IPv4 DNS resolution for the Windows upload host.

Uses normal OS DNS and unchanged TLS verification; no credentials are printed.
"""
import asyncio
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'artifacts/modal_sdk'))
import aiohttp.connector
from aiohttp.abc import AbstractResolver


class IPv4Resolver(AbstractResolver):
    def __init__(self, *args, **kwargs):
        pass

    async def resolve(self, host, port=0, family=socket.AF_INET):
        for attempt in range(6):
            try:
                results = await asyncio.to_thread(
                    socket.getaddrinfo, host, port, socket.AF_INET, socket.SOCK_STREAM)
                return [dict(hostname=host, host=address[0], port=port, family=af,
                             proto=proto, flags=socket.AI_NUMERICHOST)
                        for af, kind, proto, canon, address in results]
            except socket.gaierror:
                if attempt == 5:
                    raise
                await asyncio.sleep(2)

    async def close(self):
        pass


aiohttp.connector.DefaultResolver = IPv4Resolver
from modal.__main__ import main

if __name__ == '__main__':
    main()
