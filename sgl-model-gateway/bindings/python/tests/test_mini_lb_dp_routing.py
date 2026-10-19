import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from sglang_router import mini_lb
from sglang_router.router_args import RouterArgs


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dp_aware", [False, True])
def test_dp_routing_uses_selected_workers(monkeypatch, stream, dp_aware):
    balancer = mini_lb.MiniLoadBalancer(
        RouterArgs(
            pd_disaggregation=True,
            dp_aware=dp_aware,
            prefill_urls=[("http://unused", 8998), ("http://prefill", 8998)],
            decode_urls=["http://decode"],
        )
    )
    received = {}
    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    monkeypatch.setattr(mini_lb.aiohttp, "ClientSession", lambda **_: session)
    monkeypatch.setattr(mini_lb.random, "randint", lambda low, high: high)

    def get(url):
        info = {
            "http://prefill/server_info": {"dp_size": 1, "attn_dp_size": 4},
            "http://decode/server_info": {"dp_size": 2},
        }[url]
        response = MagicMock()
        response.__aenter__ = AsyncMock(return_value=response)
        response.json = AsyncMock(return_value=info)
        return response

    async def post(url, json):
        received[url] = json
        response = MagicMock(status=200)
        response.json = AsyncMock(return_value={"text": "ok"})

        async def chunks(_):
            yield b"data: [DONE]\n\n"

        response.content.iter_chunked = chunks
        return response

    session.get = get
    session.post = post
    request = {"text": "hello", "stream": stream}

    async def run():
        args = (request, "http://prefill", "http://decode", "generate")
        if stream:
            response = await balancer.generate_stream(*args)
            assert b"".join([chunk async for chunk in response.body_iterator]) == (
                b"data: [DONE]\n\n"
            )
        else:
            response = await balancer.generate(*args)
            assert json.loads(response.body) == {"text": "ok"}

    asyncio.run(run())
    prefill = received["http://prefill/generate"]
    decode = received["http://decode/generate"]
    if dp_aware:
        assert prefill["routed_dp_rank"] == 3
        assert decode["routed_dp_rank"] == 1
        assert decode["disagg_prefill_dp_rank"] == 3
    else:
        assert prefill == decode == request
    assert request == {"text": "hello", "stream": stream}
