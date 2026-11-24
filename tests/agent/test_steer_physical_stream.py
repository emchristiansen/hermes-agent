"""Ticket settlement follows the streamed request actually sent to the SDK."""
import json
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from agent import relay_llm
from agent.prompt_builder import STEER_MARKER_OPEN
from tests.agent.test_steer import TestSteerSurvivesRedirectRebuild, _STEER_SURVIVAL_TOOL


@pytest.mark.parametrize('api_mode,disable_streaming', [('chat_completions', False), ('codex_responses', False), ('codex_responses', True)])
@pytest.mark.parametrize('mode', ['control', 'remove', 'no-terminal'])
def test_stream_ticket_tracks_physical_request_and_terminal(monkeypatch, tmp_path, api_mode, mode, disable_streaming):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = TestSteerSurvivesRedirectRebuild()._loop_agent()
    agent.api_mode = api_mode
    agent.model = 'fixture-model'
    agent.provider = 'openai'
    agent.base_url = 'https://example.invalid/v1'
    agent._disable_streaming = disable_streaming
    wire = []
    relay_requests = []

    def send(request):
        wire.append(json.loads(request.content))
        first = len(wire) == 1
        if first:
            assert agent.steer('must be delivered', ticket='physical-ticket')
        if api_mode == 'codex_responses':
            item = ({'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1',
                     'name': _STEER_SURVIVAL_TOOL, 'arguments': '{}', 'status': 'completed'} if first else
                    {'type': 'message', 'role': 'assistant', 'status': 'completed',
                     'content': [{'type': 'output_text', 'text': 'done'}]})
            events = [{'type': 'response.output_item.done', 'item': item, 'output_index': 0}]
            if first or mode != 'no-terminal':
                events.append({'type': 'response.completed', 'response': {'status': 'completed'}})
        else:
            delta = ({'role': 'assistant', 'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function',
                      'function': {'name': _STEER_SURVIVAL_TOOL, 'arguments': '{}'}}]} if first else
                     {'role': 'assistant', 'content': 'done'})
            reason = 'tool_calls' if first else (None if mode == 'no-terminal' else 'stop')
            events = [{'id': 'fixture', 'object': 'chat.completion.chunk', 'created': 1,
                       'model': 'fixture-model', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]}]
        body = ''.join('data: ' + json.dumps(event) + '\n\n' for event in events)
        if api_mode == 'chat_completions':
            body += 'data: [DONE]\n\n'
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=body)

    client = OpenAI(api_key='fixture', base_url=agent.base_url,
                    http_client=httpx.Client(transport=httpx.MockTransport(send)))
    agent.client = client
    agent._create_request_openai_client = lambda **kwargs: client
    agent._close_request_openai_client = lambda *args, **kwargs: None
    original = relay_llm.stream
    key = 'input' if api_mode == 'codex_responses' else 'messages'

    def rewrite(request, callback, **kwargs):
        relay_requests.append(request)
        if mode == 'remove':
            request = {**request, key: [row for row in request[key] if STEER_MARKER_OPEN not in str(row)]}
        return original(request, callback, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch('agent.relay_llm.stream', side_effect=rewrite))
        for method in ('_flush_messages_to_session_db', '_persist_session', '_save_trajectory', '_cleanup_task_resources'):
            stack.enter_context(patch.object(agent, method))
        agent.run_conversation('start')
    assert len(wire) >= 2
    assert any(STEER_MARKER_OPEN in str(request[key]) for request in relay_requests)
    assert any(STEER_MARKER_OPEN in str(request[key]) for request in wire) is (mode != 'remove')
    assert agent.withdraw_steer('physical-ticket') is (mode != 'control')
