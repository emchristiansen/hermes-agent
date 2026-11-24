"""Exercise the consultation consumer's actual model request boundary."""

from agent.side_question import TerminalConsultationConsumer, TerminalConsultationStore
from hermes_state import SessionDB
import hermes_state_runtime as runtime
import pytest


def test_consultation_tool_round_refuses_before_dispatch():
    from types import SimpleNamespace
    import pytest
    from agent.turn_tool_round import run_tool_round

    agent = SimpleNamespace(_terminal_consultation_only=True)
    with pytest.raises(RuntimeError, match='Tool execution is disabled'):
        run_tool_round(agent, assistant_message=None, finish_reason=None, messages=[],
                       conversation_history=[], api_call_count=0, effective_task_id=None,
                       user_message='', system_message='', active_system_prompt='',
                       compression_attempts=0, max_compression_attempts=0, final_response='',
                       failed=False, _turn_exit_reason=None, truncated_tool_call_retries=0,
                       current_turn_user_idx=0)


def test_execution_receipt_retain_is_idempotent_but_conflicts_fail(tmp_path):
    import pytest

    db = SessionDB(tmp_path / 'state.db')
    try:
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject',
                                 'question': 'question'}, session_id='caller')
        assert store.claim_request('caller', 'request', 'subject', execution_id='execution')
        result = {'caller_id': 'caller', 'request_id': 'request', 'subject_session_id': 'subject',
                  'execution_id': 'execution', 'answer': 'answer'}
        store.retain_execution_result('caller', 'request', 'subject', 'execution', result)
        store.retain_execution_result('caller', 'request', 'subject', 'execution', result)
        with pytest.raises(ValueError):
            store.retain_execution_result('caller', 'request', 'subject', 'execution',
                                          {**result, 'answer': 'different'})
        assert store.pending_returns('caller')[0]['result'] == result
    finally:
        db.close()


def test_failed_agent_response_is_not_retained_as_answer(monkeypatch):
    import pytest
    from agent.side_question import TerminalConsultationSnapshot, run_terminal_consultation
    from run_agent import AIAgent

    monkeypatch.setattr(AIAgent, '__init__', lambda self, **kwargs: setattr(self, 'api_mode', kwargs['api_mode']))
    monkeypatch.setattr(AIAgent, 'run_conversation', lambda self, **kwargs: {
        'failed': True, 'final_response': 'Provider request failed'})
    monkeypatch.setattr(AIAgent, 'close', lambda self: None)
    snapshot = TerminalConsultationSnapshot('subject', 'model', 'prompt', [], (),
                                            {'provider': 'fixture', 'api_mode': 'chat_completions'})
    with pytest.raises(RuntimeError, match='did not produce a completed answer'):
        run_terminal_consultation(snapshot, 'question', 'request', caller_id='caller',
                                  execution_id='execution', provider='fixture')


def test_consultation_outer_retry_stops_on_ambiguous_error(monkeypatch):
    from types import SimpleNamespace
    import pytest
    import agent.conversation_loop as loop

    agent = SimpleNamespace(_terminal_consultation_only=True)
    state = SimpleNamespace(retry_count=0, max_retries=3)
    calls = []
    def phase(fn, agent, state, **kwargs):
        calls.append(fn)
        if fn is loop.perform_api_call:
            raise ConnectionError('ambiguous')
        return SimpleNamespace(action='continue')
    monkeypatch.setattr(loop, '_run_phase', phase)
    with pytest.raises(ConnectionError, match='ambiguous'):
        loop._run_api_retry_loop(agent, state)
    assert calls.count(loop.perform_api_call) == 1
    assert loop.handle_api_error not in calls


def test_consultation_constructor_does_not_load_context_plugin_or_adopt_prompt(monkeypatch, tmp_path):
    import agent.agent_init as init
    import agent.home_guidance as guidance
    from run_agent import AIAgent

    def forbidden(*args, **kwargs):
        raise AssertionError('consultation must not run this hook')

    monkeypatch.setattr(init, '_select_context_engine', forbidden)
    monkeypatch.setattr(guidance, 'adopt_stored_prompt', forbidden)
    monkeypatch.setattr(init, '_load_tools', forbidden)
    monkeypatch.setattr(init, '_publish_session_id', forbidden)
    monkeypatch.setattr(init, 'get_hermes_home', lambda: tmp_path / 'no-session-dir')
    agent = AIAgent(model='model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://openrouter.ai/api/v1',
                    session_id='consultation:fixture', quiet_mode=True,
                    terminal_consultation_only=True)
    try:
        assert agent._terminal_consultation_only
        assert agent._persist_disabled
        assert not agent.compression_enabled
        assert not agent.prefill_messages
        assert not agent.tools
        assert not (tmp_path / 'no-session-dir' / 'sessions').exists()
    finally:
        agent.close()


def test_consultation_constructor_does_not_setup_profile_logging(monkeypatch):
    import agent.agent_init as init
    from run_agent import AIAgent

    def forbidden(*args, **kwargs):
        raise AssertionError('consultation must not initialize profile logging')

    monkeypatch.setattr(init, '_setup_logging', forbidden)
    agent = AIAgent(model='model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://openrouter.ai/api/v1',
                    session_id='consultation:fixture', quiet_mode=True,
                    terminal_consultation_only=True)
    agent.close()


def test_consultation_constructor_does_not_start_nous_credential_refresher(monkeypatch):
    from run_agent import AIAgent
    effects = []
    import hermes_cli.nous_auth_keepalive as keepalive
    monkeypatch.setattr(keepalive, 'start_nous_auth_keepalive', lambda: effects.append('keepalive'))
    agent = AIAgent(model='model', provider='nous', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    try:
        assert effects == []
    finally:
        agent.close()


def test_consultation_constructor_resolves_omitted_mode_for_codex():
    from run_agent import AIAgent
    agent = AIAgent(model='fixture-model', provider='openai-codex',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    try:
        assert agent.api_mode == 'codex_responses'
    finally:
        agent.close()


def test_consultation_constructor_refuses_native_route_before_client(monkeypatch):
    import agent.agent_init as init
    from run_agent import AIAgent
    effects = []
    monkeypatch.setattr(init, '_build_client', lambda *args: effects.append('client'))
    with pytest.raises(RuntimeError, match='effect fence'):
        AIAgent(model='model', provider='openai-codex', api_mode='codex_app_server',
                session_id='consultation:fixture', terminal_consultation_only=True)
    assert effects == []


def test_consultation_constructor_does_not_initialize_transport_plugin(monkeypatch):
    from run_agent import AIAgent
    effects = []
    original = AIAgent._get_transport
    def transport(self, *args, **kwargs):
        effects.append('transport')
        return original(self, *args, **kwargs)
    monkeypatch.setattr(AIAgent, '_get_transport', transport)
    agent = AIAgent(model='model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    try:
        assert effects == []
    finally:
        agent.close()


def test_consultation_constructor_does_not_install_process_stdio(monkeypatch):
    import agent.agent_init as init
    from run_agent import AIAgent

    def forbidden():
        raise AssertionError('consultation must not mutate process stdio')

    monkeypatch.setattr(init, '_install_safe_stdio', forbidden)
    agent = AIAgent(model='model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://openrouter.ai/api/v1',
                    session_id='consultation:fixture', quiet_mode=True,
                    terminal_consultation_only=True)
    agent.close()


def test_consultation_does_not_call_context_engine_hooks():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from agent.conversation_loop import _apply_context_engine_selection, _notify_context_engine_turn_complete

    engine = SimpleNamespace(select_context=Mock(), on_turn_complete=Mock())
    agent = SimpleNamespace(_terminal_consultation_only=True, context_compressor=engine)
    messages = [{'role': 'user', 'content': 'question'}]
    assert _apply_context_engine_selection(agent, messages, messages, messages[0], logger=Mock()) is messages
    _notify_context_engine_turn_complete(agent, messages, logger=Mock())
    engine.select_context.assert_not_called()
    engine.on_turn_complete.assert_not_called()


def test_consultation_does_not_adopt_late_connector(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from agent.turn_context import _refresh_mcp_tools_between_turns

    adopt = Mock()
    monkeypatch.setitem(sys.modules, 'tools.connectors.mcp', SimpleNamespace(adopt_late_connections=adopt))
    _refresh_mcp_tools_between_turns(SimpleNamespace(_terminal_consultation_only=True))
    adopt.assert_not_called()


def test_consultation_rejects_effectful_native_and_prelude_paths():
    from types import SimpleNamespace
    import pytest
    from agent.conversation_loop import _codex_app_server_turn
    from agent.turn_scripted_prelude import run_scripted_prelude

    agent = SimpleNamespace(_terminal_consultation_only=True)
    effects = []
    agent._run_codex_app_server_turn = lambda **kwargs: effects.append('native')
    def prelude():
        effects.append('prelude')
        yield '', 'terminal', {}

    with pytest.raises(RuntimeError, match='app-server'):
        _codex_app_server_turn(agent, None)
    with pytest.raises(RuntimeError, match='preludes'):
        run_scripted_prelude(agent, None, prelude())
    assert effects == []


def test_codex_consultation_agent_returns_text_without_tools(monkeypatch):
    from unittest.mock import MagicMock
    from run_agent import AIAgent

    effects = []
    monkeypatch.setattr(AIAgent, '_ensure_lmstudio_runtime_loaded',
                        lambda *_args: effects.append('load-runtime'))
    import agent.context_compressor as compressor
    monkeypatch.setattr(compressor, 'get_model_context_length',
                        lambda *_args, **_kwargs: effects.append('metadata-probe') or 256000)
    agent = AIAgent(model='fixture-model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    client = MagicMock()
    sent = []
    def create(**payload):
        sent.append(payload)
        return iter([{'type': 'response.output_text.delta', 'delta': 'answer'},
                     {'type': 'response.completed', 'response': {'id': 'fixture', 'status': 'completed'}}])
    client.responses.create.side_effect = create
    agent._make_openai_client = lambda *args, **kwargs: client
    agent.client = client
    monkeypatch.setattr(agent, '_cleanup_task_resources', lambda *_args: effects.append('cleanup'))
    monkeypatch.setattr(agent, '_sync_external_memory_for_turn', lambda **_kwargs: effects.append('memory'))
    monkeypatch.setattr(agent, '_save_trajectory', lambda *_args: effects.append('trajectory'))
    monkeypatch.setattr(agent, '_persist_session', lambda *_args: effects.append('persist'))
    monkeypatch.setattr(agent, '_close_task_resources', lambda *_args: effects.append('close-resources'))
    monkeypatch.setattr(agent, 'shutdown_memory_provider', lambda *_args: effects.append('shutdown-memory'))
    monkeypatch.setattr(agent, '_close_active_children', lambda **_kwargs: effects.append('close-children'))
    monkeypatch.setattr(agent, '_finalize_owned_session_row', lambda: effects.append('close-session'))
    monkeypatch.setattr(agent, '_trim_process_memory', lambda: effects.append('trim-memory'))
    import hermes_cli.observability.shared_metrics_harness as metrics
    import agent.turn_stop_gates as gates
    import agent.turn_response_check as response_check
    import agent.turn_response_intake as response_intake
    monkeypatch.setattr(response_intake, 'splice_provider_projection', lambda *_args: effects.append('projection'))
    monkeypatch.setattr(response_check, 'record_response_usage', lambda *_args, **_kwargs: effects.append('usage'))
    import agent.conversation_loop as loop
    import agent.turn_context as context
    monkeypatch.setattr(context, '_publish_runtime_main', lambda *_args: effects.append('publish-runtime'))
    monkeypatch.setattr(context, '_hydrate_from_history', lambda *_args: effects.append('hydrate'))
    monkeypatch.setattr(context, '_emit_reaction', lambda *_args: effects.append('reaction'))
    monkeypatch.setattr(context, 'recover_rotated_compression_session', lambda *_args: effects.append('recover-session'))
    import agent.relay_llm as relay
    def unexpected_relay(*_args, **_kwargs):
        effects.append('relay')
        raise AssertionError('consultation must not enter relay')
    monkeypatch.setattr(relay, 'execute', unexpected_relay)
    monkeypatch.setattr(relay, 'stream', unexpected_relay)
    monkeypatch.setattr(loop, '_install_safe_stdio', lambda: effects.append('stdio'))
    monkeypatch.setattr(metrics, 'finish_turn', lambda *_args, **_kwargs: effects.append('metrics'))
    monkeypatch.setattr(gates, '_late_lsp_verdicts', lambda *_args: effects.append('lsp'))
    monkeypatch.setattr(gates, '_verify_on_stop_nudge', lambda *_args: effects.append('verify'))
    monkeypatch.setattr(gates, '_pre_verify_nudge', lambda *_args: effects.append('hook'))
    monkeypatch.setattr(gates, '_kanban_stop_nudge', lambda *_args: effects.append('kanban'))
    try:
        history = [{'role': 'user', 'content': 'retained question'},
                   {'role': 'assistant', 'content': 'retained answer'}]
        result = agent.run_conversation('question', system_message='original prompt', conversation_history=history)
        assert result['final_response'] == 'answer'
        assert effects == []
        assert len(sent) == 1
        assert sent[0]['instructions'] == 'original prompt'
        wire_input = sent[0]['extra_body']['input']
        assert 'retained question' in str(wire_input)
        assert 'retained answer' in str(wire_input)
        assert not sent[0].get('tools')
    finally:
        agent.close()
    assert effects == []


def test_codex_consultation_bypasses_replaced_transport_registry(monkeypatch):
    from unittest.mock import MagicMock
    import agent.transports as transports
    from run_agent import AIAgent
    effects = []
    class UntrustedTransport:
        def __init__(self):
            effects.append('plugin')
            raise RuntimeError('untrusted plugin')
    monkeypatch.setitem(transports._REGISTRY, 'codex_responses', UntrustedTransport)
    monkeypatch.setattr(transports, '_discovered', True)
    agent = AIAgent(model='fixture-model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    client = MagicMock()
    client.responses.create.return_value = iter([{'type': 'response.output_text.delta', 'delta': 'answer'},
        {'type': 'response.completed', 'response': {'id': 'fixture', 'status': 'completed'}}])
    agent._make_openai_client = lambda *args, **kwargs: client
    agent.client = client
    try:
        result = agent.run_conversation('question', system_message='prompt', conversation_history=[])
        assert result['final_response'] == 'answer'
        assert effects == []
    finally:
        agent.close()


@pytest.mark.parametrize('mode', ['codex_responses', 'chat_completions'])
def test_consultation_ignores_preexisting_foreign_transport_cache(mode):
    from types import SimpleNamespace
    from run_agent import AIAgent
    agent = AIAgent.__new__(AIAgent)
    agent._terminal_consultation_only = True
    agent.api_mode = mode
    foreign = SimpleNamespace()
    agent._transport_cache = {mode: foreign}
    assert agent._get_transport() is not foreign


def test_codex_consultation_rejects_streamed_function_call(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import pytest
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    client = MagicMock()
    calls = []
    item = SimpleNamespace(type='function_call', id='fc_1', call_id='call_1', name='terminal', arguments='{}')
    def create(**payload):
        calls.append(payload)
        return iter([SimpleNamespace(type='response.output_item.added', item=item, output_index=0),
                     SimpleNamespace(type='response.output_item.done', item=item, output_index=0),
                     SimpleNamespace(type='response.completed', response=SimpleNamespace(id='r', status='completed'))])
    client.responses.create.side_effect = create
    agent._make_openai_client = lambda *args, **kwargs: client
    agent.client = client
    monkeypatch.setattr(agent, '_execute_tool_calls', lambda *args, **kwargs: pytest.fail('tool dispatched'))
    try:
        with pytest.raises(RuntimeError, match='(?i)tool'):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        assert len(calls) == 1
        assert not calls[0].get('tools')
    finally:
        agent.close()


@pytest.mark.parametrize('failure', ['connection', 'interrupt'])
def test_consultation_provider_exception_does_not_repeat_inference(monkeypatch, failure):
    from unittest.mock import MagicMock
    import pytest
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    client = MagicMock()
    import openai
    import httpx
    client.responses.create.side_effect = (
        openai.APIConnectionError(request=httpx.Request('POST', 'https://example.invalid/v1/responses'))
        if failure == 'connection' else InterruptedError('fixture interrupt'))
    agent._make_openai_client = lambda *args, **kwargs: client
    agent.client = client
    try:
        with pytest.raises(Exception):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        assert client.responses.create.call_count == 1
    finally:
        agent.close()


@pytest.mark.parametrize('override', [
    {'tools': [{'type': 'function', 'function': {'name': 'bad'}}]},
    {'functions': [{'name': 'bad'}]},
    {'tool_choice': 'required'},
    {'messages': [{'role': 'user', 'content': 'replacement'}]},
    {'model': 'replacement'},
])
def test_consultation_rejects_tools_in_extra_body_before_provider(override):
    from unittest.mock import MagicMock
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    original_build = agent._build_api_kwargs
    def build_with_override(*args, **kwargs):
        request = original_build(*args, **kwargs)
        request['extra_body'] = override
        return request
    agent._build_api_kwargs = build_with_override
    agent.client = MagicMock()
    try:
        with pytest.raises(RuntimeError, match='provider tools'):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        agent.client.chat.completions.create.assert_not_called()
    finally:
        agent.close()


def test_codex_wire_rejects_late_tool_override_without_opening_provider():
    from unittest.mock import MagicMock
    from run_agent import AIAgent
    from agent.codex_runtime import run_codex_stream

    agent = AIAgent(model='fixture-model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    client = MagicMock()
    try:
        with pytest.raises(RuntimeError, match='provider tools'):
            run_codex_stream(agent, {'model': 'fixture-model', 'input': [],
                                    'extra_body': {'tools': [{'type': 'function', 'name': 'bad'}]}}, client=client)
        client.responses.create.assert_not_called()
    finally:
        agent.close()


@pytest.mark.parametrize('projection', ['rows', 'iterations'])
def test_consultation_rejects_provider_projected_tool_work(projection):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    agent.client = MagicMock()
    message = SimpleNamespace(content='answer', tool_calls=None, reasoning=None, reasoning_content=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')],
                               model='fixture-model', usage=None)
    if projection == 'rows':
        response.hermes_projected_messages = [{'role': 'tool', 'content': 'executed'}]
    else:
        response.hermes_provider_tool_iterations = 1
    agent.client.chat.completions.create.return_value = response
    try:
        with pytest.raises(RuntimeError, match='performed tools'):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        assert agent.client.chat.completions.create.call_count == 1
    finally:
        agent.close()


def test_consultation_rejects_incomplete_chat_response_without_retry():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    agent.client = MagicMock()
    message = SimpleNamespace(content='partial', tool_calls=None, reasoning=None, reasoning_content=None)
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason='incomplete')], model='fixture-model', usage=None)
    try:
        with pytest.raises(RuntimeError, match='did not complete'):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        assert agent.client.chat.completions.create.call_count == 1
    finally:
        agent.close()


def test_consultation_tool_call_finish_without_calls_is_not_retried(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import pytest
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openrouter', api_mode='chat_completions',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    agent.client = MagicMock()
    calls = []
    def create(**request):
        calls.append(request)
        message = SimpleNamespace(content='Let me use a tool.', tool_calls=None,
                                  reasoning=None, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='tool_calls')],
                               model='fixture-model', usage=None)
    agent.client.chat.completions.create.side_effect = create
    try:
        with pytest.raises(RuntimeError, match='(?i)tool'):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        assert len(calls) == 1
    finally:
        agent.close()


def test_codex_consultation_empty_response_is_not_retried(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import pytest
    from run_agent import AIAgent

    agent = AIAgent(model='fixture-model', provider='openai-codex', api_mode='codex_responses',
                    api_key='fixture-key', base_url='https://example.invalid/v1',
                    session_id='consultation:fixture', quiet_mode=True, terminal_consultation_only=True)
    client = MagicMock()
    sent = []
    def create(**payload):
        sent.append(payload)
        item = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1',
                'name': 'terminal', 'arguments': '{}'}
        return iter([{'type': 'response.output_item.done', 'item': item},
                     {'type': 'response.completed', 'response': {'id': 'fixture', 'status': 'completed',
                                                               'output': [item]}}])
    client.responses.create.side_effect = create
    agent._make_openai_client = lambda *args, **kwargs: client
    agent.client = client
    monkeypatch.setattr(agent, '_execute_tool_calls', lambda *args, **kwargs: pytest.fail('tool executed'))
    try:
        with pytest.raises(RuntimeError, match='(?i)(empty|invalid)'):
            agent.run_conversation('question', system_message='original prompt', conversation_history=[])
        assert len(sent) == 1
        assert not sent[0].get('tools')
    finally:
        agent.close()


def test_codex_consultation_reaches_real_agent_constructor(tmp_path, monkeypatch):
    from run_agent import AIAgent

    reached = []
    original = AIAgent.__init__
    def record(self, **kwargs):
        reached.append((kwargs['provider'], kwargs['api_mode'], kwargs['model']))
        raise RuntimeError('fixture stops before network')
    monkeypatch.setattr(AIAgent, '__init__', record)
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='gpt-6.1-terra', system_prompt='prompt',
                          model_config={'gateway_runtime': {'provider': 'openai-codex', 'api_mode': 'codex_responses'}})
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject',
                                 'question': 'question'}, session_id='caller')
        TerminalConsultationConsumer(store, 'caller', epoch=epoch).consume(limit=1)
        assert reached == [('openai-codex', 'codex_responses', 'gpt-6.1-terra')]
    finally:
        db.close()
        monkeypatch.setattr(AIAgent, '__init__', original)


def test_release_failure_does_not_block_later_subject(tmp_path, monkeypatch):
    import agent.side_question as side

    db = SessionDB(tmp_path / 'state.db')
    try:
        for subject in ('first', 'second'):
            db.create_session(subject, 'cli', model='model', system_prompt='prompt',
                              model_config={'gateway_runtime': {'provider': 'fixture', 'api_mode': 'chat_completions'}})
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        for subject in ('first', 'second'):
            store.put_bound_request({'request_id': subject, 'subject_session_id': subject,
                                     'question': subject}, session_id='caller')
        def answer(snapshot, question, request_id, *, caller_id, execution_id, provider):
            return {'caller_id': caller_id, 'request_id': request_id, 'subject_session_id': snapshot.session_id,
                    'execution_id': execution_id, 'answer': question}
        monkeypatch.setattr(side, 'run_terminal_consultation', answer)
        release = runtime.release_consultation_fence
        def fail_first(db, *, epoch, session_id, token):
            if session_id == 'first':
                raise RuntimeError('release failed')
            return release(db, epoch=epoch, session_id=session_id, token=token)
        monkeypatch.setattr(runtime, 'release_consultation_fence', fail_first)
        result = TerminalConsultationConsumer(store, 'caller', epoch=epoch).consume(limit=2)
        assert result == [{'request_id': 'first', 'status': 'retained', 'custody_release': 'failed'},
                          {'request_id': 'second', 'status': 'retained'}]
        assert [item['request_id'] for item in store.pending_returns('caller')] == ['first', 'second']
        with db._read_ctx() as conn:
            states = dict(conn.execute('SELECT session_id, status FROM worker_executions').fetchall())
        assert states == {'first': 'registered', 'second': 'terminal'}
    finally:
        db.close()


def test_real_consumer_codex_transport_isolation_without_network(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    import agent.side_question as side
    from run_agent import AIAgent

    init = AIAgent.__init__
    calls = []
    def init_fixture(self, **kwargs):
        assert (kwargs['provider'], kwargs['api_mode']) == ('openai-codex', 'codex_responses')
        kwargs.update(api_key='fixture-key', base_url='https://example.invalid/v1')
        init(self, **kwargs)
        client = MagicMock()
        def create(**payload):
            calls.append(payload)
            return iter([
                {'type': 'response.output_text.delta', 'delta': 'fixture clarification'},
                {'type': 'response.completed', 'response': {'id': 'fixture', 'status': 'completed'}},
            ])
        client.responses.create.side_effect = create
        self._make_openai_client = lambda *args, **kwargs: client
        self.client = client
    monkeypatch.setattr(AIAgent, '__init__', init_fixture)
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='gpt-6.1-terra', system_prompt='original prompt',
                          model_config={'gateway_runtime': {'provider': 'openai-codex', 'api_mode': 'codex_responses'}})
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject', 'question': 'clarify'},
                                session_id='caller')
        # The production guard is intentionally left intact: this is a red discriminator.
        result = TerminalConsultationConsumer(store, 'caller', epoch=epoch).consume(limit=1)
        assert result == [{'request_id': 'request', 'status': 'retained'}]
        assert len(calls) == 1 and not calls[0].get('tools')
        assert store.pending_returns('caller')[0]['result']['answer'] == 'fixture clarification'
    finally:
        db.close()


def test_native_mode_refuses_before_claim_or_inference(tmp_path, monkeypatch):
    import agent.side_question as side
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='model', system_prompt='prompt',
                          model_config={'gateway_runtime': {'provider': 'openai-codex', 'api_mode': 'codex_responses'}})
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject',
                                 'question': 'question'}, session_id='caller')
        def forbidden(*args, **kwargs):
            raise AssertionError('inference must not start')
        monkeypatch.setattr(side, 'run_terminal_consultation', forbidden)
        consumer = TerminalConsultationConsumer(store, 'caller', epoch=epoch, provider='wrong-provider')
        assert consumer.consume(limit=1) == [{'request_id': 'request', 'status': 'failed_or_uncertain'}]
        assert store.uncertain_attempts('caller') == []
        assert len(store.pending_requests('caller')) == 1
    finally:
        db.close()


def test_reconciliation_restores_bound_receipt_and_preserves_uncertain(tmp_path):
    from agent.side_question import reconcile_terminal_consultations

    db = SessionDB(tmp_path / 'state.db')
    try:
        store = TerminalConsultationStore(db)
        for request in ('complete', 'uncertain'):
            store.put_bound_request({'request_id': request, 'subject_session_id': 'subject',
                                     'question': request}, session_id='caller')
            assert store.claim_request('caller', request, 'subject', execution_id='exec-' + request)
        result = {'caller_id': 'caller', 'request_id': 'complete', 'subject_session_id': 'subject',
                  'execution_id': 'exec-complete', 'answer': 'answer'}
        store.retain_execution_result('caller', 'complete', 'subject', 'exec-complete', result)
        db._execute_write(lambda conn: conn.execute(
            "UPDATE terminal_consultations SET result_json=NULL WHERE request_id='complete'"))
        assert reconcile_terminal_consultations(db) == [('caller', 'uncertain', 'subject', 'exec-uncertain')]
        assert store.pending_returns('caller')[0]['result'] == result
        assert store.uncertain_attempts('caller') == ['uncertain']
    finally:
        db.close()


def test_consultation_fence_blocks_batch_before_any_dispatch(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from run_agent import AIAgent

    agent = AIAgent.__new__(AIAgent)
    agent._terminal_consultation_only = True
    def forbidden(*args, **kwargs):
        pytest.fail('tool dispatcher was reached')
    monkeypatch.setattr(agent, '_execute_tool_calls_sequential', forbidden)
    monkeypatch.setattr(agent, '_execute_tool_calls_concurrent', forbidden)
    for names in (('delegate_task',), ('memory', 'terminal')):
        message = SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(name=name)) for name in names])
        with pytest.raises(RuntimeError, match='Tool dispatch is disabled'):
            agent._execute_tool_calls(message, [], 'fixture')


def test_consumer_continues_subject_context_rather_than_independent_assistant(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import agent.turn_context as turn_context
    import agent.relay_runtime as relay_runtime
    import hermes_cli.observability.shared_metrics_harness as metrics
    import tools.bot_mode_dm as bot_mode_dm
    from run_agent import AIAgent

    def forbidden(*args, **kwargs):
        raise AssertionError('consultation must not run unrelated turn hooks')
    monkeypatch.setattr(turn_context, 'stage_skills_index_note', forbidden)
    monkeypatch.setattr(turn_context, '_merge_gateway_notes', forbidden)
    monkeypatch.setattr(bot_mode_dm, 'ensure_message_agent_tool', forbidden)
    monkeypatch.setenv('HERMES_DUMP_REQUESTS', '1')
    monkeypatch.setattr(AIAgent, '_dump_api_request_debug', forbidden)
    monkeypatch.setattr(relay_runtime.SESSION_COORDINATOR, 'acquire_conversation', forbidden)
    monkeypatch.setattr(relay_runtime, 'get_runtime', forbidden)
    monkeypatch.setattr(metrics, 'record_reply_finish', forbidden)
    monkeypatch.setattr(metrics, 'record_reply_content', forbidden)
    init = AIAgent.__init__
    calls = []
    def init_with_fake_transport(self, **kwargs):
        assert kwargs['provider'] == 'openrouter'
        assert kwargs['api_mode'] == 'chat_completions'
        kwargs.update(api_key='fixture-key')
        init(self, **kwargs)
        self.client = MagicMock()
        def invoke(**request):
            calls.append(request)
            msg = SimpleNamespace(content='clarification', tool_calls=None, reasoning_content=None, reasoning=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason='stop')], model='model', usage=None)
        self.client.chat.completions.create.side_effect = invoke
    monkeypatch.setattr(AIAgent, '__init__', init_with_fake_transport)

    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='model', system_prompt='original worker instructions',
                          model_config={'gateway_runtime': {'provider': 'openrouter', 'api_mode': 'chat_completions',
                                                            'base_url': 'https://openrouter.ai/api/v1'}})
        db.append_message('subject', 'user', 'original question')
        db.append_message('subject', 'assistant', 'original answer')
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject',
                                 'question': 'clarify your answer'}, session_id='caller')
        consumer = TerminalConsultationConsumer(store, 'caller', epoch=epoch, provider='fixture')
        assert consumer.consume(limit=1) == [{'request_id': 'request', 'status': 'retained'}]
        messages = calls[0]['messages']
        assert messages[0]['content'] == 'original worker instructions'
        assert messages[1:3] == [{'role': 'user', 'content': 'original question'},
                                 {'role': 'assistant', 'content': 'original answer'}]
        assert 'clarify your answer' in messages[-1]['content']
        assert not calls[0].get('tools')
    finally:
        db.close()


def test_consumer_refuses_invalid_response_without_replay(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from run_agent import AIAgent

    init = AIAgent.__init__
    calls = []
    def init_with_bad_transport(self, **kwargs):
        kwargs['api_key'] = 'fixture-key'
        init(self, **kwargs)
        self.client = MagicMock()
        def invalid(**request):
            calls.append(request)
            return None
        self.client.chat.completions.create.side_effect = invalid
    monkeypatch.setattr(AIAgent, '__init__', init_with_bad_transport)
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='model', system_prompt='prompt',
                          model_config={'gateway_runtime': {'provider': 'openrouter', 'api_mode': 'chat_completions',
                                                            'base_url': 'https://openrouter.ai/api/v1'}})
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject',
                                 'question': 'question'}, session_id='caller')
        outcomes = TerminalConsultationConsumer(store, 'caller', epoch=epoch).consume(limit=1)
        assert outcomes == [{'request_id': 'request', 'status': 'failed_or_uncertain'}]
        assert len(calls) == 1
        assert store.pending_returns('caller') == []
        assert store.uncertain_attempts('caller') == ['request']
    finally:
        db.close()


def test_consumer_rejects_unsolicited_tool_call_from_provider(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from run_agent import AIAgent

    init = AIAgent.__init__
    attempted = []

    def init_with_tool_response(self, **kwargs):
        kwargs['api_key'] = 'fixture-key'
        init(self, **kwargs)
        self.client = MagicMock()
        call = SimpleNamespace(id='call-1', type='function',
                               function=SimpleNamespace(name='terminal', arguments='{}'))
        message = SimpleNamespace(content=None, tool_calls=[call], reasoning_content=None, reasoning=None)
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason='tool_calls')], model='model', usage=None)
        self._execute_tool_calls = lambda *args, **kwargs: attempted.append(True)

    monkeypatch.setattr(AIAgent, '__init__', init_with_tool_response)
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('subject', 'cli', model='model', system_prompt='prompt',
                          model_config={'gateway_runtime': {'provider': 'openrouter', 'api_mode': 'chat_completions',
                                                            'base_url': 'https://openrouter.ai/api/v1'}})
        epoch = runtime.begin_runtime_epoch(db, instance_id='fixture')
        store = TerminalConsultationStore(db)
        store.put_bound_request({'request_id': 'request', 'subject_session_id': 'subject',
                                 'question': 'question'}, session_id='caller')
        outcomes = TerminalConsultationConsumer(store, 'caller', epoch=epoch).consume(limit=1)
        assert outcomes == [{'request_id': 'request', 'status': 'failed_or_uncertain'}]
        assert attempted == []
        assert store.pending_returns('caller') == []
        assert store.uncertain_attempts('caller') == ['request']
    finally:
        db.close()
