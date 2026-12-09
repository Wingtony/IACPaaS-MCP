import asyncio
import json

import httpx
import pytest
from mcp import Client
from iacpaas_mcp.confirmation import elicitation_handler

from iacpaas_mcp.agent import run_agent
from iacpaas_mcp.adaptive_agent import decision_schema, messages_for
from iacpaas_mcp.backend import MockBackend
from iacpaas_mcp.context import estimate_tokens
from iacpaas_mcp.llm import ModelConfig
from iacpaas_mcp.server import build_server

PATH='Учебные/База наблюдений'


def call(tool, **args):
    return {'action':'call','call':{'tool':tool,'arguments':args},'evidence_ids':[],
            'question':'','sufficient':False,'assessment':'Нужно получить данные','answer':''}


def finish(*ids, sufficient=True, answer=""):
    return {'action':'finish','call':None,'evidence_ids':list(ids),'question':'',
            'sufficient':sufficient,'assessment':'Проверены запрошенные части вопроса','answer':answer}


@pytest.fixture
def harness(tmp_path,monkeypatch):
    def execute(decisions, backend=None, approve=None, max_steps=12, provider='ollama', question='Посчитай граф', **options):
        backend=backend or MockBackend();events=[];requests=[]
        original=httpx.AsyncClient
        def reply(request):
            body=json.loads(request.content);requests.append(body)
            assert len(requests)<=len(decisions),'Unexpected model request'
            decision=decisions[len(requests)-1]
            if '__timeout__' in decision:raise httpx.ReadTimeout('test timeout',request=request)
            if '__payload__' in decision:return httpx.Response(200,json=decision['__payload__'])
            text=json.dumps(decision,ensure_ascii=False)
            if provider=='openai':
                return httpx.Response(200,json={'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':text}]}]})
            if provider=='anthropic':
                return httpx.Response(200,json={'stop_reason':'end_turn','content':[{'type':'text','text':text}]})
            if provider!='ollama':
                return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':text}}]})
            return httpx.Response(200,json={'message':{'content':text},'prompt_eval_count':10,'eval_count':5})
        monkeypatch.setattr('iacpaas_mcp.adaptive_agent.httpx.AsyncClient',lambda **kw:original(transport=httpx.MockTransport(reply),**kw))
        async def run():
            async with Client(build_server(backend=backend,allow_write=approve is not None), elicitation_callback=elicitation_handler(approve)) as client:
                return await run_agent(client,question,'test-model','http://ollama.test',tmp_path/'adaptive.jsonl',
                    approve=approve,on_event=events.append,max_steps=max_steps,llm_config=ModelConfig(provider,'test-model','test-key'),**options)
        return asyncio.run(run()),events,requests,backend
    return execute


@pytest.mark.parametrize('provider',['ollama','openai','anthropic','gemini','deepseek','openrouter'])
def test_dependent_calls_are_selected_after_actual_results(harness,provider):
    answer,events,requests,_=harness([call('list_inforesources'),call('count_graph',path=PATH),finish('S2')],provider=provider)
    assert '8' in answer and 'Ссылки: **1**' in answer
    assert [e['name'] for e in events if e['event']=='tool']==['list_inforesources','count_graph']
    messages=requests[1].get('messages',requests[1].get('input'))
    assert PATH in json.dumps(messages,ensure_ascii=False)
    report=next(e for e in events if e['event']=='verification')
    assert report['status']=='verified_result' and not report['meaning_verified']


def overview_backend():
    backend=MockBackend()
    backend.resources={'Загрузки/База химических элементов и веществ':{'type':'КОРЕНЬ','successors':[
        {'name':'Железо','meta':'Химический элемент','successors':[{'meta':'обозначение','value':'Fe'},{'meta':'порядковый номер','value':26}]},
        {'name':'Оксид','meta':'Химическое вещество','successors':[{'meta':'обозначение','value':'Fe₂O₃'}]}]}}
    return backend


def test_capabilities_are_answered_from_actual_tools_without_model(harness):
    answer,events,requests,_=harness([],question='Что ты можешь сделать?')
    assert not requests and 'Могу исследовать' in answer and 'ресурсов: **1**' in answer
    assert next(e for e in events if e['event']=='verification')['status']=='capabilities'


def test_sum_question_with_missing_iron_minimum_runs_through_mcp(harness):
    path = 'Загрузки/Справочник по материалам'
    backend = MockBackend()
    def value(number):
        return {'meta':'Числовое значение','value':number}
    def component(symbol, constraint):
        return {'meta':'Компонент', 'successors':[
            {'name':symbol, 'meta':'Химический элемент',
             'successors':[{'meta':'%', 'value':'%'}, constraint]}]}
    cr = component('Cr', {'name':'Числовой интервал', 'successors':[
        {'name':'Нижняя граница', 'successors':[value(39)]},
        {'name':'Верхняя граница', 'successors':[value(41)]}]})
    fe = component('Fe', {'name':'Не более', 'successors':[value(0.8)]})
    backend.resources = {path:{'name':'Справочник по материалам', 'successors':[
        {'name':'ХН58В', 'meta':'Материал', 'successors':[
            {'name':'Элементный состав', 'meta':'Элементный состав', 'successors':[cr, fe]}]}]}}
    answer, events, requests, _ = harness([call('query_knowledge', plan={
        'operation':'sum_bounds', 'subject':'ХН58В', 'elements':['Cr','Fe'], 'sum_bound':'lower'
    }), finish('S1', sufficient=False)], backend=backend, question='Просуммируй минимальные значения хрома и железа в сплаве ХН58В')
    assert len(requests) == 2
    assert 'вычислить нельзя' in answer and '39 %' in answer and 'не задана' in answer
    assert '39.8' not in answer and 'Поиск неполный' not in answer
    report = next(e for e in events if e['event']=='verification')
    assert report['query_plan']['operation']=='sum_bounds'
    assert report['data_verified'] and not report['complete']
    assert report['request_coverage']['parts'][0]['status']=='unavailable'


@pytest.mark.parametrize("mode", ["adaptive", "knowledge"])
@pytest.mark.parametrize("question,params,expected", [
    ("Суммируй топ 2 содержания Cr по верхней границе", {"aggregation_scope":"top","limit":2}, "12"),
    ("Суммируй все содержания Cr по верхней границе", {"aggregation_scope":"all","limit":1}, "15"),
    ("Сложи верхние границы Cr по всем материалам", {"limit":1}, "15"),
    ("Если сложить максимумы хрома по всему справочнику, что выйдет?", {"limit":1}, "15"),
])
def test_model_plans_chromium_sum_and_mcp_replays_it(harness, mode, question, params, expected):
    from test_knowledge import graphs

    backend = MockBackend()
    backend.resources = graphs()
    plan = {"operation":"sum_rank", "element":"Cr", "bound":"upper", **params}
    decisions = [call('query_knowledge', plan=plan), finish('S1')] if mode == "adaptive" else [plan]
    answer, events, requests, _ = harness(decisions, backend=backend, mode=mode, question=question)
    assert len(requests) == (2 if mode == "adaptive" else 1)
    tools = [event for event in events if event["event"] == "tool"]
    assert [event["name"] for event in tools] == ["query_knowledge"]
    assert tools[0]["result"]["sum_percent_points"] == expected
    assert len(tools[0]["result"]["rows"]) == params["limit"]
    report = next(event for event in events if event["event"] == "verification")
    assert report["query_plan"]["operation"] == "sum_rank"
    assert report["complete"] and report["data_verified"]
    assert report["request_coverage"]["parts"][0]["status"] == "answered"
    assert f"**{expected} п. п.**" in answer


def test_model_replans_if_it_confuses_all_materials_with_a_single_alloy(harness):
    from test_knowledge import graphs

    backend = MockBackend()
    backend.resources = graphs()
    answer, events, requests, _ = harness([
        call('query_knowledge', plan={'operation':'sum_bounds','subject':'A','elements':['Cr','Ni'],'sum_bound':'upper'}),
        call('query_knowledge', plan={'operation':'sum_rank','element':'Cr','bound':'upper','aggregation_scope':'all'}),
        finish('S1', answer='Сумма охватывает все марки с числовой верхней границей [S1].')
    ], backend=backend, question='Суммируй все содержания Cr по верхней границе')
    assert len(requests) == 3
    assert any(event['event']=='replanning' and 'aggregation_scope="all"' in event['message'] for event in events)
    assert '**15 п. п.**' in answer


def test_all_material_sum_retries_with_the_invalid_argument_path(harness):
    from test_knowledge import graphs

    backend = MockBackend()
    backend.resources = graphs()
    plan = {'operation':'sum_rank', 'element':'Cr', 'bound':'upper', 'limit':1}
    answer, events, _, _ = harness([
        call('query_knowledge', plan={**plan, 'aggregation_scope':'global'}),
        call('query_knowledge', plan={**plan, 'aggregation_scope':'all'}),
        finish('S1'),
    ], backend=backend, question='Если сложить максимумы хрома по всему справочнику, что выйдет?')
    assert any('call.arguments.plan.aggregation_scope' in e['message'] for e in events if e['event']=='replanning')
    assert len([e for e in events if e['event']=='tool']) == 1
    assert '**15 п. п.**' in answer
    report = next(e for e in events if e['event']=='verification')
    assert report['data_verified'] and report['complete']


def test_top_elements_replay_composition_of_previous_material(harness):
    from test_knowledge import component, graphs

    backend = MockBackend()
    backend.resources = graphs()
    graph = next(iter(backend.resources.values()))
    components = graph['successors'][0]['successors'][0]['successors'][0]['successors']
    components.extend([component('Fe', 60, 70), component('Ni', 5, 11), component('Cu', 0, 0.3)])
    question = 'Просуммируй верхние значения топ 3 элементов в этом материале'
    answer, events, _, _ = harness([
        call('query_knowledge', plan={'operation':'sum_bounds','subject':'A','sum_bound':'upper',
                                      'elements':['Cu','Ni','Fe']}),
        finish('S1'),
    ], backend=backend, question=question,
       history=[{'role':'assistant','content':'Состав A','query_plan':{'operation':'composition','subject':'A'}}])
    result = next(e['result'] for e in events if e['event'] == 'tool')
    assert [row[0] for row in result['rows']] == ['Fe','Ni','Cr']
    assert '**84 %**' in answer
    report = next(e for e in events if e['event'] == 'verification')
    assert report['query_plan']['elements_top'] == 3 and report['data_verified'] and report['complete']


def test_sum_remainder_excludes_previous_top_and_keeps_material_and_bound(harness):
    from test_knowledge import component, graphs

    backend = MockBackend()
    backend.resources = graphs()
    graph = next(iter(backend.resources.values()))
    components = graph['successors'][0]['successors'][0]['successors'][0]['successors']
    components.extend([component('Fe', 60, 70), component('Ni', 5, 11),
                       component('Cu', 0, 0.3), component('Mn', 0, 2)])
    history = [{'role':'assistant','content':'Топ-3 для A: Fe, Ni, Cr',
                'query_plan':{'operation':'sum_bounds','subject':'A','sum_bound':'upper','elements_top':3}}]
    answer, events, _, _ = harness([
        call('query_knowledge', plan={'operation':'sum_bounds'}),
        finish('S1'),
    ], backend=backend, history=history, question='Просуммируй остатки, помимо топ-3')
    report = next(e for e in events if e['event'] == 'verification')
    result = next(e['result'] for e in events if e['event'] == 'tool')
    assert [row[0] for row in result['rows']] == ['Mn', 'Cu']
    assert '**2.3 %**' in answer
    assert report['query_plan']['exclude_top_elements'] and report['data_verified'] and report['complete']


def test_ranking_not_converted_to_aggregate_when_model_selects_similar_operation(harness):
    from test_knowledge import graphs

    backend = MockBackend()
    backend.resources = graphs()
    ranking = {'element':'Cr','bound':'upper','order':'desc','limit':3}
    answer, events, requests, _ = harness([
        call('query_knowledge', plan={'operation':'sum_rank', **ranking}),
        call('query_knowledge', plan={'operation':'rank', **ranking}),
        finish('S1'),
    ], backend=backend, question='Покажи 3 материала с наибольшей верхней границей содержания Cr в процентах.')
    assert len(requests) == 3 and 'Рейтинг' in answer
    assert any(e['event']=='replanning' and 'operation=rank' in e['message'] for e in events)
    report = next(e for e in events if e['event']=='verification')
    assert report['query_plan']['operation']=='rank' and report['data_verified']


def test_model_can_paraphrase_verified_facts_with_citations(harness):
    answer, events, _, _ = harness([
        call('count_graph', path=PATH),
        finish('S1', answer='Всего в графе восемь вершин и одна ссылка [S1].'),
    ])
    report = next(e for e in events if e['event'] == 'verification')
    assert report['explanation_sources'] == ['S1'] and report['data_verified']
    assert '**Пояснение модели**' in answer and 'восемь вершин' in answer
    assert '**Сверенные результаты MCP**' in answer and 'Вершины: **8**' in answer


def test_model_must_cite_selected_evidence_for_factual_prose(harness):
    answer, events, _, _ = harness([
        call('count_graph', path=PATH),
        finish('S1', answer='В графе сто вершин [S99].'),
        finish('S1', answer='Есть сто циклов.'),
        finish('S1', answer='В графе восемь вершин [S1].'),
    ])
    assert 'сто вершин' not in answer and 'сто циклов' not in answer and 'восемь вершин' in answer
    assert any(e['event']=='replanning' and 'ссылки вида' in e['message'] for e in events)


def test_unrelated_code_request_stops_before_model_and_mcp(harness):
    answer, events, requests, _ = harness([], question='Напиши мне на питоне код что бы выводило Hello World')
    assert not requests and not any(e['event']=='tool' for e in events)
    assert 'IACPaaS' in answer and 'print(' not in answer
    assert next(e for e in events if e['event']=='verification')['status']=='out_of_scope'


def test_model_marks_other_unrelated_requests_without_returning_generated_answer(harness):
    decision = {'action':'out_of_scope','call':None,'evidence_ids':[],'question':'','sufficient':False,
                'assessment':'Запрос вне темы','answer':'Лишний текст'}
    answer, events, requests, _ = harness([decision], question='Составь рецепт сырников')
    assert len(requests) == 1 and not any(e['event']=='tool' for e in events)
    assert 'Лишний текст' not in answer
    assert next(e for e in events if e['event']=='verification')['status']=='out_of_scope'


def test_model_can_respond_about_conversation_without_new_tool_calls(harness):
    answer, events, requests, _ = harness([{
        'action':'respond','call':None,'evidence_ids':[],'question':'','sufficient':True,
        'assessment':'Вопрос о диалоге','answer':'Мы обсуждали историю запросов.',
    }], question='О чём мы только что говорили?', history=[{'role':'user','content':'Поговорим об истории запросов.'}])
    assert len(requests) == 1 and not any(e['event']=='tool' for e in events)
    report = next(e for e in events if e['event']=='verification')
    assert report['status']=='dialogue' and not report['data_verified']
    assert answer == 'Мы обсуждали историю запросов.'


def test_thirty_steps_do_not_repeat_successful_read_and_keep_verified_result(harness):
    answer,events,requests,_=harness([call('count_graph',path=PATH)]*30,max_steps=30)
    assert len(requests)==4
    assert len([e for e in events if e['event']=='tool'])==1
    report=next(e for e in events if e['event']=='verification')
    assert report['stop_reason']=='no_progress' and report['data_verified'] and not report['complete']
    assert 'Вершины: **8**' in answer and 'Остановлены повторы' in answer


def test_thinking_without_decision_stops_with_diagnostic(harness):
    answer,events,requests,_=harness([{'__payload__':{'message':{'content':'','thinking':'reasoning'}}}]*3,max_steps=30)
    assert len(requests)==3 and all(r['think'] is False for r in requests)
    assert 'thinking' in answer and 'think=false' in answer
    assert not any(e['event']=='tool' for e in events)


def test_different_limits_without_new_data_do_not_evade_progress_guard(harness):
    answer,events,requests,_=harness([call('query_knowledge',plan={'operation':'resources','limit':n}) for n in range(1,5)],max_steps=30,question='Покажи список ресурсов')
    assert len(requests)==4 and 'Учебные/База наблюдений' in answer
    assert next(e for e in events if e['event']=='verification')['stop_reason']=='no_progress'


def test_output_exhaustion_preserves_already_verified_data(harness):
    answer,events,_,_=harness([call('count_graph',path=PATH),{'__payload__':{'done_reason':'length','message':{'content':''}}}])
    assert 'Вершины: **8**' in answer and 'лимит вывода' in answer
    assert next(e for e in events if e['event']=='verification')['stop_reason']=='model_output_limit'


def test_model_timeout_preserves_already_verified_data(harness):
    answer,events,_,_=harness([call('count_graph',path=PATH),{'__timeout__':True}])
    assert 'Вершины: **8**' in answer and 'не ответила' in answer
    assert next(e for e in events if e['event']=='verification')['stop_reason']=='model_timeout'


@pytest.mark.parametrize('question',['Топ пять самых прочных сплавов','Топ сплав для ракетостроения по свойствам угодным этой области'])
def test_unsupported_ranking_requests_criteria_without_arbitrary_alloy(harness,question):
    answer,events,requests,_=harness([],question=question)
    assert not requests and 'измеряемый критерий' in answer and 'ВТ20Л' not in answer
    assert next(e for e in events if e['event']=='verification')['stop_reason']=='criteria_required'


def test_broad_question_cannot_be_reduced_to_two_element_fields(harness):
    answer,events,_,_=harness([call('query_knowledge',plan={'operation':'element','subject':'Fe'}),finish('S1')],
        backend=overview_backend(),question='О Fe выведи все сведения и связанных веществах')
    assert 'Связанные вещества' in answer and 'Оксид' in answer
    report=next(e for e in events if e['event']=='verification')
    assert report['complete'] and report['data_verified'] and not report['request_coverage']['missing']
    assert report['query_plan']['operation']=='overview'


def test_premature_finish_replans_instead_of_claiming_all_parts_done(harness):
    path='Загрузки/База химических элементов и веществ'
    answer,events,_,_=harness([call('count_graph',path=path),finish('S1'),
        call('query_knowledge',plan={'operation':'overview','subject':'Fe'}),finish('S2')],backend=overview_backend(),
        question='Выведи все сведения об Fe и связанные вещества')
    assert 'Оксид' in answer
    assert any(e['event']=='replanning' and 'Не выполнены части' in e['message'] for e in events)


def test_budget_exhaustion_keeps_verified_values_but_marks_missing_parts(harness):
    path='Загрузки/База химических элементов и веществ'
    answer,events,_,_=harness([call('count_graph',path=path)],backend=overview_backend(),max_steps=1,
        question='Все сведения об Fe и связанные вещества')
    report=next(e for e in events if e['event']=='verification')
    assert report['status']=='incomplete' and report['data_verified'] and not report['complete']
    assert 'Не выполнены части вопроса' in answer


def test_compound_structure_and_count_need_both_tools(harness):
    answer,events,_,_=harness([call('count_graph',path=PATH),finish('S1'),call('get_subgraph',path=PATH,root='',depth=1),finish('S1','S2')],
        question='Покажи структуру графа и посчитай количество вершин')
    report=next(e for e in events if e['event']=='verification')
    assert report['complete'] and len(report['request_coverage']['parts'])==2


def test_model_resolves_known_object_followup_and_reads_current_data(harness):
    answer,events,requests,_=harness([
        call('query_knowledge',plan={'operation':'overview','subject':'Fe','overview_sections':['substances']}),
        finish('S1', answer='В базе с железом связан оксид [S1].'),
    ], backend=overview_backend(), question='А какие связанные вещества нашлись?',
        history=[{'role':'assistant','content':'Старая карточка Fe','query_plan':{'operation':'element','subject':'Fe'}}])
    assert len(requests) == 2 and 'Оксид' in answer and 'Карточка объекта' not in answer
    assert 'В базе с железом связан оксид [S1].' in answer
    assert 'Связанные материалы' not in answer
    report=next(e for e in events if e['event']=='verification')
    assert report['complete'] and report['data_verified']


def test_model_cannot_request_generic_clarification_before_searching_explicit_element(harness):
    clarify={'action':'clarify','call':None,'evidence_ids':[],'question':'Что именно вас интересует?','sufficient':False,'assessment':'Нужно уточнение','answer':''}
    answer,events,_,_=harness([clarify,call('query_knowledge',plan={'operation':'element','subject':'Fe'}),finish('S1')],
        backend=overview_backend(),question='Расскажи о Fe')
    assert 'Оксид' in answer and any(e['event']=='replanning' for e in events)


def test_api_error_is_given_to_model_before_replanning(harness):
    class Flaky(MockBackend):
        attempts=0
        async def export(self,path,depth=None):
            self.attempts+=1
            if self.attempts==1:raise ValueError('IACPaaS: HTTP 503; повторите позже')
            return await super().export(path,depth)
    answer,events,requests,backend=harness([call('count_graph',path=PATH),call('get_inforesource',path=PATH),finish('S1')],backend=Flaky())
    assert backend.attempts==2
    assert '503' in json.dumps(requests[1],ensure_ascii=False)
    assert next(e for e in events if e['event']=='tool')['is_error'] is True
    assert 'КОРЕНЬ' in answer


def test_unknown_resource_cannot_be_guessed_and_model_recovers(harness):
    answer,events,requests,_=harness([call('count_graph',path='private/other'),call('list_inforesources'),call('count_graph',path=PATH),finish('S2')])
    assert '8' in answer
    assert any(e['event']=='replanning' for e in events)
    assert 'вне подключённой области' in json.dumps(requests[1],ensure_ascii=False)
    assert all(e['arguments'].get('path')!='private/other' for e in events if e['event']=='tool')


def test_result_path_is_used_for_next_subgraph_call(harness):
    answer,events,_,_=harness([call('query_graph',path=PATH,text='Основные жалобы'),
        call('get_subgraph',path=PATH,root='Основные жалобы',depth=1),finish('S2')])
    assert 'Основные жалобы' in answer
    assert next(e for e in events if e['event']=='verification')['status']=='verified_result'


def test_unseen_vertex_path_is_rejected_before_tool_call(harness):
    _,events,_,_=harness([call('get_subgraph',path=PATH,root='invented'),call('count_graph',path=PATH),finish('S1')])
    assert any(e['event']=='replanning' for e in events)
    assert [e['name'] for e in events if e['event']=='tool']==['count_graph']


def test_invalid_finish_must_be_repaired_not_displayed(harness):
    answer,events,requests,_=harness([finish('S99'),call('count_graph',path=PATH),finish('S1')])
    assert len(requests)==3 and '8' in answer
    assert any(e['event']=='replanning' for e in events)


def test_insufficient_result_continues_instead_of_early_answer(harness):
    answer,events,_,_=harness([call('list_inforesources'),call('query_graph',path=PATH,text='missing'),
        call('count_graph',path=PATH),finish('S3')])
    assert '8' in answer and len([e for e in events if e['event']=='tool'])==3


def test_step_limit_returns_explicitly_incomplete_facts(harness):
    answer,events,_,_=harness([call('list_inforesources'),call('count_graph',path=PATH)],max_steps=2)
    assert 'Поиск неполный' in answer
    assert next(e for e in events if e['event']=='verification')['status']=='incomplete'


def test_clarification_is_not_labelled_as_verified(harness):
    decision={'action':'clarify','call':None,'evidence_ids':[],'question':'Какую марку вы хотите сравнить?', 'sufficient':False,'assessment':'Не указана марка','answer':''}
    answer,events,_,_=harness([decision])
    assert answer==decision['question']
    assert next(e for e in events if e['event']=='verification')['status']=='needs_clarification'


@pytest.mark.parametrize('approved',[False,True])
def test_write_uses_human_approval_and_never_exposes_confirmation_capability(harness,tmp_path,approved,monkeypatch):
    from iacpaas_mcp.policy import WritePolicy
    minted=[];original=WritePolicy.issue
    def issue(self,*args):
        token=original(self,*args);minted.append(token);return token
    monkeypatch.setattr(WritePolicy,'issue',issue)
    previews=[]
    def approve(preview):previews.append(preview);return approved
    answer,events,requests,backend=harness([call('query_graph',path=PATH,text='Основные жалобы'),
        call('update_concept',path=PATH,concept_path='Основные жалобы',metaconcept_path='Группа наблюдений',mark='Новая группа'),finish('W1')],approve=approve)
    assert len(previews)==1 and 'confirm_token' not in json.dumps(previews)
    assert 'confirm_token' not in json.dumps([e for e in events if e['event']=='tool'])
    assert 'confirm_token' not in (tmp_path/'adaptive.jsonl').read_text(encoding='utf-8')
    assert minted and all(token not in json.dumps(requests) for token in minted)
    assert ('выполнено' in answer) is approved
    assert (backend.resources[PATH]['successors'][0]['name']=='Новая группа') is approved


def test_all_mcp_tools_have_typed_output_and_runtime_diagnostics():
    async def run():
        async with Client(build_server(backend=MockBackend())) as client:
            tools=(await client.list_tools()).tools
            for tool in tools:
                assert tool.output_schema and tool.output_schema.get('properties'),tool.name
            counts=next(t for t in tools if t.name=='count_graph').output_schema
            assert counts['properties']['nodes']['type']=='integer'
            bad=await client.call_tool('count_graph',{'path':'bad'})
            error=json.loads(bad.content[0].text)['error']
            assert bad.is_error and error['tool']=='count_graph' and error['code']=='resource_not_found' and error['retryable'] is False and error['suggestion']
    asyncio.run(run())


def test_decision_schema_includes_real_argument_types_and_hides_confirmation_token():
    async def run():
        async with Client(build_server(backend=MockBackend())) as client:return (await client.list_tools()).tools
    schema=decision_schema(asyncio.run(run()))
    raw=json.dumps(schema)
    assert 'confirm_token' not in raw and 'KnowledgePlan' in raw
    assert any(c.get('properties',{}).get('tool',{}).get('enum')==['count_graph'] for c in schema['properties']['call']['anyOf'])
    decision=call('count_graph',path=PATH,root='')
    from jsonschema import Draft202012Validator
    Draft202012Validator(schema).validate(decision)
    messages,metrics=messages_for('Вопрос',[],[{'tool':'count_graph','data':{'evidence_id':'S1','value':'large '*2000}}]*12,schema,24000)
    assert estimate_tokens({'messages':messages,'format':schema})<=24000
    assert metrics['omitted_observations']>0 and 'Вопрос' in messages[1]['content']


def test_invalid_platform_output_is_a_diagnostic_not_a_success():
    class Invalid(MockBackend):
        async def export(self, path, depth=None):
            return {'type':'КОРЕНЬ','name':123}
    async def run():
        async with Client(build_server(backend=Invalid())) as client:
            result=await client.call_tool('get_inforesource',{'path':PATH})
            assert result.is_error
            assert result.structured_content['error']['code']=='invalid_result'
    asyncio.run(run())


def test_subgraph_resource_vertex_confusion_gets_specific_repair_and_history(harness):
    answer,events,requests,_=harness([call('query_graph',path=PATH,text='Основные жалобы'),
        call('get_subgraph',path='Основные жалобы',depth=1),
        call('get_subgraph',path=PATH,root='Основные жалобы',depth=1),finish('S2')])
    followup=requests[2]['messages']
    rejected=json.loads(next(m['content'] for m in followup if m['role']=='assistant' and 'get_subgraph' in m['content']))
    assert rejected['call']['arguments']['path']=='Основные жалобы'
    assert 'arguments.root' in followup[-1]['content'] and PATH in followup[-1]['content']
    assert 'Непосредственные разделы: **2**' in answer and '```json' not in answer
    assert [e['name'] for e in events if e['event']=='tool']==['query_graph','get_subgraph']
    assert next(e for e in events if e['event']=='verification')['status']=='verified_result'


def test_successful_tool_arguments_and_assistant_decision_are_preserved(harness):
    _,_,requests,_=harness([call('query_graph',path=PATH,text='Основные жалобы',limit=3),
                          call('get_subgraph',path=PATH,root='Основные жалобы',depth=1),finish('S2')])
    messages=requests[1]['messages']
    previous=json.loads(next(m['content'] for m in messages if m['role']=='assistant'))
    assert previous['call']['arguments']['text']=='Основные жалобы'
    assert '"arguments"' in messages[-1]['content'] and '"limit": 3' in messages[-1]['content']


def test_model_schema_restricts_resources_and_requires_explicit_subgraph_root(harness):
    _,_,requests,_=harness([call('count_graph',path=PATH),finish('S1')])
    schema=requests[0]['format']
    subgraph=next(c for c in schema['properties']['call']['anyOf'] if c.get('properties',{}).get('tool',{}).get('enum')==['get_subgraph'])
    assert subgraph['properties']['arguments']['properties']['path']['enum']==[PATH]
    assert 'root' in subgraph['properties']['arguments']['required']


def test_missing_subgraph_root_is_repaired_instead_of_reading_the_wrong_root(harness):
    answer,events,_,_=harness([call('get_subgraph',path=PATH,depth=0),
                            call('get_subgraph',path=PATH,root='',depth=0),finish('S1')])
    assert len([e for e in events if e['event']=='tool'])==1
    assert any('arguments.root' in e.get('message','') for e in events if e['event']=='replanning')
    assert '(корень ИР)' in answer
