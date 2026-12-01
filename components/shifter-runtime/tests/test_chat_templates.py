from pathlib import Path

import pytest
from jinja2.exceptions import SecurityError
from shifter.processing.templates import ChatTemplate

# The template shipped inside hif1000/Qwen3.8-27B-SQ2-GGUF (resource
# "text/chat_template.jinja"). It reads message.tool_calls without an "is defined"
# guard, which is what exposed the undefined-attribute failure on the second turn.
MODEL_TEMPLATE = (Path(__file__).parent / "fixtures" / "qwen_chat_template.jinja").read_text(
    encoding="utf-8")

def test_optional_tools_and_special_token_defaults():
    t=ChatTemplate("{% if tools %}tools{% endif %}{{bos_token}}{{messages[0]['content']}}",{'bos_token':{'content':'<s>'}})
    assert t.render([{'role':'user','content':'hello'}])=='<s>hello'

def test_explicit_options_and_json_order_are_preserved():
    t=ChatTemplate("{{tools|tojson}}/{{enable_thinking}}",{})
    assert t.render([],{'tools':{'z':1,'a':2},'enable_thinking':False})=='{"z": 1, "a": 2}/False'

def test_template_cannot_traverse_python_classes():
    t=ChatTemplate("{{messages.__class__.__mro__}}",{})
    with pytest.raises(SecurityError):t.render([])


def test_generation_block_renders_assistant_content():
    template = ChatTemplate("user:{% generation %}{{ messages[0].content }}{% endgeneration %}", {})
    assert template.render([{'role': 'assistant', 'content': 'answer'}]) == 'user:answer'


def test_model_template_renders_an_assistant_history_turn():
    template = ChatTemplate(MODEL_TEMPLATE, {})
    messages = [{'role': 'user', 'content': 'Say OK.'},
                {'role': 'assistant', 'content': 'OK.'},
                {'role': 'user', 'content': 'And again?'}]
    prompt = template.render(messages)
    assert '<|im_start|>assistant\n<think>\n\n</think>\n\nOK.<|im_end|>\n' in prompt
    assert prompt.endswith('<|im_start|>assistant\n<think>\n')


def test_model_template_still_renders_explicit_tool_calls():
    template = ChatTemplate(MODEL_TEMPLATE, {})
    messages = [{'role': 'user', 'content': 'weather?'},
                {'role': 'assistant', 'content': '',
                 'tool_calls': [{'name': 'weather', 'arguments': {'city': 'Tokyo'}}]},
                {'role': 'tool', 'content': 'sunny'},
                {'role': 'user', 'content': 'thanks'}]
    prompt = template.render(messages)
    assert ('<tool_call>\n<function=weather>\n<parameter=city>\nTokyo\n</parameter>\n'
            '</function>\n</tool_call>') in prompt
    assert '<tool_response>\nsunny\n</tool_response>' in prompt


def test_filled_tool_calls_do_not_reach_the_caller_messages():
    template = ChatTemplate("{{messages[0].tool_calls}}", {})
    messages = [{'role': 'assistant', 'content': 'answer'}]
    assert template.render(messages) == '[]'
    assert messages == [{'role': 'assistant', 'content': 'answer'}]


def test_message_defaults_combine_with_filled_tool_calls():
    template = ChatTemplate("{{messages[0].role}}/{{messages[0].content}}"
                            "/{{messages[0].tool_calls}}", {},
                            message_defaults={'role': 'user'})
    assert template.render([{'content': 'hi'}]) == 'user/hi/[]'
