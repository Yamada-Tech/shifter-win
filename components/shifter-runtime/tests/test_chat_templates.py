import pytest
from jinja2.exceptions import SecurityError
from shifter.processing.templates import ChatTemplate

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
