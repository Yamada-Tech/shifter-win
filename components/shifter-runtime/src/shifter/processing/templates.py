"""Sandboxed rendering of model-provided chat templates."""
from datetime import datetime,timezone
import json
from jinja2 import StrictUndefined, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

class GenerationBlock(Extension):
    """Render the text of a Hugging Face generation span."""
    tags = {'generation'}

    def parse(self, parser):
        token = next(parser.stream)
        body = parser.parse_statements(('name:endgeneration',), drop_needle=True)
        return nodes.CallBlock(self.call_method('_render'), [], [], body).set_lineno(token.lineno)

    def _render(self, caller):
        return caller()


def validate_template_options(options):
    reserved = {"messages", "tools", "documents", "bos_token", "eos_token",
                "pad_token", "unk_token", "add_generation_prompt"}
    if not isinstance(options, dict):
        raise ValueError("chat_template_kwargs must be an object")
    if reserved & options.keys():
        raise ValueError("chat_template_kwargs cannot override engine-managed template inputs")
    if "enable_thinking" in options and not isinstance(options["enable_thinking"], bool):
        raise ValueError("chat_template_kwargs.enable_thinking must be boolean")
    return options


class ChatTemplate:
    def __init__(self,source,tokenizer_configuration,*,message_defaults=None):
        env=ImmutableSandboxedEnvironment(undefined=StrictUndefined,trim_blocks=True,lstrip_blocks=True,extensions=(GenerationBlock,))
        def fail(message):raise ValueError(message)
        env.globals.update(raise_exception=fail,strftime_now=lambda pattern:datetime.now(timezone.utc).strftime(pattern))
        env.filters['tojson']=lambda value,ensure_ascii=False,indent=None,separators=None,sort_keys=False:json.dumps(value,ensure_ascii=ensure_ascii,indent=indent,separators=separators,sort_keys=sort_keys)
        self.template=env.from_string(source)
        self.message_defaults=message_defaults
        self.defaults={'tools':None,'documents':None,'add_generation_prompt':True}
        for name in ('bos_token','eos_token','pad_token','unk_token'):
            value=tokenizer_configuration.get(name,'')
            self.defaults[name]=value.get('content','') if isinstance(value,dict) else (value or '')
    def _message(self,message):
        # Templates written for tool-capable chat servers read message.tool_calls
        # unconditionally. Text-only requests carry no such field, and model
        # templates are evaluated with StrictUndefined, so give every message an
        # explicit empty list instead of leaving the attribute undefined.
        message={**self.message_defaults,**message} if self.message_defaults else dict(message)
        message.setdefault('tool_calls',[])
        return message
    def render(self,messages,options=None):
        values={**self.defaults,**(options or {}),'messages':[self._message(message) for message in messages]}
        return self.template.render(**values)
