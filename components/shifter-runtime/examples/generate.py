"""Generate through the shared runtime, loading the model once."""
import argparse
import json
import time
from pathlib import Path

from shifter.processing import resolve_generation
from shifter.recipes.contracts import RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.runtime.generation import generate_tokens
from shifter.weights import inspect_artifact


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--max-tokens',type=int,default=64)
    parser.add_argument('--context',type=int,default=8192)
    parser.add_argument('--mtp',type=int,choices=range(1,6))
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--shi-execution',choices=('artifact','three-product-dynamic'),default='artifact')
    args=parser.parse_args()
    profile={'context_size':args.context,'scheduling':{'max_sequences':1,'prefill_chunk_size':4096},
             'speculative':{'method':'mtp' if args.mtp else 'none','max_tokens':args.mtp}}
    profile['shi_execution']=args.shi_execution
    if args.cache_dir:profile['cache_dir']=str(args.cache_dir)
    artifact=inspect_artifact(args.model)
    plan=resolve_recipe(RecipeContext(artifact,profile,args.model.resolve().parent))
    started=time.perf_counter();owner=plan.recipe.prepare(plan)
    prepared_seconds=time.perf_counter()-started
    try:
        execution=owner.bind('default');processor=owner.processor
        ids=processor.encode(args.prompt)
        policy=resolve_generation({'max_tokens':args.max_tokens,'temperature':0.,'seed':17},{},set(),args.context-len(ids))
        started=time.perf_counter()
        tokens=list(generate_tokens(execution,processor,ids,policy))
        seconds=time.perf_counter()-started
        print(json.dumps({'text':processor.decode(tokens),'shi_execution':plan.configuration['shi_execution'],'input_tokens':len(ids),
            'generated_tokens':len(tokens),'preparation_seconds':prepared_seconds,
            'request_seconds':seconds,'output_tokens_per_request_second':len(tokens)/seconds,
            'timing_scope':'prefill and generation; preparation excluded'},ensure_ascii=False))
    finally:owner.close()


if __name__=='__main__':main()
