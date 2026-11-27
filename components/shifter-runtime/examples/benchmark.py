"""Measure fresh-state forward throughput across input lengths in one preparation."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from shifter.recipes.contracts import ExecutionBatch,RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.weights import inspect_artifact


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('--lengths',type=int,nargs='+',default=[1,2,4,5,8,16,17,32,64,128,256,512,1024,2048,4096,8192])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--chunk',type=int,default=4096)
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--shi-execution',choices=('artifact','three-product-dynamic'),default='artifact')
    args=parser.parse_args()
    if args.repeats<1 or min(args.lengths)<1:parser.error('lengths and repeats must be positive')
    profile={'context_size':max(8192,max(args.lengths)),
             'scheduling':{'max_sequences':1,'prefill_chunk_size':args.chunk},'cuda_graphs':True}
    profile['shi_execution']=args.shi_execution
    if args.cache_dir:profile['cache_dir']=str(args.cache_dir)
    artifact=inspect_artifact(args.model)
    plan=resolve_recipe(RecipeContext(artifact,profile,args.model.resolve().parent))
    started=time.perf_counter();owner=plan.recipe.prepare(plan)
    print(json.dumps({'event':'prepared','seconds':time.perf_counter()-started,'recipe':plan.recipe_id,'shi_execution':plan.configuration['shi_execution']}),flush=True)
    try:
        execution=owner.bind('default')
        print(json.dumps({'event':'composition','bindings':execution.component_bindings()}),flush=True)
        source=owner.processor.encode('The capital of France is Paris. One plus one equals two. ')
        if not source:raise ValueError('tokenizer produced an empty benchmark input')
        bank=np.resize(np.asarray(source,np.int32),max(args.lengths))
        for length in args.lengths:
            wall=[];native=[]
            for repetition in range(args.repeats+1):
                slot=execution.resources.reserve(1)[0]
                try:
                    started=time.perf_counter();gpu=0.
                    for first in range(0,length,args.chunk):
                        ids=bank[first:min(first+args.chunk,length)];outputs=np.zeros(len(ids),np.int8)
                        outputs[-1]=first+len(ids)==length
                        result=execution.execute_batch(ExecutionBatch(ids,np.arange(first,first+len(ids),dtype=np.int32),np.full(len(ids),slot,np.int32),outputs))
                        gpu+=result.native_seconds
                    seconds=time.perf_counter()-started
                    if repetition:wall.append(seconds);native.append(gpu)
                finally:execution.resources.release([slot])
            print(json.dumps({'event':'measurement','input_tokens':length,
                'wall_tokens_per_second':length/statistics.median(wall),
                'native_tokens_per_second':length/statistics.median(native),
                'warmups':1,'repeats':args.repeats,'selected_output_rows':1,
                'timing_scope':'fresh-state input forward; preparation excluded'}),flush=True)
        print(json.dumps({'event':'memory','statistics':owner.memory_statistics()}),flush=True)
    finally:owner.close()


if __name__=='__main__':main()
