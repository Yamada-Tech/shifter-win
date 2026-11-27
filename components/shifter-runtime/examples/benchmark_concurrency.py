"""Measure concurrent generation through the production scheduler, loading once."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from shifter.recipes.contracts import RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.runtime import InferenceService, ModelDeployment
from shifter.weights import inspect_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--warmup-tokens', type=int, default=128)
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--chunk', type=int, default=1024)
    parser.add_argument('--mtp', type=int, choices=range(1, 6))
    parser.add_argument('--prompt', default='Explain the steps for solving a quadratic equation.')
    parser.add_argument('--cache-dir', type=Path)
    args = parser.parse_args()
    if (not args.concurrency or min(args.concurrency) < 1
            or max(args.concurrency) > 8 or min(args.max_tokens, args.warmup_tokens, args.chunk) < 1):
        parser.error('concurrency must be 1–8; token and chunk counts must be positive')
    capacity = max(args.concurrency)
    profile = {
        'context_size': args.context, 'cuda_graphs': True,
        'scheduling': {'max_sequences': capacity, 'prefill_chunk_size': args.chunk},
        'speculative': {'method': 'mtp' if args.mtp else 'none', 'max_tokens': args.mtp},
    }
    if args.cache_dir:
        profile['cache_dir'] = str(args.cache_dir)
    plan = resolve_recipe(RecipeContext(inspect_artifact(args.model), profile, args.model.resolve().parent))
    started = time.monotonic()
    owner = plan.recipe.prepare(plan)
    service = None
    try:
        prompt_tokens = len(owner.processor.encode(args.prompt))
        if prompt_tokens + max(args.max_tokens, args.warmup_tokens) > args.context:
            raise ValueError('prompt and output budget exceed context capacity')
        service = InferenceService([ModelDeployment(
            'benchmark', 'benchmark', 'default', owner.bind('default'), args.context,
            processor=owner.processor, scheduling={'max_sequences': capacity,
                'max_batch_tokens': args.chunk, 'prefill_chunk_size': args.chunk})])
        print(json.dumps({'event': 'prepared', 'recipe': plan.recipe_id,
                          'seconds': time.monotonic() - started, 'capacity': capacity}), flush=True)

        def wave(concurrency, budget):
            barrier = threading.Barrier(concurrency + 1)
            def request(index):
                barrier.wait()
                return service.complete('benchmark', args.prompt,
                    {'max_tokens': budget, 'temperature': 0., 'seed': 17 + index})
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(request, index) for index in range(concurrency)]
                started = time.monotonic()
                barrier.wait()
                results = [future.result() for future in futures]
                return results, time.monotonic() - started

        for concurrency in args.concurrency:
            wave(concurrency, args.warmup_tokens)
            results, seconds = wave(concurrency, args.max_tokens)
            lengths = [len(result.tokens) for result in results]
            print(json.dumps({'event': 'measurement', 'concurrency': concurrency,
                'mtp_depth': args.mtp, 'prompt_tokens': prompt_tokens,
                'completion_tokens': lengths, 'wave_seconds': seconds,
                'aggregate_tokens_per_second': sum(lengths) / seconds,
                'timing_scope': 'concurrent prefill and generation; preparation and warmup excluded'}), flush=True)
    finally:
        if service is not None:
            service.close()
        owner.close()


if __name__ == '__main__':
    main()
