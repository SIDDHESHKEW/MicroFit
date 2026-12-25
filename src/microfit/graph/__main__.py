import argparse
import json
from dataclasses import asdict

from microfit.memory.lifetime import analyze_lifetimes
from microfit.memory.simulator import compare, simulate
from microfit.scheduling.optimizer import EXPERIMENTAL, STRATEGIES, optimize
from microfit.validation.profiles import PROFILES, validate_profiles
from .builder import graph_json, validate_order
from .importer import import_model


def main():
    parser = argparse.ArgumentParser(description="Inspect a local ONNX graph")
    parser.add_argument("model")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--lifetimes", action="store_true", help="show theoretical tensor lifetimes")
    view.add_argument("--graph", action="store_true", help="include edges and topology")
    parser.add_argument("--order", nargs="*", type=int, help="validate operation IDs in order")
    view.add_argument("--simulate", action="store_true", help="simulate theoretical tensor bytes")
    view.add_argument("--compare", nargs="*", type=int, help="candidate IDs versus source or --order")
    parser.add_argument("--budget-bytes", type=int, help="total tensor budget including weights")
    view.add_argument("--optimize", action="store_true", help="search theoretical tensor schedules")
    parser.add_argument("--algorithm", choices=("all", "investigate", *STRATEGIES, *EXPERIMENTAL), default="all")
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=100000)
    parser.add_argument("--max-nodes", type=int, default=8, help="exhaustive search only")
    parser.add_argument("--timeout", type=float, help="seconds per search")
    view.add_argument("--profile", choices=PROFILES, help="calibrate isolated execution policies")
    parser.add_argument("--blocks", type=int, default=2, help="fresh processes per policy")
    view.add_argument("--adaptive", action="store_true", help="calibrate and verify memory policies")
    parser.add_argument("--tile-rows", type=int, default=8)
    view.add_argument("--benchmark", action="store_true", help="isolated controlled benchmarks")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    view.add_argument("--execute", action="store_true", help="execute seeded feeds under --order")
    view.add_argument("--verify", action="store_true", help="compare both schedules with ONNX Runtime")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    if args.profile and args.order is not None:
        parser.error("--profile chooses its own validated order")
    if args.adaptive and args.order is not None:
        parser.error("--adaptive chooses its own validated order")
    if args.verify and args.order is not None:
        parser.error("--verify compares the original and recommended orders")
    if args.optimize and args.order is not None:
        parser.error("--optimize uses original ONNX order as baseline")
    if args.budget_bytes is not None and not (args.benchmark or args.optimize or args.simulate or args.compare is not None):
        parser.error("--budget-bytes requires --benchmark, --optimize, --simulate or --compare")
    try:
        if args.profile:
            report = validate_profiles(args.model, seed=args.seed, warmups=args.warmups,
                                       repeats=args.repeats, blocks=args.blocks, tile_rows=args.tile_rows)
            report["selected_profile"] = args.profile
            report["selected_candidate"] = report["profiles"][args.profile]
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        if args.adaptive:
            from microfit.validation.adaptive import adaptive
            result = adaptive(args.model, seed=args.seed, repeats=args.repeats, rows=args.tile_rows)
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        if args.benchmark:
            from microfit.validation.benchmark import benchmark
            result = benchmark(args.model, seed=args.seed, warmups=args.warmups, repeats=args.repeats,
                               budget_bytes=args.budget_bytes, beam_width=args.beam_width)
            print(json.dumps(result, indent=2, allow_nan=False))
            if not result["passed"]:
                raise SystemExit(1)
            return
        if args.verify:
            from microfit.validation.verify import verify
            result = verify(args.model, seed=args.seed, trials=args.trials)
            print(json.dumps(result, indent=2, allow_nan=False))
            if not result["passed"]:
                raise SystemExit(1)
            return
        model = import_model(args.model)
        if args.execute:
            import numpy as np
            from microfit.execution.engine import execute, seeded_inputs
            feeds = seeded_inputs(model, np.random.default_rng(args.seed))
            outputs, result = execute(model, feeds, args.order)
            result["seed"] = args.seed
            result["outputs"] = {k: dict(shape=list(v.shape), dtype=str(v.dtype), values=v.tolist())
                                 for k, v in outputs.items()}
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        if args.optimize:
            result = optimize(model.dag, algorithm=args.algorithm, beam_width=args.beam_width,
                              max_candidates=args.max_candidates, max_nodes=args.max_nodes,
                              timeout=args.timeout, budget_bytes=args.budget_bytes)
            print(json.dumps(result, indent=2))
            return
        if args.simulate or args.compare is not None:
            if args.simulate:
                result = simulate(model.dag, args.order, budget_bytes=args.budget_bytes)
            else:
                result = compare(model.dag, args.compare, baseline=args.order,
                                 budget_bytes=args.budget_bytes)
            print(json.dumps(result, indent=2))
            return
        if args.lifetimes:
            print(analyze_lifetimes(model.dag, args.order).to_json())
            return
        if args.order is not None:
            validate_order(model.dag, args.order)
    except ValueError as exc:
        parser.error(str(exc))
    print(graph_json(model.dag) if args.graph else json.dumps(asdict(model.graph), indent=2))


if __name__ == "__main__":
    main()
