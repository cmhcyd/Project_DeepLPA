import argparse
import json
from .runner import train_cwola, infer_cwola


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train'); train.add_argument('--config', required=True)
    commands.add_parser('diagnose').add_argument('--run_dir', required=True)
    commands.add_parser('ablate').add_argument('--config', required=True)
    compare = commands.add_parser('compare')
    compare.add_argument('--runs', nargs='+', required=True)
    compare.add_argument('--out', required=True)
    infer = commands.add_parser('infer'); infer.add_argument('--run_dir', required=True)
    infer.add_argument('--files', nargs='+', required=True); infer.add_argument('--output_root', required=True)
    args = parser.parse_args()
    if args.command == 'train':
        with open(args.config, encoding='utf8') as source: result = train_cwola(json.load(source))
    elif args.command == 'compare':
        from .diagnostics import compare_cwola_runs
        runs = {}
        for spec in args.runs:
            name, _, path = spec.partition(':')
            if not name or not path or name in runs:
                parser.error('expected unique name:directory pairs')
            runs[name] = path
        result = compare_cwola_runs(runs, args.out)
    elif args.command == 'diagnose':
        from .diagnostics import diagnose
        report = diagnose(args.run_dir)
        result = {k: report[k] for k in ('oof_auc', 'score_disclaimer')}
    elif args.command == 'ablate':
        from .diagnostics import ablate
        with open(args.config, encoding='utf8') as source:
            result = ablate(json.load(source))
    else:
        result = infer_cwola(args.run_dir, args.files, args.output_root)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
