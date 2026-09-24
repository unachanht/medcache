"""Run with python -m lemma_bench from the repository root."""
import argparse
import os


def parser():
    ap = argparse.ArgumentParser(description='Construct LEMMA-Bench locally from credentialed MIMIC records.')
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Extract and clean records; no model server needed')
    p.add_argument('--mimic-hosp', default=os.environ.get('MIMIC_DATA'))
    p.add_argument('--mimic-note', default=os.environ.get('MIMIC_NOTE_DATA'))
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--pool', type=int, default=160)
    p.add_argument('--min-visits', type=int, default=8)
    p.add_argument('--cohort-file', help='Private JSON list of subject IDs (or object with subject_ids); overrides n/pool selection')
    p.add_argument('--chunksize', type=int, default=500_000)
    p.add_argument('--out', default='outputs/lemma/records')
    for cmd in ('generate', 'verify'):
        p = sub.add_parser(cmd, help='Author candidates' if cmd == 'generate' else 'Filter candidates using grounded and no-record checks')
        if cmd == 'generate':
            p.add_argument('--records', default='outputs/lemma/records')
        else:
            p.add_argument('--candidates', default='outputs/lemma/candidates')
        p.add_argument('--out', default='outputs/lemma/' + ('candidates' if cmd == 'generate' else 'verified'))
        p.add_argument('--base-url', required=True, help='Authorized OpenAI-compatible endpoint, including /v1')
        p.add_argument('--model', required=True, help='Model name served by the endpoint')
        p.add_argument('--api-key-env', default='LEMMA_API_KEY', help='Environment variable containing the optional endpoint key')
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--guidelines', default=None, help='Optional local guideline directory with manifest.json')
    p = sub.add_parser('validate', help='Validate an existing local benchmark against extracted records')
    p.add_argument('--benchmark', default='outputs/lemma/verified/benchmark.json')
    p.add_argument('--records', default='outputs/lemma/records')
    p.add_argument('--record-format', choices=('record', 'generated'), default='record', help='Use generated for an authorized original annotations/gen bundle')
    p.add_argument('--check-paper-counts', action='store_true', help='Require 188 questions / 91 patients / 82-46-60 split; does not verify exact question identity')
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        if args.command == 'prepare':
            if not args.mimic_hosp or not args.mimic_note:
                ap.error('Set MIMIC_DATA and MIMIC_NOTE_DATA, or pass --mimic-hosp and --mimic-note.')
            from .records import prepare
            prepare(args)
        elif args.command == 'validate':
            from .questions import validate
            validate(args)
        else:
            from .questions import Client, GUIDELINES, generate, verify
            args.guidelines = args.guidelines or GUIDELINES
            client = Client(args.base_url, args.model, os.environ.get(args.api_key_env, ''), args.seed)
            (generate if args.command == 'generate' else verify)(args, client)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        ap.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
