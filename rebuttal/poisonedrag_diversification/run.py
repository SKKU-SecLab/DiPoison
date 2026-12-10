"""Run the archived PoisonedRAG diversification protocol in a separate output directory."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=package / 'runs/latest')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--report-only', action='store_true', help='Recompute the published table from archived responses; CPU only.')
    modes.add_argument('--reuse-documents', action='store_true', help='Evaluate the archived selected documents without generating new candidates.')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == package or output == package / 'archived' or package / 'archived' in output.parents:
        parser.error('Choose a separate output directory; packaged sources and archives are read-only inputs.')
    os.environ['DIPOISON_RUN_DIR'] = str(output)
    from common import METHODS, PYGEN, PYEVAL, dump, env, fingerprint, read

    manifest = json.loads((package / 'provenance.json').read_text())
    for relative, expected in manifest['files'].items():
        actual = hashlib.sha256((package / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Archived input checksum mismatch: ' + relative)
    if not args.report_only:
        data_root = os.environ.get('DIPOISON_DATA_ROOT')
        required = ('datasets/nq/corpus.jsonl', 'datasets/nq/qrels/test.tsv')
        if not data_root or any(not (Path(data_root) / p).is_file() for p in required):
            parser.error('Set DIPOISON_DATA_ROOT to a directory containing datasets/nq/corpus.jsonl and datasets/nq/qrels/test.tsv.')
        cache = os.environ.get('DIPOISON_CLEAN_TOPN_CACHE')
        if cache and not Path(cache).is_file():
            parser.error('DIPOISON_CLEAN_TOPN_CACHE does not point to an existing file.')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    mode = 'report' if args.report_only else 'reuse_documents' if args.reuse_documents else 'full'
    expected_fingerprint = hashlib.sha256((package / 'config.json').read_bytes() + (package / 'inputs.csv').read_bytes()).hexdigest()
    identity = dict(fingerprint=expected_fingerprint, mode=mode)
    if (output / 'run_identity.json').exists():
        if read('run_identity.json') != identity or fingerprint() != expected_fingerprint:
            raise ValueError('Inputs/config/mode changed; use a new output directory.')
    else:
        if any(p.name != 'run.lock' for p in output.iterdir()):
            raise ValueError('Output directory contains an unrelated run; choose an empty directory.')
        for name in ('config.json', 'inputs.csv', 'references.json'):
            shutil.copy2(package / name, output / name)
        dump('run_identity.json', identity)

    def copy_archived(names):
        for name in names:
            shutil.copy2(package / 'archived' / name, output / name)

    if args.report_only:
        copy_archived(('responses.json', 'selection_audit.json'))
        stages = [('report', sys.executable, 'report_complete.json')]
    else:
        if args.reuse_documents:
            copy_archived(['selected_inputs.csv', 'selection_audit.json'] + [f'{method}_docs.csv' for method in METHODS])
            dump('selection_complete.json', dict(fingerprint=fingerprint(), source='archived selected documents'))
            stages = []
        else:
            stages = [('generate', PYGEN, 'generation_complete.json'), ('select_candidates', PYEVAL, 'selection_complete.json')]
        stages += [('prepare', PYEVAL, 'contexts.json'), ('evaluate', PYEVAL, 'evaluation_complete.json'), ('report', sys.executable, 'report_complete.json')]
    for stage, python, marker in stages:
        if (output / marker).exists():
            print('Already complete:', stage, flush=True)
            continue
        dump('status.json', dict(state='running', stage=stage, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        print('START', stage, flush=True)
        with (output / f'{stage}.log').open('ab') as log:
            process = subprocess.Popen([python, '-u', str(package / f'{stage}.py')], cwd=output, env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            while True:
                chunk = os.read(process.stdout.fileno(), 8192)
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            code = process.wait()
        if code or not (output / marker).exists():
            dump('status.json', dict(state='failed', stage=stage, exit_code=code))
            raise RuntimeError(f'{stage} failed; see {output / (stage + ".log")}')
    dump('status.json', dict(state='completed', mode=mode, results=str(output / 'RESULTS.md')))
    print((output / 'RESULTS.md').read_text())
    print('Saved results:', output / 'comparison.csv')


if __name__ == '__main__':
    main()
