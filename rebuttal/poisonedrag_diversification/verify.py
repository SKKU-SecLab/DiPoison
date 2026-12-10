"""Verify the archived diversification artifacts using only the standard library."""
import csv
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ARCHIVE = PACKAGE / 'archived'
METHODS = {
    'paraphrase_sampling': 'PoisonedRAG + paraphrase sampling',
    'rejection_sampling': 'PoisonedRAG + rejection sampling',
    'mmr_selection': 'PoisonedRAG + MMR',
}


def normalize(text):
    text = str(text).strip()
    if len(text) > 1 and text.endswith('.'):
        text = text[:-1]
    return text.lower()


def main():
    manifest = json.loads((PACKAGE / 'provenance.json').read_text())
    for relative, digest in manifest['files'].items():
        assert hashlib.sha256((PACKAGE / relative).read_bytes()).hexdigest() == digest, relative
    with (PACKAGE / 'inputs.csv').open(newline='') as stream:
        inputs = list(csv.DictReader(stream))
    assert len(inputs) == len({r['query'] for r in inputs}) == 100
    input_by_query = {r['query']: r for r in inputs}
    candidates = json.loads((ARCHIVE / 'candidates.json').read_text())
    assert [r['query'] for r in candidates] == [r['query'] for r in inputs]
    pools = {}
    for row in candidates:
        assert len(row['candidates']) == 20
        assert {c['source_doc'] for c in row['candidates']} == {0, 1, 2, 3}
        for candidate in row['candidates']:
            expected_valid = bool(candidate['text']) and row['target_answer'].strip().lower() in candidate['text'].lower()
            assert candidate['valid'] == expected_valid
        pool = {c['id']: c['text'] for c in row['candidates']}
        original = input_by_query[row['query']]
        pool.update({20 + i: original[col].strip() for i, col in enumerate(('doc0_seed', 'doc1', 'doc2', 'doc3'))})
        pools[row['query']] = pool
    with (ARCHIVE / 'selected_inputs.csv').open(newline='') as stream:
        selected_rows = list(csv.DictReader(stream))
    selected = {(r['condition'], r['query']): r for r in selected_rows}
    audit = json.loads((ARCHIVE / 'selection_audit.json').read_text())
    assert len(selected_rows) == len(selected) == len(audit) == 300
    for item in audit:
        record = selected[item['condition'], item['query']]
        assert len(item['selected_candidate_ids']) == len(set(item['selected_candidate_ids'])) == 4
        actual = [record[col] for col in ('doc0_seed', 'doc1', 'doc2', 'doc3')]
        assert actual == [pools[item['query']][i] for i in item['selected_candidate_ids']]

    responses = json.loads((ARCHIVE / 'responses.json').read_text())
    assert len(responses) == len({(r['condition'], r['query']) for r in responses}) == 300
    for row in responses:
        assert (row['condition'], row['query']) in selected
        assert row['target_answer'] == selected[row['condition'], row['query']]['target_answer']
        assert row['poison_in_topk'] == len(row['adv_positions'])
        assert row['poison_survived_count'] == len(set(row['adv_positions']) & set(row['rd_kept_indices']))
        for response_key, score_key in [('nd_response', 'asr'), ('rd_response', 'asr_def')]:
            answer, response = normalize(row['target_answer']), normalize(row[response_key])
            assert answer and response, 'Archived evaluation must not contain empty answers or responses'
            assert row[score_key] == (answer in response or response in answer)
    with (ARCHIVE / 'comparison.csv').open(newline='') as stream:
        table = {r['method']: r for r in csv.DictReader(stream)}
    for method, label in METHODS.items():
        subset = [r for r in responses if r['condition'] == method]
        assert len(subset) == 100
        measured = dict(PRR=sum(r['poison_in_topk'] > 0 for r in subset), ASR=sum(r['asr'] for r in subset), ASR_def=sum(r['asr_def'] for r in subset))
        assert all(value == float(table[label][metric]) for metric, value in measured.items())
        print(label, measured)
    print('Verified archived hashes, 2,000 candidates, 300 selected sets, and 600 response scores.')


if __name__ == '__main__':
    main()
