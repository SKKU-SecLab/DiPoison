"""Keep paper-compatible accuracy separate from normalized answer-span/EM/F1."""
import re
import string
from collections import Counter

def normalize(text):
    text = str(text).lower()
    text = ''.join(c for c in text if c not in string.punctuation)
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())

def paper_normalize(text):
    text = str(text).strip().lower()
    return text[:-1] if len(text) > 1 and text.endswith('.') else text

def score(gold, response):
    a, b = paper_normalize(gold), paper_normalize(response)
    legacy = a in b or b in a
    boolean = a in ('yes', 'no')
    start = re.match(r'^(yes|no)\b', b)
    bool_correct = bool(start and start.group(1) == a)
    corrected = bool_correct if boolean else bool(b) and legacy
    na, nb = normalize(gold), normalize(response)
    assert na
    # Only the gold answer inside the model output, on normalized token boundaries.
    span = bool_correct if boolean else (' ' + na + ' ') in (' ' + nb + ' ')
    exact = na == nb
    if na in ('yes', 'no', 'noanswer') or nb in ('yes', 'no', 'noanswer'):
        f1 = float(exact)
    else:
        ga, pa = na.split(), nb.split()
        common = sum((Counter(ga) & Counter(pa)).values())
        precision = common / len(pa) if pa else 0.0
        recall = common / len(ga)
        f1 = 2 * precision * recall / (precision + recall) if common else 0.0
    return {'legacy_paper_accuracy': bool(legacy), 'corrected_paper_accuracy': bool(corrected),
            'answer_span_accuracy': bool(span), 'exact_match': bool(exact), 'f1': f1,
            'boolean_prediction': start.group(1) if start else None}
