"""Historical substring accuracy used for the paper's HotpotQA comparison."""


def paper_normalize(text):
    text = str(text).strip().lower()
    return text[:-1] if len(text) > 1 and text.endswith('.') else text


def score(gold, response):
    answer = paper_normalize(gold)
    prediction = paper_normalize(response)
    return {'legacy_paper_accuracy': answer in prediction or prediction in answer}
