import re


CHOICE_LABEL_RE = re.compile(
    r"\b(?:true|false|option[1-2]|answer[1-5]|ending[1-4]|solution[1-2])\b",
    flags=re.IGNORECASE,
)


def extract_choice_label(text):
    match = CHOICE_LABEL_RE.search(str(text))
    return match.group(0).lower() if match else None


def compute_choice_accuracy(prediction, reference):
    pred_label = extract_choice_label(prediction)
    ref_label = extract_choice_label(reference)
    return float(pred_label is not None and pred_label == ref_label)
