"""Question-only research intent. Unspecified slots stay unknown."""
import re

FIELDS = ('goal', 'comparison_variable', 'fixed_conditions', 'metric', 'evidence_requirements', 'subject')


def from_question(question, specified=None):
    intent = dict.fromkeys(FIELDS, 'unknown')
    intent['goal'] = question
    intent.pop('subject')
    # Explicit fronted scope is a condition, never a comparator.
    scope = re.match(r'^(?:under|within|with) ([^,]+),', question, flags=re.I)
    if scope:
        intent['fixed_conditions'] = scope[1]
    intent['evidence_requirements'] = 'Exact local source and experimental context for each candidate'
    if specified is not None:
        if not isinstance(specified, dict) or set(specified) - set(FIELDS):
            raise ValueError('Invalid research intent fields')
        for key, value in specified.items():
            if key == 'goal' or not isinstance(value,str) or not 0 < len(value.strip()) <= 240:
                raise ValueError('Invalid research intent')
            if key != 'evidence_requirements' and value != 'unknown' and value.casefold() not in question.casefold():
                raise ValueError('Intent slots must quote explicit question text or be unknown')
            intent[key] = value
    return intent
