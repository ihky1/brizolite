"""Deterministic question-to-claim conversion. No dataset or answer key input."""
import re
from experiments.ray15_format import completion


def claim(d,q,o):
    q = q.strip().rstrip('?.')
    if '{answer}' in q or ' _ ' in d:
        return completion(d,q,o)
    if q.lower().startswith('who ') and not re.match(r'who (did|does|do) (?!not )',q,re.I):
        return d,f'{o} {q[4:]}.'
    if re.match(r'^(what|which) (is|was|has|had|will|can|would|did|does|do|[a-z]+ed)\b',q,re.I):
        rest = q.split(' ',1)[1]
        if not re.match(r'(did|does|do) ',rest,re.I):
            return d,f'{o} {rest}.'
    m = re.fullmatch(r'Which (?:person|one|participant|individual|worker|candidate|team|student) (.+)',q,re.I)
    if m:
        return d,f'{o} {m[1]}.'
    m = re.fullmatch(r'(?:What|Which) (.+?) (?:is|was) (.+)',q,re.I)
    if m:
        return d,f'The {m[1]} of {m[2]} is {o}.'
    if q.startswith('How is this claim related to the text?'):
        return d,f'The relation between the passage and {q.split("?",1)[1].strip()} is {o}.'
    if o.casefold() in ('yes','no'):
        statement = re.sub(r'^(is|was|are|were|can|does|do|did|has|have) (the \w+|he|she|it|they) ',
                           lambda m:m[2]+' '+m[1].lower()+' ',q,flags=re.I)
        return d,('It is true that ' if o.casefold()=='yes' else 'It is false that ')+statement+'.'
    if q.lower().startswith(('which statement','which sentence','which option')):
        return d,f'{o} is the statement that fits the evidence.'
    return d,f'The answer to “{q}?” is {o}.'


def hypothesis(d,q,o):
    evidence,h = claim(d,q,o)
    return f'Context: {evidence}\nStatement: {h}\nDoes this statement make sense given the context? Answer Yes or No only.'
