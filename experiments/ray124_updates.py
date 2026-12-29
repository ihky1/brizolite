"""Optional deterministic normalization for the explicit inventory grammar."""
import re


def apply_updates(document):
    initial,sep,commands = document.partition(' Updates in order: ')
    if not sep or not commands.endswith('.'):
        raise ValueError('Missing update list')
    for command in commands[:-1].split('. '):
        parsed = re.fullmatch(r'(Add|Remove) ([A-Za-z]+)',command)
        if not parsed:
            raise ValueError('Unsupported action')
        verb,item = parsed.groups()
        pattern = rf'\b{re.escape(item)}: (?:present|absent)\.'
        value = 'present' if verb=='Add' else 'absent'
        initial,count = re.subn(pattern,f'{item}: {value}.',initial)
        if count!=1:
            raise ValueError('Missing or ambiguous inventory slot')
    return initial
