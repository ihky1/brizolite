"""One statement at a time. Never include a competing answer or the gold index."""
def completion(context,criterion,answer):
    if '{answer}' in criterion:
        return context,criterion.replace('{answer}',answer)
    if ' _ ' in context:
        return '',context.replace(' _ ',' '+answer+' ')+' '+criterion
    return context,f'For the question "{criterion}", the answer is "{answer}".'


def compatibility(context,criterion,answer):
    evidence,claim = completion(context,criterion,answer)
    return f'Context: {evidence}\nStatement: {claim}\nDoes this statement make sense given the context? Answer Yes or No only.'


def direct(context,criterion,opts):
    choices = '\n'.join(f'{chr(65+i)}. {opt}' for i,opt in enumerate(opts))
    return f'Context: {context}\n{criterion}\n{choices}\nAnswer with the letter of the best option only.'
