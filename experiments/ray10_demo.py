"""Small research console. Keep production CLI on its published weights."""
import argparse
import json
import torch
from experiments.ray_v10 import Universal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('query')
    parser.add_argument('options',nargs='*')
    parser.add_argument('--task',choices=('binary','ranking','action','rule'),default='binary')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Universal().load()
    if args.task=='rule':
        if args.options or args.text:
            parser.error('Use an empty context and a single rank rule')
        response = model.predict([args.query])[0]
    elif args.options:
        if args.task=='ranking':
            values = model.score([(doc,args.query) for doc in args.options],'ranking')
            response = dict(index=values.index(max(values)),logits=values)
        else:
            response = model.choose(args.text,args.query,args.options,args.task)
        response['choice'] = args.options[response['index']]
    else:
        if args.task!='binary':
            parser.error('Supply candidates')
        value = model.score([(args.text,args.query)])[0]
        response = dict(yes=value>=0,logit=value)
    print(json.dumps(response,ensure_ascii=False))


if __name__=='__main__':
    main()
