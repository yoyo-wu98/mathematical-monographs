"""Offline quantize, benchmark, single-prompt and interactive streaming commands."""
import argparse
import json
from pathlib import Path
import sys
import time

import mlx.core as mx

from .model import GROUP, generate_stream, load_model, memory_policy, model_bytes
from .precond import ALL_METHODS, NV_SPECIAL, ROTATED, convert, save_quantized
from .tokenizer import Tokenizer
from .data import corpus


def find_cache(model, supplied):
    if supplied:
        return Path(supplied)
    for p in Path(model).resolve().parents:
        if (p/'scale_datasets/wikitext2_train.txt').is_file():
            return p
    raise FileNotFoundError('use --cache DIR for the local corpus')


def parser():
    cli = argparse.ArgumentParser(prog='bw_mlx',description=__doc__)
    sub = cli.add_subparsers(dest='cmd', required=True)
    for name in ('quantize','benchmark','generate','chat'):
        p = sub.add_parser(name)
        p.add_argument('--model', required=True, type=Path)
        if name in ('quantize','benchmark'):
            p.add_argument('--cache',type=Path,help='directory containing scale_datasets/ and code*.json')
            p.add_argument('--allow-bf16-drift',action='store_true',
                           help='explicitly enable experimental rotated models')
        if name == 'quantize':
            p.add_argument('--method',choices=ALL_METHODS,default='bw_fold')
            p.add_argument('--mode',choices=GROUP,default=None)
            p.add_argument('--out',type=Path,required=True)
        elif name == 'benchmark':
            p.add_argument('--method',choices=ALL_METHODS,action='append')
            p.add_argument('--modes',default=','.join(GROUP))
            p.add_argument('--out',default=Path('benchmark.json'),type=Path)
            p.add_argument('--demo',type=Path,help='new directory for the mxfp4 bw_fold variant')
            p.add_argument('--windows',type=int,default=8)
            p.add_argument('--repeats',type=int,default=3)
            p.add_argument('--steps',type=int,default=64)
        else:
            if name == 'generate':
                p.add_argument('--prompt',required=True)
            p.add_argument('--max-tokens',type=int,default=128)
            p.add_argument('--temperature',type=float,default=0.)
            p.add_argument('--top-p',type=float,default=1.)
            p.add_argument('--seed',type=int,default=0)
    return cli


def stream(net, tok, args, text):
    ids=tok.encode(text, add_special_tokens=True)
    stats={}
    decoder=tok.decoder()
    pieces=[]
    mx.reset_peak_memory()
    for i in generate_stream(net, ids, args.max_tokens, args.temperature, args.top_p, tok.stop, stats):
        chunk=decoder.decode(tok.token_bytes(i))
        pieces.append(chunk)
        print(chunk,end='',flush=True)
    pieces.append(decoder.decode(b'',final=True))
    print(pieces[-1],flush=True)
    speed=stats['decode_tok_s']
    rate='n/a' if speed is None else f'{speed:.2f}'
    print(f"prefill {stats['prefill_tok_s']:.1f} tok/s | decode {rate} tok/s | "
          f"peak Metal {stats['peak_metal_gb']:.3f} GB",file=sys.stderr,flush=True)
    return ''.join(pieces)


def main(argv=None):
    args=parser().parse_args(argv)
    selected = getattr(args,'method',None) or []
    if isinstance(selected,str):
        selected = [selected]
    if set(selected).intersection(ROTATED):
        if not args.allow_bf16_drift:
            raise SystemExit('Rotation failed CPU BF16 equivalence. Experimental: --allow-bf16-drift')
        print('WARNING: experimental rotation; CPU BF16 drift exceeds 0.02',file=sys.stderr)
    memory_policy()
    if args.cmd=='benchmark':
        from .bench import benchmark
        benchmark(args.model,find_cache(args.model,args.cache),args.out,
                  args.modes.split(','),args.demo,args.windows,args.repeats,args.steps,methods=args.method)
        return
    if args.cmd=='quantize' and args.out.exists():
        raise FileExistsError(args.out)
    mx.random.seed(getattr(args,'seed',0))
    t=time.perf_counter()
    net=load_model(args.model)
    print(f'Loaded {model_bytes(net)/1e9:.3f} GB weights in {time.perf_counter()-t:.3f} s',
          file=sys.stderr)
    tok=Tokenizer(args.model)
    if args.cmd=='quantize':
        mode = args.mode or ('nvfp4' if args.method in NV_SPECIAL else 'mxfp4')
        cal=[]
        if args.method not in ('mlx_default', 'nvfp4_lift'):
            cal,_,_=corpus(tok,find_cache(args.model,args.cache))
        meta=convert(net,cal,args.method,mode)
        if cal:
            from .data import digest
            meta['calibration_sha256']=digest(cal)
        save_quantized(net,args.model,args.out,meta)
        print(json.dumps({k:v for k,v in meta.items() if k not in ('search','conditions','blocks')}))
    elif args.cmd=='generate':
        stream(net,tok,args,args.prompt)
    else:
        print('Base-model completion chat. /reset clears history; /quit exits.',file=sys.stderr)
        history=''
        while True:
            try:
                line=input('You> ')
            except (EOFError,KeyboardInterrupt):
                print()
                return
            if line.strip() in ('/quit','/exit'):
                return
            if line.strip()=='/reset':
                history=''
                continue
            if not line.strip():
                continue
            text=history+'User: '+line+'\nAssistant:'
            print('Model> ',end='',flush=True)
            try:
                answer=stream(net,tok,args,text)
                history=text+answer.split('\nUser:')[0]+'\n'
            except ValueError as e:
                print(f'{e}; try /reset',file=sys.stderr)
