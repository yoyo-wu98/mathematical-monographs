"""Content-addressed, article-separated draws and contiguous full-test scorer."""
from .real import (ROOT, os, json, torch, np, pq, Path, AutoTokenizer, sha, trace,
                   components, F, hashlib, load, ids, clock, math)
import sys
E = ROOT/'evidence'
MODEL = '060db6499f32faf8b98477b0a26969ef7d8b9987'
DATA = 'b08601e04326c79dfdd32d625aee71d232d685c3'


def save(file, data):
    (E/file).write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


def inputs(*, extra_validation=0):
    root = Path(os.environ['QWEN_DIR'])
    old = json.loads((E/'real.json').read_text())
    assert all(sha(root/f) == h for f,h in old['model'].items())
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    meta = dict(checkpoint=MODEL, dataset=DATA, model=old['model'], splits={},
                protocol=sha(E/'protocol.md'), overlap32=0)
    def grams(t):
        return {v.numpy().astype('<i4').tobytes() for v in t.unfold(0,32,1)}
    def digest(t):
        return hashlib.sha256(t.numpy().astype('<i4').tobytes()).hexdigest()
    used = set()
    out = {}
    for split,n in [('train',256),('test',1024)]:
        t,rec = ids(tok,split,n)
        assert rec == old[split] and not used.intersection(grams(t[0]))
        used.update(grams(t[0]))
        out['old'+split] = t.reshape(-1,128) if split=='test' else t
    draws=[('train',5,1024),('validation',2,128),('test',12,128)]
    if extra_validation:
        draws.append(('validation',extra_validation,128))
    for split,k,n in draws:
        p, = (Path(os.environ['WIKI_DIR'])/DATA/'wikitext-2-raw-v1').glob(split+'-*.parquet')
        h = sha(p)
        assert h == (old[split]['parquet'] if split!='validation' else
                     '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c')
        rows = pq.read_table(p,columns=['text'],use_threads=False).column(0).to_pylist()
        def tokens(rows):
            return torch.tensor(tok('\n\n'.join(rows), add_special_tokens=False,
                         truncation=False, verbose=False, return_attention_mask=False)['input_ids'])
        starts = [i for i,s in enumerate(rows) if i>512 and s.startswith(' = ')
                  and s.strip().endswith(' =') and s.count('=')==2]
        batch, desc = [], []
        for a,b in zip(starts,starts[1:]+[len(rows)]):
            t = tokens(rows[a:b])[:n]
            if len(t)!=n or used.intersection(grams(t)):
                continue
            used.update(grams(t))
            desc.append(dict(start=a,end=b,count=n,tokens=digest(t),prefix=digest(t[:256])))
            batch.append(t)
            if len(batch)==k:
                break
        assert len(batch)==k
        if split in out:
            # Last draw: the locked articles and discovery grams are already excluded.
            out['extra'] = torch.stack(batch)
            out['extra_docs'] = desc
            continue
        out[split] = torch.stack(batch)
        meta['splits'][split] = dict(parquet=h,documents=desc)
        if split=='test':
            out['all'] = tokens(rows)
            meta['full'] = dict(count=len(out['all']),tokens=digest(out['all']),stride=512)
    if (E/'inputs.json').exists():
        assert meta == json.loads((E/'inputs.json').read_text())
    return root,out,meta


def model(root):
    m=load(root)
    assert all(p.device.type=='cpu' and p.dtype==torch.float32 for p in m.parameters())
    assert len(m.model.layers)==24 and torch.get_num_threads()==1
    return m


def losses(m, batch, prefix=32):
    h=m.model(batch,use_cache=False).last_hidden_state[:,prefix-1:-1].flatten(0,1)
    labels=batch[:,prefix:].flatten()
    v=torch.cat([F.cross_entropy(m.lm_head(x),y,reduction='none')
                 for x,y in zip(h.split(96),labels.split(96))])
    assert torch.isfinite(v).all()
    return v.view(len(batch),-1).tolist()


@torch.inference_mode()
def full(name):
    root,x,meta=inputs()
    if name=='inputs':
        save('inputs.json',meta)
        print(meta)
        return
    m=model(root)
    start=clock()
    if name!='fp':
        from tri_quant.modules import fold_
        assert name in ('safe','smooth')
        cal=trace(m,x['train'][:1,:256])
        for i,l in enumerate(m.model.layers):
            for j,(b,n) in enumerate(components(l)):
                fold_(b,n(cal[i,j]),norm=n,method=name,fmt='mxfp4')
    fit=clock()-start
    times=[]
    dst=E/('full_'+name+'.jsonl')
    with dst.open('w') as f:
        for i,t in enumerate(x['all'].split(512)):
            if len(t)<2:
                continue
            a=losses(m,t[None],1)[0]
            times.extend(a)
            f.write(json.dumps(dict(offset=512*i,loss=a),separators=(',',':'))+'\n')
            f.flush()
            if i%20==0:
                print(name,i,len(times),math.exp(np.mean(times)),clock()-start,flush=True)
    print(name,fit,len(times),math.exp(np.mean(times)),clock()-start)


if __name__=='__main__':
    full(sys.argv[1])
