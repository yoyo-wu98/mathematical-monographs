"""Separate, fixed second-checkpoint test; no selection."""
from .corpus import E,DATA,Path,os,torch,pq,sha,AutoTokenizer,load,json,losses,save,trace,components,clock,np
from .fast import enable
from tri_quant.modules import fold_
import hashlib


@torch.inference_mode()
def main():
    enable()
    path=Path(os.environ['SMOL_DIR'])
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    meta=json.loads((E/'inputs.json').read_text())
    data=dict(checkpoint='93efa2f097d58c2a74874c7e644dbc9b0cee75a2',
              model={f:sha(path/f) for f in meta['model']},loss={},fit_s={},tokens={},
              plan=sha(E/'extension.md'))
    def articles(split,count,n):
        p,=(Path(os.environ['WIKI_DIR'])/DATA/'wikitext-2-raw-v1').glob(split+'-*.parquet')
        assert sha(p)==meta['splits'][split]['parquet']
        r=pq.read_table(p,columns=['text'],use_threads=False).column(0).to_pylist()
        rows=[]
        for d in meta['splits'][split]['documents'][:count]:
            a=tok('\n\n'.join(r[d['start']:d['end']]),add_special_tokens=False)['input_ids']
            assert len(a)>=n
            rows.append(a[:n])
        data['tokens'][split]=[hashlib.sha256(np.array(a,dtype='<i4').tobytes()).hexdigest() for a in rows]
        return torch.tensor(rows)
    train=articles('train',1,256)
    test=articles('test',12,128)
    grams=lambda x:set(tuple(y) for y in x.unfold(1,32,1).flatten(0,1).tolist())
    assert not grams(train).intersection(grams(test))
    data['overlap32']=0
    for k in ('fp','rtn','smooth','had','joint','orient','cap','safe','bounded'):
        m=load(path)
        assert len(m.model.layers)==30 and all(p.device.type=='cpu' for p in m.parameters())
        t=clock()
        if k=='fp':
            cal=trace(m,train)
        else:
            for i,l in enumerate(m.model.layers):
                for j,(b,n) in enumerate(components(l)):
                    fold_(b,n(cal[i,j]),norm=n,method=k,fmt='mxfp4')
        data['fit_s'][k]=clock()-t
        data['loss'][k]=sum([losses(m,part) for part in test.split(3)],[])
        print(k,np.exp(np.mean(data['loss'][k])),flush=True)
        del m
    save('transfer.json',data)


if __name__=='__main__':
    main()
