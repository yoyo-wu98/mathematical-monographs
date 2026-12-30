"""Post hoc controls. No selection or replacement of the locked observations."""
import hashlib
from .intervene import (torch, safe_open, inputs, Layers, teacher, fit, folded,
                        pullback, mix, run, save, ZERO, vary, project, weight_log)
from .fast import enable

REPAIRS = dict(early0=[0], early1=[1], early01=[0,1], late=[4,6,11], all=range(24))


def digest(layer):
    """All seven decoded projections, biases and both private norm scales."""
    h = hashlib.sha256()
    for k, v in sorted(layer.state_dict().items()):
        h.update(k.encode('ascii')+b'\0')
        h.update(v.contiguous().numpy().astype('<f4', copy=False).tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main():
    enable()
    root, x, _ = inputs(extra_validation=12)
    with safe_open(root/'model.safetensors', framework='pt', device='cpu') as f:
        net = Layers(root,f)
        train = net.embed(x['train'][:1,:256])
        pos = net.rope(train)
        ids = x['test']
        init, extra = net.embed(ids), net.embed(x['extra'])
        rope = net.rope(init)
        states, validation, layers = {}, {}, []
        for i in range(24):
            l = net.layer(i)
            cal, train = teacher(l,train,pos)
            cache = []
            joint, _ = fit(l,cal,'joint',cache=cache)
            raw = folded(l,cal,'rtn',(None,None))[0]
            q = folded(l,cal,'joint',joint)[0]
            def advance(key, block):
                states[key] = run(block,states.get(key,init),rope)
            advance('joint',q)
            log = dict(weights=weight_log(folded(l,cal,'joint',joint,None)[0],q))
            pullback(q,joint,[ZERO,ZERO],l)
            advance('pulled',q)
            repaired = mix(q,raw,('v','o'))
            for tag, mask in REPAIRS.items():
                advance('repair_'+tag, repaired if i in mask else q)
            del q, repaired
            for k in ('safe','bounded','rtn','smooth'):
                if k in ('safe','bounded'):
                    cached = folded(l,cal,k,vary(joint,k,cache))[0]
                    direct = folded(l,cal,k,(None,None))[0]
                    log[k] = dict(cached=digest(cached), direct=digest(direct))
                    assert log[k]['cached'] == log[k]['direct']
                    del direct
                    advance(k,cached)
                    block = cached
                else:
                    block = raw if k=='rtn' else folded(l,cal,k,(None,None))[0]
                if k != 'bounded':
                    validation[k] = run(block,validation.get(k,extra),rope)
                del block
            layers.append(log)
            print('control',i,flush=True)
        save('paired.json',dict(loss=net.finish(states,ids),layers=layers,
             validation=net.finish(validation,x['extra']),documents=x['extra_docs']))


if __name__ == '__main__':
    main()
