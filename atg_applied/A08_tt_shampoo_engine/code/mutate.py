"""In-memory single faults. An exception unrelated to the oracle is not a kill."""
from pathlib import Path
import sys
import unittest
import importlib
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
FLAT=(HERE/'test_release.py').is_file()
if FLAT:
    sys.path[:0]=[str(HERE/'tt_shampoo-0.3.3-py3-none-any.whl'),str(HERE)]
else:
    sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import test_release as tests
import test_tt_shampoo as base

FAULTS=[
 ('normal','if not np.array_equal(h*h[k,i,j],','if False and not np.array_equal(h*h[k,i,j],','distinct_subspace'),
 ('optimizer','if common_score(torch.stack(', 'if False and common_score(torch.stack(', 'distinct_subspace'),
 ('spectrum','[align_repeats(original)]','[np.eye(m,n)]','rotated_product'),
 ('spectrum','bool(1.>limit)','bool(1.>=limit)','scalar_boundary'),
 ('spectrum','bool(1.>limit)','False','scalar_boundary'),
 ('spectrum','and scalar_products(original)','and False','scalar_boundary'),
 ('normal','if common is None:', 'if True:', 'rotated_deficient'),
 ('normal','if one:', 'if True:', 'ambiguous_basis'),
 ('normal','if previous is not None and momentum:', 'if False:', 'orthogonal_rhs'),
 ('normal','d/((d+lam)*(u@u))','d/((d-lam)*(u@u))','orthogonal_rhs'),
 ('optimizer','y = product_action(ref.numpy(),rhs,cfg["damping"])',
  'y = product_action(ref.numpy(),g.numpy(),cfg["damping"]) + (cfg["momentum"]*product_action(ref.numpy(),decode_rhs(previous,g.shape),cfg["damping"]) if previous else 0)',
  'cancellation'),
 ('normal','Fraction(str(momentum))','Fraction(momentum)','cancellation'),
 ('normal','*decode_rhs(previous,gradient.shape)','*rational(decode_rhs(previous,gradient.shape).astype(float))','tiny_tail'),
 ('optimizer','ref.numpy(),rhs,cfg["damping"]','ref.numpy(),v.numpy(),cfg["damping"]','buffer_precision'),
 ('optimizer','if not cfg["storage"]:\n                        exact =','if tiny_ridge(cfg["damping"],max(g.shape)):\n                        exact =','buffer_precision'),
 ('optimizer','if name in saved:', 'if name in saved and name!="rhs":','exact_restart'),
 ('optimizer','if t and cfg["momentum"] and "rhs" not in s:', 'if False:', 'exact_restart'),
 ('optimizer','accumulate(previous,g.numpy(),','accumulate(previous,v.numpy(),','cached_cancellation'),
 ('optimizer','ref.numpy(),rhs,cfg["damping"]','ref.numpy(),g.numpy(),cfg["damping"]','cached_cancellation'),
 ('normal','(ridge,dimension+ridge)','(ridge,dimension)','guard_band'),
 ('normal','values[0] <= RESOLUTION','values[0] < RESOLUTION','guard_band'),
 ('diagnostics','if unresolved(x,damping,original) or unresolved(y,damping,original.transpose(0,2,1)):','if False:','guard_band'),
 ('codec','math.ceil(Fraction(a)/Fraction(delta))','math.ceil(a/delta)','exact_cells'),
 ('codec','if any(k < 1 or k > 2**52 for k in n):','if False:','exact_cells'),
 ('codec','j = (Fraction(x)/Fraction(a)+1)*k//2','j = int((x+a)*k/(2*a))','exact_cells'),
 ('optimizer','check(-1073<=exponent.item()<=1024)','pass','corrupt'),
 ('optimizer','if not torch.isfinite(result).all():','if False:','result_overflow'),
 ('tt_precond','if abs(shift)<32:', 'if True:', 'gauge'),
 ('tt_precond','if small_spectrum(w)', 'if False', 'ambiguous_basis'),
 ('codec','not math.isfinite(delta)','False','nonfinite_layout'),
 ('spectrum','neg += 1\n        i,k','neg += 0\n        i,k','two_by_two_pivot'),
 ('spectrum','np.sqrt(lo)*np.sqrt(hi) if lo < .01*hi else lo+(hi-lo)*.5','lo+(hi-lo)*.5','tiny_route'),
 ('spectrum','else lower>limit','else lower>limit and ridge>1e-15','tiny_route'),
 ('optimizer','info["above"] if','not info["above"] if','flag_priority'),
 ('spectrum','raise ArithmeticError("unresolved spectral bracket")','return float(lo),float(hi)','resolution'),
 ('diagnostics','if trace and sign == 1:', 'if False:', 'projection'),
 ('tt_precond','return .5*x + .5*x.conj().T','return x','hermitian'),
 ('optimizer','if not cfg["storage"]:\n                    raise', 'if False:\n                    raise', 'reraise'),
 ('codec','math.ceil(t/h-.5)','round(t/h)','odd_half'),
 ('optimizer','("choice","blocks","cache","rhs")','("choice","blocks","rhs")','skew_resume'),
 ('optimizer','_group({**self.defaults,**param_group})','pass','groups'),
 ('optimizer','_state(state_dict["state"][key],p,cfg)','pass','corrupt'),
 ('optimizer','s["buf"].mul(cfg','s["buf"].mul_(cfg','recover'),
 ('diagnostics','for _ in range(2):','for _ in range(0):','iteration'),
 ('tt_precond','z = a / scale','if scale < 1e-13: return 1\n    z = a / scale','rescale'),
 ('tt_precond','v.conj()) / den','v) / den','skew_cache'),
 ('tt_precond','(-1 if skew','(1 if skew','skew_cache'),
 ('normal','x = x / peak','x = x','score_scale'),
 ('optimizer','("choice","blocks","cache","rhs")','("blocks","cache","rhs")','resume'),
 ('optimizer','>= threshold','> threshold','ties'),
 ('optimizer','> limit','>= limit','ties'),
 ('optimizer','[t % w]','[(t+1) % w]','ring'),
 ('diagnostics','cap/max(cap,radius)','1.','action_and_clip'),
 ('diagnostics','project(z, sign)','project(z, 1)','skew_detection'),
 ('spectrum','below = pivots - neg','below = pivots + neg','schur'),
 ('spectrum','return _guarded_count(d, y, z)','return int(np.count_nonzero(eig < 0))','repeat_three'),
 ('spectrum','return _guarded_count(d, y, z)','return min(int(np.count_nonzero(eig < 0)),int(np.count_nonzero(d<z)))','repeat_seven'),
 ('spectrum','(n+8*k+4)*eps*size','-1.','sign_recovery'),
 ('spectrum','if not 0 <= neg <= min(k,pivots):','if False:','count_guards'),
 ('spectrum','if ((pos and samples','if False and ((pos and samples','count_guards'),
 ('spectrum','if low != inertia(-k*n):','if False:','sign_recovery'),
 ('spectrum','lower <= limit < upper','False','unresolved_refresh'),
 ('spectrum','else lower>limit','else True','interior'),
 ('spectrum','else lower>limit','else False','interior'),
 ('optimizer','if not info.get("above",False):','if True:','lazy'),
 ('optimizer','"anchor" if choice==1 else "both"','"both"','lazy'),
 ('optimizer','check(lo>limit+1e-7 if above else hi<limit-1e-7)','pass','screen_restore'),
 ('optimizer','check(c[2-bond]==0 and c[3]==0 and c[2]<=r*cfg["refresh"])','pass','count_restore'),
 ('diagnostics','if not g.any():','if False:','zero')
]


def run(case):
    cls={'zero':base.Diagnostic,'skew_detection':base.Diagnostic,'schur':base.Spectrum}.get(case,tests.Release)
    return cls('test_'+case).run()


def main():
    for name,old,new,case in FAULTS:
        mod=importlib.import_module('tt_shampoo.'+name)
        src=(HERE/(name+'.py') if FLAT else Path(mod.__file__)).read_text()
        assert src.count(old)==(2 if case in ("resume","skew_resume") else 1) and run(case).wasSuccessful(),case
        # Keep bound function references in the imported callers live.
        import types
        scope=vars(mod).copy()
        exec(compile(src.replace(old,new),mod.__file__,'exec'),scope)
        changed=[]
        def swap(a,b):
            if hasattr(a,"__wrapped__") and hasattr(b,"__wrapped__"):
                from inspect import unwrap
                return swap(unwrap(a),unwrap(b))
            if isinstance(a,types.FunctionType) and a.__module__==mod.__name__ and not hasattr(a,"__wrapped__"):
                changed.append((a,a.__code__))
                a.__code__=b.__code__
        try:
            for key,obj in list(vars(mod).items()):
                if isinstance(obj,type) and obj.__module__==mod.__name__:
                    for attr in vars(obj):
                        swap(getattr(obj,attr),getattr(scope[key],attr))
                else:
                    swap(obj,scope[key])
            result=run(case)
            assert result.failures or result.errors, (case,'survived')
            last=(result.failures+result.errors)[0][1].strip().splitlines()[-1]
            if result.errors:
                assert any(t in last for t in ('ValueError','KeyError','FloatingPointError',
                                               'LinAlgError','ArithmeticError')),last
            print('KILL',name,case,old,'=>',new,last[:130])
        finally:
            for obj,code in reversed(changed):
                obj.__code__=code
    assert len({f[:3] for f in FAULTS})==len(FAULTS)
    print('killed',len(FAULTS))


if __name__=='__main__':
    main()
