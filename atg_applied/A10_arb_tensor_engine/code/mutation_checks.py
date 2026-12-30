"""Change one AST node at a time. Kill by test assertion, not digest mismatch."""
import ast
from pathlib import Path
import os
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FLAT = (HERE/'polytope_arb.py').is_file()
BASE = HERE if FLAT or (HERE/'arb_tensor_engine').is_dir() else HERE.parent
PKG = 'arb_tensor_engine'
MUTANTS = [
    ('placement','range(1,n+1)','range(1,n)','test_full_mask_equal'),
    ('placement','left[0][0]+right[0][0]<100','False','test_merge'),
    ('placement','-c.payoff(x,c.charge)','c.payoff(x,c.charge)','test_midpoint_tie'),
    ('placement','3*d','2*d','test_lex_total'),
    ('placement','F(1,2)','F(1)','test_pool_gap'),
    ('scenarios','sum(y*f for y,f in law)','sum(y for y,f in law)','test_frequency'),
    ('scenarios','-16*20000','-16*2000000','test_tail_cut'),
    ('scenarios','y*min(left,f)','y*f','test_split_atom'),
    ('scenarios',"burst and u('common',10)<(7 if hot else 1)",'False','test_common'),
    ('scenarios','l.sign*int(v.states[shock.state][l.event])','0','test_terminal'),
    ('scenarios','row[-1]','row[0]','test_limit_price'),
    ('scenarios','max(loss,row[0]-min(h))','loss','test_limit_price'),
    ('scenarios','rem*50000','0','test_reverse_exit'),
    ('scenarios','gap<=t','gap<t','test_cut_tie'),
    ('scenarios','T15*stdev(delta)/4','2.131*stdev(delta)/4','test_band'),
    ('polytope_arb','perimeter / 2','perimeter / 3','test_width'),
    ('polytope_arb','bits[i] <= bits[j]','bits[i] >= bits[j]','test_implication'),
    ('polytope_arb','-sign * ((-sign*p)//d) * d','(p//d)*d','test_ask'),
    ('polytope_arb','a*b*c-1','a*b*c+1','test_triangle'),
    ('l2_execution','sign*total+fee','sign*total-fee','test_walk'),
    ('l2_execution','self._pending[0][0]<=time','self._pending[0][0]<time',
     'test_cancel_race'),
    ('l2_execution','margin <= objective','margin < objective','test_threshold'),
    ('l2_execution','area/(1-a)','area','test_cvar_atom'),
    ('l2_execution','p*(c+z*rat(sigma_sqrt_tau))','p*c','test_two_error'),
    ('strategies','v.age,100','v.age,0','test_wipe'),
    ('polytope_arb','edge<=0','edge<0','test_zero_cycle'),
    ('polytope_arb','-sign * ((-sign*p)//d) * d','-((-p)//d)*d','test_bid'),
    ('polytope_arb','l.cost()+rat(toll)','l.cost()','test_ternary_not_binary'),
    ('l2_execution','self.rate*total','self.rate*total*sign','test_sell_rate'),
    ('l2_execution','sign*(v-p)>=0','sign*(v-p)>0','test_maker'),
    ('l2_execution','tail_mean([(top-v[q],p) for p,v in data],a)-top',
      'tail_mean([(top-v[q],p) for p,v in data],a)','test_tail_translation'),
    ('strategies','v.toll*r.quantity','0','test_hand_cash'),
    ('strategies','l.sign*touch-v.exit_loss','l.sign*touch','test_release'),
    ('strategies','l.sign*touch-v.exit_loss','l.sign*touch-2*v.exit_loss','test_release'),
    ('strategies','gross>hurdle','gross>=hurdle','test_hurdles'),
    ('strategies',"0 if policy=='gross' else sum(l.fee for l in v.legs)",'0','test_hurdles'),
    ('strategies','r.cash-ref.cash','ref.cash-r.cash','test_hand_cash'),
    ('strategies',"v.age and j==1 and draw(i,'release',2)",'False','test_release'),
    ('strategies','v.age+gap','v.age+gap+1','test_release'),
    ('strategies','range(TRAIN)','range(TRAIN,2*TRAIN)','test_rank'),
    ('strategies','sorted(x)[(len(x)-1)*3//4]','0','test_rank'),
    ('strategies','Decimal(n-1)','Decimal(n)','test_sample'),
    ('strategies','(i-start)%BLOCK','(i-start)%(BLOCK*2)','test_block_reset')
]


def load(path):
    file = BASE/(Path(path).name if FLAT else path)
    if not file.is_file() and path.startswith('code/'):
        file = HERE/Path(path).name
    return file.read_text('utf8')


def main():
    os.environ.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with tempfile.TemporaryDirectory(prefix='mutate-') as td:
        p = Path(td)
        (p/PKG).mkdir()
        for name in ('__init__','polytope_arb','l2_execution','strategies','placement','scenarios','legacy'):
            f = PKG+'/'+name+'.py'
            (p/f).write_text(load(f))
        (p/'suite.py').write_text(load('tests/test_arb_tensor_engine.py'))
        (p/'calibrate.py').write_text(load('code/calibrate.py'))
        def run(target=None):
            select = '' if not target else ",argv=['test','-k',"+repr(target)+"]" 
            return subprocess.run([sys.executable,'-I','-S','-B','-c',
              "import sys; sys.path.insert(0,'.'); import unittest; unittest.main('suite'"+select+")"],
              cwd=p,capture_output=True,text=True)
        baseline = run()
        if baseline.returncode or 'Ran 94 tests' not in baseline.stderr:
            raise RuntimeError(baseline.stderr)
        for name,old,new,target in MUTANTS:
            rel = PKG+'/'+name+'.py'
            source = load(rel)
            tree = ast.parse(source)
            expected = ast.dump(ast.parse(old,mode='eval').body)
            class Change(ast.NodeTransformer):
                hits = 0
                def generic_visit(self,node):
                    if isinstance(node,ast.expr) and ast.dump(node)==expected:
                        self.hits += 1
                        return ast.copy_location(ast.parse(new,mode='eval').body,node)
                    return super().generic_visit(node)
            change = Change()
            tree = change.visit(tree)
            if change.hits!=1:
                raise ValueError((old,change.hits))
            mutated = ast.unparse(ast.fix_missing_locations(tree))
            compile(mutated,rel,'exec')
            (p/rel).write_text(mutated)
            r = run(target)
            (p/rel).write_text(source)
            if r.returncode!=1 or 'FAIL: '+target+' ' not in r.stderr:
                raise ValueError((old,r.stderr))
            print('KILL',name,old,'=>',new,target,'exit',r.returncode)
        print('PASS baseline=0 killed=%d/%d'%(len(MUTANTS),len(MUTANTS)))


if __name__=='__main__':
    main()
