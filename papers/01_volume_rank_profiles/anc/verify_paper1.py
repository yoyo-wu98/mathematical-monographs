#!/usr/bin/env python3
"""Independent publication and arithmetic audit. No Lean build or research writes."""
import sys, re, hashlib, subprocess, math, unicodedata
from pathlib import Path
from fractions import Fraction as F
from math import comb, factorial as fact
from collections import Counter
sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
H = P / 'certificates/heavy_uniqueness'
if not __debug__: raise SystemExit('This verifier requires assertions.')
try:
    import mpmath as mp
except ImportError:
    raise SystemExit('Use a Python environment with mpmath (see README.md).')
mp.mp.dps = 128
M, exp, sqrt = mp.mpf, mp.exp, mp.sqrt
base='paper1_intrinsic_probability'
def must(cond, *why):
    if not cond:
        raise AssertionError(' '.join(map(str, why)))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def command(*args):
    p=subprocess.run(args, cwd=P, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    must(not p.returncode and not p.stderr, args, p.stderr)
    shown=('python3',*args[1:]) if args[0]==sys.executable else args
    print('command',shown,'exit',p.returncode,'stderr',repr(p.stderr),'stdout bytes',len(p.stdout),'sha256',hashlib.sha256(p.stdout).hexdigest())
    return p.stdout.decode()
PIN = '9789a1e8d0166702777dd71f98c813bf231aefcb803652e30ce3332e7e654ed7'
# This is the independently reviewed output, not an entry in the input manifest.
REPLAY_SHA256 = 'ee24cc7b4fe5c4ba3d70e562bdb47b139ac94df702371932e2f2dc2a59491fac'
manifest = P/'inputs.sha256'
must(digest(manifest)==PIN, 'manifest SHA-256 mismatch')
pins = {}
for record in manifest.read_text().splitlines():
    hexd, name = record.split('  ')
    must(re.fullmatch('[0-9a-f]{64}',hexd) and name not in pins, record)
    path=Path(name)
    must(not path.is_absolute() and '..' not in path.parts and name==str(path), name)
    pins[name]=hexd
used=set()
def fetch(path):
    name=str(path.relative_to(P)) if isinstance(path,Path) else path
    must(name in pins, 'unlisted input',name)
    f=P/name
    must(f.resolve()==P/name and f.is_file(),'nonregular or redirected input',name)
    data=f.read_bytes()
    must(hashlib.sha256(data).hexdigest()==pins[name],'input hash mismatch',name)
    used.add(name)
    return data
import release
release_hash=digest(release.FILE)
def guard(stage):
    must(digest(release.FILE)==release_hash,'release changed during verification')
    sealed=release.verify()
    print('PASS paired release',stage,len(sealed['files']),'files; manifest SHA256',release_hash)
    must(digest(manifest)==PIN, 'changed manifest')
    for name,want in pins.items():
        must((P/name).resolve()==P/name and digest(P/name)==want,'SHA-256 mismatch',name)
    print('PASS pinned inputs',stage,len(pins),'manifest SHA256',PIN)
tex=(P/(base+'.tex')).read_text()
pdf=P/(base+'.pdf')
log=P/(base+'.log')
body=tex.split(r'\appendix')[0]
def compact(t):
    return re.sub(r'[\s,{}]','',unicodedata.normalize('NFKC',t).replace('−','-'))
rendered=command('pdftotext','-layout',pdf.name,'-')
info=command('pdfinfo',pdf.name)
src=compact(tex)
vis=compact(rendered)
anchors=[]
def both(a,b=None):
    must(compact(a) in src, 'source token',a)
    must(compact(b if b is not None else a) in vis,'rendered token',a,b)
    anchors.append(a)
def rejected(name,check):
    # Do not count missing fixtures, parse exceptions or unrelated I/O failures as red tests.
    try:
        check()
    except AssertionError:
        print('PASS negative control rejected:',name)
        return
    raise AssertionError('false accept: '+name)


def mutate(text,old,new):
    must(text.count(old)==1,'ambiguous mutation site',old)
    return text.replace(old,new)


def publication():
    must(tex.isascii() and tex.splitlines()[0]==r'\ifx\XeTeXversion\undefined\pdfoutput=1\fi','format')
    must(r'\author{Shuang (Yoyo) Wu}' in tex and r'\address{Bank of China}' in tex,'author')
    print('PASS complete normalized statements and displays/tables',release.check_statements(tex))
    # These checks bypass the byte seal: a display or hypothesis must fail on its own.
    mutations=[('omega inequality',r'y_P(x)\le y\le y_C(x)',r'y_P(x)\ge y\le y_C(x)'),
               ('price integer','0&246259661363&85','0&946259661363&85'),
               ('d=6,7 band',r'and $2\le p\le8$. There is exactly',r'and $2\le p\le9$. There is exactly')]
    combined=tex
    for note,old,new in mutations:
        altered=mutate(tex,old,new)
        rejected(note,lambda:release.check_statements(altered))
        combined=mutate(combined,old,new)
    rejected('combined audit mutation',lambda:release.check_statements(combined))
    trio={k:release.read(k) for k in release.TRIO}
    build=release.verify()['build']
    for k in release.TRIO:
        stale={**trio,k:trio[k]+b'\n'}
        rejected('stale paired '+k,lambda:release.check_pair(stale,build))
    warnings=re.findall(r'(?im)^.*(?:\bwarning\s*[:(]|^!|error:|overfull|underfull|missing character|undefined references|badness \d+).*$', log.read_text())
    must(not warnings,warnings)
    pages=int(re.search(r'(?m)^Pages:\s*(\d+)',info)[1])
    must(1<=pages<=70 and rendered.count('\f')==pages, 'pages',pages)
    print('PDF',pages,'pages; warnings=errors=bad boxes=0; SHA256',digest(pdf))
    for text in (tex,rendered,info,command('pdfinfo','-meta',pdf.name),command('pdfinfo','-url',pdf.name)):
        must(not re.search(r'(?i)/Users/|file:/{1,3}|/tmp/|/home/|~/|/private/var/folders/', text),'local path')
    must(not re.search(rb'(?i)/Users/|file://|/tmp/|/home/',pdf.read_bytes()),'embedded local reference')
    markers=['% === '+i+'_'+j+' ===' for j in ('CUSTOM_MACROS','BODY','BIB') for i in ('BEGIN','END')]
    must(all(tex.splitlines().count(k)==1 for k in markers) and sorted(markers,key=tex.index)==markers,'markers')
    for a,b in [(r'\maketitle',markers[2]),(markers[3],r'\begin{thebibliography}{99}'),(r'\begin{thebibliography}{99}',markers[4]),(markers[-1],r'\end{thebibliography}')]:
        must(a+'\n'+b in tex,'adjacency',a)
    custom=tex.split(markers[0])[1].split(markers[1])[0]
    must(all(k.lstrip('\\').startswith('pI') for k in re.findall(r'\\new(?:command|theorem)\{([^}]+)',custom)),'macro collision')
    must(not re.search(r'\\(?:newcommand|def\b|chapter|renewcommand|newtheorem)',tex.split(markers[2])[1]),'body definition')
    must(body.count(r'\section{')==3 and 'ProgramD' not in body and not re.search(r'(?i)\b(?:round\s*\d+|program\s+[A-Z]\b|codex|pillar\s*\d+|wave\s*\d+)|\.lean\b',body),'body scope')
    refs=re.findall(r'\\(label|bibitem|cite|ref|eqref)\b(?:\[[^\]]*\])?\{([^}]+)\}',tex)
    must(len(refs)==len(re.findall(r'\\(?:label|bibitem|cite|ref|eqref)\b',tex)),'unparsed key')
    labels=[k for op,k in refs if op in ('label','bibitem')]
    must(len(labels)==len(set(labels)),'duplicate key')
    for op,keys in refs:
        for key in keys.split(','):
            must(key.startswith('p1:') and key in labels,'invalid key',op,key)
    targets={k for op,ks in refs if op in ('ref','eqref','cite') for k in ks.split(',')}
    must(set(labels)==targets,'unused keys',set(labels)-targets)
    must(not re.search(r'\bL[0-3]\b|ReviewLean|\\pI(?:id|reg)\b|FINITEHASH|Model-specific comparisons',tex),'legacy prose')
    must(re.search(r'\\begin\{pIthm\}[^\n]*\\label\{p1:selector\}',body),'selector theorem')
    must(r'Proposition~\ref{p1:selector}' not in tex,'wrong selector reference')
    for name in ('all15','stability'):
        must(re.search(r'\\begin\{pIprop\}[^\n]*\\label\{p1:'+name+r'\}',body),name)
        must(not re.search(r'Theorem~\\ref\{p1:'+name+r'\}',tex),'wrong theorem reference',name)
    must(PIN in tex and PIN in vis,'rendered manifest')
    for key in ('affine','coupled17','flow','heat','planarshell','obstacle'):
        must('p1:'+key not in tex,'removed section',key)
    must('Conditional single crossing and rounding' in body and
         'the following nineteen requirements' in body and
         'Whether these data give a chart remains open.' in body,'conditional selector')
    for kind,ops in [('label',('ref','eqref')),('bibitem',('cite',))]:
        ds={k for op,k in refs if op==kind}
        us={k for op,ks in refs if op in ops for k in ks.split(',')}
        must(ds==us,'unused or unresolved',kind,ds^us)
        print('PASS',len(ds),kind+'s; 0 unused '+kind+'s')
    print('ZERO_LOCAL_REFS PASS; omnibus 6/6, prefix and resolution:',dict(Counter(a for a,b in refs)))
def lean_code(text):
    # Strip nested block comments, line comments, and strings, preserving line numbers.
    out=[];depth=0;i=0
    while i<len(text):
        if text.startswith('/-',i):
            i+=2;depth+=1
        elif depth and text.startswith('-/',i):
            i+=2;depth-=1
        elif depth:
            if text[i]=='\n':out.append('\n')
            i+=1
        elif text.startswith('--',i):
            j=text.find('\n',i)
            i=j if j>=0 else len(text)
        elif text[i]=='"':
            i+=1
            while i<len(text) and text[i]!='"':
                if text[i]=='\\':i+=1
                i+=1
            i+=1
        else:
            out.append(text[i]);i+=1
    must(depth==0,'unbalanced lean comment')
    return ''.join(out)
def provenance():
    appendix=tex.split(r'\appendix')[1].split('% === END_BODY')[0].replace(r'\_','_')
    anchors={
        'ProgramD_Root':['sample','fixed_x'],
        'ProgramD_Suffix':['five_to_global'],
        'ProgramD_Free':[], 'ProgramD_Frozen':[],
        'ProgramD_FreeScore':['score_root'],
        'ProgramD_FreeRaw':['free_moments'],
        'ProgramD_Selector':['crossing','active_wins','integer_min','real_dimension'],
    }
    must(set(re.findall(r'ProgramD_\w+',appendix))==set(anchors),'scope of formal sources')
    table=appendix.split('The following table lists source stems.')[1].split(r'\end{tabular}')[0]
    must(appendix.count('ProgramD_')==table.count('ProgramD_')==7,'filenames outside table')
    cache={}
    def get(mod):
        if mod in cache: return cache[mod]
        path=H/('suffix' if mod.startswith('Root') else '')/(mod+'.lean')
        code=lean_code(fetch(path).decode())
        must(not re.search(r'\b(?:sorry|sorryAx|admit|axiom|unsafeCast|native_decide)\b',code),'unproved source',mod)
        cache[mod]=code
        for name in re.findall(r'(?m)^\s*(?:public\s+)?import\s+([\w.]+)',code):
            if not name.startswith(('Mathlib','Init','Std','Lean','Batteries','Aesop','Qq')):
                get(name.split('.')[-1])
        return code
    for mod,names in anchors.items():
        code=get(mod)
        for name in names:
            hit=re.search(r'(?m)^theorem (?:\w+\.)?'+name+r'\b',code)
            must(hit and name in appendix,'missing declaration',mod,name)
            print('Lean source',mod,name,'line',code.count('\n',0,hit.start())+1)
    must(all(m in table for m in cache),'unlisted formal module')
    sel=cache['ProgramD_Selector']
    count=len(re.findall(r'(?m)^(?:private )?(?:theorem|lemma)\s+',sel))
    fields=re.findall(r'(?m)^  (\w+) :',sel.split('structure Chart where',1)[1].split('\n\n',1)[0])
    must(count==95 and fields[8:]==('cX cK cL cXp cXm Xzero Xord solve exactPrice minor '
        'intercept right down across mixed tested low high hess').split(),'selector',count,fields)
    print('PASS source audit:',len(cache),'modules including imports; selector',count,
          'theorems, 19 chart hypotheses.')
    # Require actual successful elaboration and an exact ordered query/answer match.
    transcript=fetch(P/'lean_elaboration.txt').decode()
    must(not re.search(r'(?i)\bsorry\b|\b(?:error|warning):',transcript),'kernel diagnostics')
    head,*parts=transcript.split('\nINPUT ')
    must('Lean (version 4.38.0-rc2' in head and "stderr: '' exit 0" in head,'toolchain')
    must(len(parts)==len(cache)==19 and 'PASS kernel 19 modules' in transcript,'import closure')
    seen=set(); audit=Counter()
    for part in parts:
        row,out=part.split('\n',1)
        mod,size,sha=row.split()
        must(mod in cache and mod not in seen,mod)
        seen.add(mod)
        data=fetch(H/('suffix' if mod.startswith('Root') else '')/(mod+'.lean'))
        must(int(size)==len(data) and hashlib.sha256(data).hexdigest()==sha,mod,'input')
        must('lake env lean -s65536 -R ' in out and 'deny file-write*' in out
             and "stderr: '' exit 0" in out and 'sorry' not in out,mod,'kernel')
        names=re.findall(r'^#print axioms (\S+)',data.decode(),re.M)
        answers=re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]",out)
        must(len(answers)==len(names) and f'CHECKED {mod} #print axioms {len(names)}' in out,mod)
        for expected,(got,ax) in zip(names,answers):
            must(got==expected or got.endswith('.'+expected),expected,got)
            audit[ax]+=1
    must(audit=={'propext':6,'propext, Classical.choice, Quot.sound':734},audit)
    print('PASS preserved Lean transcript: 740 axiom queries, 0 sorry/error/warning;',len(seen),'modules',audit,digest(P/'lean_elaboration.txt'))
def price():
    print(command(sys.executable,'-B','price_checks.py'),end='')

LABELS=[0,60,70,75,80,85,88,91,94,97]


def price_classes(rank,source):
    rows=re.findall(r'^row (\d+) (\d+) (\S+) individual early ',rank,re.M)
    assert [(int(a),int(b)) for a,b,_ in rows]==list(zip(LABELS,LABELS[1:]+[100]))
    assert rank.count('\nrow ')==11 and '\nrow -1 100 330741221507/1000000000000 ' in rank
    table=source.split(r'\paragraph{Exact relative prices.}')[1].split(r'\end{array}')[0]
    pairs=re.findall(r'(\d+)&(\d{12})',table)
    assert len(pairs)==10 and sorted(int(m) for m,_ in pairs)==LABELS
    assert {int(m):int(v) for m,v in pairs}=={int(m):F(g)*10**12 for m,_,g in rows}
    pattern=r'^late lower (\S+) [^\n]*\nclass (\d+) early (\S+) \S+ TV (\S+) \S+$'
    prices=re.findall(pattern,rank,re.M)
    assert rank.count('\nclass ')==rank.count('\nlate lower ')==len(prices)==10
    assert [int(m) for _,m,_,_ in prices]==LABELS
    for late,m,early,charge in prices:
        assert F(late)>0 and F(early)+1/F(late)==F(charge),m
    return [F(charge) for _,_,_,charge in prices]


def covers():
    # Inventory includes immutable historical sources, not just active proof inputs.
    copies={}
    for row in fetch(P/'certificates.sha256').decode().splitlines():
        h,name=row.split('  ')
        must(name not in copies and pins[name]==h,name)
        copies[name]=h
        fetch(name)
    inventory={str(f.relative_to(P)) for f in (P/'certificates').rglob('*') if f.is_file()}
    must(set(copies)==inventory and len(inventory)==42,'kit inventory',inventory^set(copies))
    fetch(P/'replay_all_covers.py')
    fetch(P/'price_checks.py')
    must(used==set(pins),'unused inputs',set(pins)-used)
    for v in (397227,1821899,17041,56964,404,930,9468,30788,113017,68594,49510,57578,
              8725,31071,100736,68794,49932,57841,4704432,4718425,2231,4100,503788,506876,
              1912448,1922899,179715,179935,249589,249826,237599,237580,1614962,1614978):
        both(str(v))
    # Only the pure partition and output parsers are needed. Never build or run a cover.
    report=P/'replay_all_covers.txt'
    must(report.resolve()==report and report.is_file(),'missing or redirected replay log')
    data=report.read_bytes()
    must(hashlib.sha256(data).hexdigest()==REPLAY_SHA256,'replay SHA-256 mismatch')
    record=data.decode()
    from cover_contract import HISTORICAL, SEALED, canonical, equal
    must(SEALED==REPLAY_SHA256,'unexpected archive')
    ref=canonical(record,HISTORICAL)
    def matches(t):
        equal(ref,canonical(t,HISTORICAL))
    # Remove a complete tile; independently shift one terminal between two
    # reasons without changing leaves, calls, job count or unresolved count.
    block=re.search(r"(?m)^job \(12, 7, 'cover', 3, 21, 22\) *\n.*\n.*\naccepted leaves 97637 unresolved 0\n",record)
    must(block,'last d=3 slab')
    dropped=mutate(record,block[0],'')
    rejected('dropped tile',lambda:matches(dropped))
    changed=mutate(record,'302462 leaves 91 1 128 52','302462 leaves 91 1 127 53')
    rejected('terminal sign vector, total unchanged',lambda:matches(changed))
    # An altered hash should be rejected even with otherwise well-formed records.
    badmesh=record.replace(ref['meshes'][7],'f'*64)
    rejected('altered mesh',lambda:matches(badmesh))
    shard=re.search(r'(?m)^\$ \./frontier .*\nfrontier .*\n5 calls .*\n',record)
    must(shard,'shard fixture')
    rejected('dropped frontier residue',lambda:matches(mutate(record,shard[0],'')))
    unresolved=record.replace('unresolved 0','unresolved 1',1)
    rejected('unresolved box',lambda:matches(unresolved))
    both('513'); both('12931320')
    print('archived evidence verified: 513 jobs, 12931320 leaves, unresolved 0;',REPLAY_SHA256)
    print('canonical plan, eight meshes, terminal vectors, seven depth-13 partitions:',ref['plan'])
    for k,total in sorted(ref['rounds'].items()):
        print('round/mesh',k,'leaves',total,'unresolved 0')
    print('live predicates completed: not run by this verifier (use replay_all_covers.py --output)')
    rank=command(sys.executable,'-B','certificates/round15_evidence/rank.py')
    layer=F(re.search(r'layer maximum \d+ (\d+/\d+)',rank)[1])
    costs=price_classes(rank,tex)
    print('PASS ten distinct bracket classes with exact price integers',LABELS)
    rejected('missing price class',lambda:price_classes(rank.replace('\nclass 60 ','\nabsent 60 '),tex))
    rejected('duplicate price class',lambda:price_classes(rank.replace('\nclass 60 ','\nclass 70 '),tex))
    rejected('price integer vs recomputed row',
             lambda:price_classes(rank,tex.replace('246259661363','946259661363')))
    for x,b in [(layer,'1.005208'),(max(costs),'7.145055062')]:
        scale=10**len(b.split('.')[1])
        must(math.ceil(x*scale)==F(b)*scale, x,b)
        both(b);both(str(x.numerator));both(str(x.denominator))
        print('Exact outward ceiling',x,b)

def strip_degree(deg):
    """Check the infinite ray, not just the last retained node."""
    iv=mp.iv
    I=iv.mpf
    d,gamma,n=3,F(683,1024),65536
    excess=1+d*gamma-deg
    # l=L=0, y=1: K1' >= 3 a^(1+3 gamma), with a=exp(n).
    ratio=3*iv.exp(I(n*excess.numerator)/excess.denominator)/(2**deg*10**6*(n+6)**3)
    if deg==3:
        assert excess==F(1,1024) and ratio>I(8300000),'invalid witness'
    must(ratio<1,'K1 witness violates strip degree',deg)
    assert deg==4 and 4*F(668,1000)<=deg and 1+3*F(668,1000)<=deg
    # Product-rule ledger (value multiplier, first-partial multiplier).
    def mul(*rows):
        value,diff=1,0
        for c,v in rows:
            value,diff=value*c,diff*c+value*v
        return value,diff
    q,z,J,m=(9,96),(1,12),(6,300),(1,50)
    tail=[mul(q,q,*more) for more in [(),(z,),(),(J,),(J,J),(z,J),(z,J,J)]]
    H=[mul(m,q,f) for f in [(16,2),(25,288)]]
    projection=[mul((65,768),(65,768),*v) for v in [(),(z,),()]]
    assert tail==[(81,1728),(81,2700),(81,1728),(486,34668),(2916,353808),
                  (486,40500),(2916,388800)]
    assert H==[(144,8754),(225,16242)]
    assert projection==[(4225,99840),(4225,150540),(4225,99840)]
    assert max(max(v) for v in tail+H+projection)<10**6
    assert 14**668<6**1000 and F(1024,51)<21
    print('PASS quartic N=7 degree ledger: W 388800, K1 16242, projection R 150540')


def strip_bounds():
    """Exact majorants before periodization. Only the last exponential test needs iv."""
    iv=mp.iv
    iv.dps=100
    I=iv.mpf
    # Establish the bad witness separately so a failed fixture is not a successful red test.
    must(3*iv.exp(I(64))/(8*10**6*(65536+6)**3)>I(8300000),'cubic witness')
    rejected('deg=3 d=3 gamma=683/1024 l=0 y=1 ratio>8300000',lambda:strip_degree(deg=3))
    def moment(i):
        return fact(i)*F(25,4)**(i+1)
    def check(bound,power,n,tol):
        assert 0<bound<10**power
        error=2*10**power/(iv.exp(I(14)*n*iv.pi/5)-1)
        assert error<I(tol)
        print('PASS strip',power,'integral <=',bound,'< 10^'+str(power),
              'N',n,'periodization <',tol)
    # Coefficients in ascending powers of a in the first displayed majorant.
    p=[2048*11+121+22+1,2048+22+2+2,2]
    first=50*sum(x*(moment(i)+moment(i+1)) for i,x in enumerate(p))
    first+=2*sum(x*moment(i) for i,x in enumerate([11,23,13,1]))
    check(first,10,5,'2e-9')
    # Below one: discard exp, use integral of |log a|^j a^(-b).
    # Above one: log a <= a, extend nonnegative polynomial moments down to zero.
    log1=8*(5+1)+sum(comb(3,i)*(5*moment(i)+moment(i+1)) for i in range(4))
    check(10**6*log1,13,6,'3e-9')
    check(10**8*log1,14,6,'4e-9')
    for coeff,k,h,b,power,n,tol in [
        (6,4,6,None,17,7,'3.63e-10'), (10,5,10,F(335,1000),26,10,'2e-12'),
        (13,7,10,F(32,100),33,12,'4e-13')]:
        terms=[0] if b is None else [0,b]
        small=2**k*sum(F(comb(3,j)*h**(3-j)*fact(j))/(1-z)**(j+1)
                         for j in range(4) for z in terms)
        # log a <= 3a^(1/4) (max 4/e); a^(3/4) <= a above one.
        large=len(terms)*(h+3)**3*sum(comb(k,i)*moment(i+1) for i in range(k+1))
        bound=10**coeff*(small+large)
        if n==7:
            strip_degree(deg=k)
            assert bound==F(47385096681984375,8)
            b=iv.exp(-I(361)/7)
            H=6+I(361)/7
            r=iv.exp(-I(1)/7)*(1+1/(7*H))**3
            left=10**6*b*(1+b)**k*H**3/(7*(1-r))
            assert r<I('.874') and left<I('9.11e-12')
            a=iv.exp(I(40)/7)
            assert a>12 and 10**6*16*9**3*a**6<iv.exp(a/2)
            right=iv.exp(-a/2)/(7*(1-iv.exp(-a*(iv.exp(I(1)/7)-1)/2)))
            assert right<I('2.11e-67')
            contour=2*10**17/(iv.exp(I(98)*iv.pi/5)-1)
            assert contour+I('9.11e-12')+I('2.11e-67')<I('3.72e-10')<I('1e-9')
            for v in ('388800','16242','47385096681984375/8','3.72'):
                both(v)
            must(r'10^6(1+a)^4 (6+|\log a|)^3' in tex,'printed degree')
            print('PASS N=7 deg=4: left <9.11e-12 right <2.11e-67 total <3.72e-10 <1e-9')
        check(bound,power,n,tol)
    for d in range(2,6):
        B=(d+10)**(45*(d+10))
        assert 314*iv.log(10)+115*(I(10**400)+iv.log(2)) < I(10**580) < I(B)
        print('PASS extreme axis d',d,'314 log 10 + 115(D_* + log 2) < 10^580 < B_d')
    must(r'314\log 10+115(D_*+\log 2)<10^{580}<B_d' in tex,'strip comparison')

def ratios():
    """Certify the two printed open intervals. Point arithmetic only proposes nodes and C."""
    iv=mp.iv
    iv.dps=180
    I,E,S=iv.mpf,iv.exp,iv.sqrt
    n=64
    def leg(x):
        u,v=I(1),x
        for k in range(2,n+1):
            u,v=v,((2*k-1)*x*v-(k-1)*u)/k
        return u,v
    # Enclose all 64 roots in disjoint rational brackets and recompute the weights.
    rule=[]
    den=10**100
    proposed,_=mp.gauss_quadrature(n,'legendre')
    for z in proposed:
        i=int(z*den)
        x=I([i-2,i+2])/den
        assert -1<x<1 and (not rule or rule[-1][0]<x)
        assert leg(x.a)[1]*leg(x.b)[1]<0
        u,v=leg(x)
        dp=n*(u-x*v)/(1-x*x)
        w=2/((1-x*x)*dp*dp)
        assert 0<w<1
        rule.append((x,w))
    assert len(rule)==n and 2 in sum(w for x,w in rule)
    # Positive quadrature weights and exactness through 127 give twice
    # the integrated uniform Taylor error. Disc radius = 4 half-widths.
    assert F(2*720*10**9*4,3*4**128)<F(1,10**63)
    b=I('0.28')
    assert 4*E(-720*b)*(720**2/b+1440/b**2+2/b**3)<I('1e-75')
    err=I(['-1e-62','1e-62'])
    def integrate(fn,edges):
        total=None
        for l,r in zip(edges,edges[1:]):
            assert l<r
            mid=(l+r)/2
            half=(r-l)/2
            for x,w in rule:
                vals=fn(mid+half*x)
                if total is None: total=[I(0)]*len(vals)
                for j,v in enumerate(vals): total[j]+=half*w*v
        return [v+err for v in total]
    def tail(L,h,a,m):
        # s=(v+sqrt(v^2-1))/2 with v=t-a. C=-m throughout the box.
        q=S(m)
        v=L-a
        assert v>1 and I('.70')<q<I('.72') and 0<h<1 and 1<a<3
        z=(v+S(v*v-1))/2
        assert I('.8')<z<5
        def f(s):
            w=1/(4*s)
            val=(s+w)*(1-w/s)*E(h-1-a-(1-q)*s-(1+q)*w)
            return val,val*(s-w)/(2*q)
        edges=[z]
        while edges[-1]*5/4<720: edges.append(edges[-1]*5/4)
        edges.append(I(720))
        assert all(r<=5*l/4 or (r-l)*4<l*I('1.01') for l,r in zip(edges,edges[1:]))
        value,dm=integrate(f,edges)
        jump=f(z)[0]*z/S(v*v-1)
        return value,-jump,value,-value+jump,dm
    def critical(args):
        c,L,h,a,m=args
        assert 0<c<I('.03') and 6<L<7
        def prefix(t):
            e=E(t)
            r=1+c*(e-1)
            g=1+iv.log(r)-h
            v=t-a
            D=g*g-m*(v*v-1)
            return D,2*g*(e-1)/r,-2*g,2*m*v,1-v*v
        def integrands(t):
            row=prefix(t)
            u=E(-t)
            return [x*u for x in row]+list(row)
        ints=integrate(integrands,[L*j/16 for j in range(17)])
        D,dc,dh,da,dm=prefix(L)
        e=E(-L)
        rows=[[D,dc,2*(1+iv.log(1+c*(E(L)-1))-h)*c/(c+(1-c)*e)-2*m*(L-a),dh,da,dm]]
        for j,f in [(0,e),(5,I(1))]:
            rows.append([ints[j],ints[j+1],f*D,*ints[j+2:j+5]])
        A=1-a-(L+1-a)*e
        B=L*(L/2-a)
        t,tL,th,ta,tm=tail(L,h,a,m)
        rows.append([(1-c)*A+c*B+t,B-A,((1-c)*e+c)*(L-a)+tL,
                     th,(1-c)*(e-1)-c*L+ta,tm])
        rows.append([m*(a*a-1)-h*h-1,I(0),I(0),-2*h,2*m*a,a*a-1])
        return rows
    centers=['.02153009541631200231230130929084588502126300343590',
             '6.50196276409782099643971632003901011347533368441273',
             '.51336498819434089511318469800998210327474162911695',
             '1.87033929713336480128531594565274043398265469441729',
             '.50578786599426696875230104830058503272142234727933']
    free_center='3.09747704116337125407896378017822222562790799711083'
    for s in centers+[free_center]: both(s)
    r=I('1e-46')
    box=[I(s)+I([-1,1])*r for s in centers]
    point=critical(list(map(I,centers)))
    wide=critical(box)
    # Decimal preconditioner, not an assumption about the inverse.
    inv=mp.inverse(mp.matrix([[M(x.mid) for x in row[1:]] for row in point]))
    C=[[I(mp.nstr(inv[i,j],80)) for j in range(5)] for i in range(5)]
    for i in range(5):
        correction=abs(sum(C[i][k]*point[k][0] for k in range(5)))
        defect=[abs(int(i==j)-sum(C[i][k]*wide[k][j+1] for k in range(5))) for j in range(5)]
        assert correction<I('1e-48') and all(x<I('1e-34') for x in defect)
        assert sum(defect)<1 and correction+r*sum(defect)<r
        print('critical row',i+1,'correction < 1e-48; defect entries < 1e-34; interior PASS')
    c,L,h,a,m=box
    assert c/((1-c)*E(-L)+c)>I('.93') and S(m)*(L-a)/S((L-a)**2-1)<I('.74')
    assert I('.81')<S(m)*a-h<I('.83') and h<I('.514')
    def free(L):
        u=(L-2+(L+2)*E(-L))/(L-1+E(-L))
        a=(L+u)/2
        m=2/(a*a-1+S((a*a-1)**2-L*L*u*u))
        h=m*L*u/2
        assert h<I('.482') and 0<S(m)*a-h<I('.90')
        assert 2*I('.482')*(E(I('.90'))-1-I('.90'))<I('.90')**2
        return a,h,m
    def mean(L):
        a,h,m=free(L)
        return 1-a-(L+1-a)*E(-L)+tail(L,h,a,m)[0]
    t=I(free_center)
    left,right=mean(t-r),mean(t+r)
    assert left>0 and right<0
    print('free mean endpoint signs +,-',left,right)
    mf=free(t+I([-1,1])*r)[2]
    for name,x,s in [('c',m,'.5057878659942669687523010483005850327214223'),
                     ('f',mf,'.5020338135803268394142461038579301730696144')]:
        both(s)
        assert len(s)==44 and 0<x-I(s)<I('1e-43')
        print('PASS mpmath.iv p1:ratios m_'+name,'strict 43 digits; offset in',x-I(s))

def gauss():
    # Newton iteration for roots of P_n. Work in base-10 precision 128 throughout.
    n=132
    roots=[]
    for i in range(1,n//2+1):
        x=mp.cos(mp.pi*(4*i-1)/(4*n+2))
        for _ in range(12):
            u,v=M(1),x
            for j in range(2,n+1):u,v=v,((2*j-1)*x*v-(j-1)*u)/j
            dp=n*(u-x*v)/(1-x*x)
            if abs(v/dp)<M('1e-125'):break
            x-=v/dp
        must(abs(v/dp)<M('1e-122'),'node')
        w=1/((1-x*x)*dp*dp)
        roots.extend([((1-x)/2,w),((1+x)/2,w)])
    must(abs(sum(w*x**230 for x,w in roots)-M(1)/231)<M('1e-120'),'quadrature moment')
    return roots

def integrate(nodes,edges):
    return [(a+(b-a)*x,(b-a)*w) for a,b in zip(edges,edges[1:]) for x,w in nodes]

def heavy(nodes):
    # Direct quadrature in physical time: no recurrence, lookup of slope, or tabulated inverse.
    prefix=integrate(nodes,[M(i)/4 for i in range(5)])
    tail=integrate(nodes,[0,M('.25'),M('.75'),2,5,12,30,75,180,450,1100,2000])
    def equations(b):
        lam=1/b
        def rows(c,L,h,a,m):
            C=1+h*h-m*a*a
            jL=mp.log(1+c*mp.expm1(lam*L)/lam)
            f1=(1+jL-h)**2-C-m*(L-a)**2
            f2=f3=f4=f5=0
            for x,w in prefix:
                t=L*x
                r=1+c*mp.expm1(lam*t)/lam
                f=(1+mp.log(r)-h)**2-C-m*(t-a)**2
                u=L*w*exp(-t)
                f2+=u*f
                f3+=L*w*exp(-(1-lam)*t)*f
                f4+=u*r*(t-a)
                f5+=u*r*((t-a)**2-M('9.817'))
            for x,w in tail:
                t=L+x
                u=w*exp(h-1+sqrt(C+m*(t-a)**2)-t)
                f4+=u*(t-a)
                f5+=u*((t-a)**2-M('9.817'))
            return mp.matrix([f1,f2,f3,f4,f5])
        return rows
    def solve(func,init):
        # Reuse a complex-step Jacobian at the starting point.
        x=mp.matrix(list(map(M,init)))
        e=M('1e-60')
        n=len(x)
        J=mp.matrix(n,n)
        for j in range(n):
            y=x.copy();y[j]+=mp.j*e
            J[:,j]=func(*y).apply(mp.im)/e
        for i in range(16):
            r=func(*x)
            if mp.norm(r,mp.inf)<M('1e-109'):break
            x-=mp.lu_solve(J,r)
        must(mp.norm(r,mp.inf)<M('1e-109'), 'real integral residual',mp.norm(r,mp.inf))
        print('Direct five-row residual',mp.nstr(mp.norm(r,mp.inf),8),'after',i,'corrections')
        return x
    c,L,h,a,m=solve(equations(M(23)/20),['.03939721182139679','9.30388000762855849','.67888915163715','2.07759337304485','.56112805596403153'])
    y=1+h*h+m*(M('9.817')-a*a)
    z=sqrt(m)*a-h
    k=(z*z-2*h*(exp(z)-1-z))/mp.expm1(z/2)**2
    must(M('.1779170308136365694245240196787')<k<M('.1779170308136365694245240196788'),'gap')
    for t in ['17791703/10^8','.1779170308136365694245240196787','8817/1000']:
        both(t,t.replace('^',''))
    print('Heavy y',mp.nstr(y,109),'kappa',mp.nstr(k,109))
    def trunc(x,n):
        val=str(int(mp.floor(x*10**n))).zfill(n+1)
        return val[:-n]+'.'+val[-n:]
    both(trunc(y,43))
    for v in [c,L,m]:both(trunc(v,17))

def other():
    # d=7 sign obstruction via upper incomplete gamma integrals for the tail.
    def deficit(l):
        y=M(1)/4;g=M(5)/16;k=7*g;L=l**(1/g)
        def moment(j):
            return (mp.gammainc(1+k+j,0,L)/l**7 +
                    sum(comb(7,i)*(1-l*y)**(7-i)*y**i*mp.gammainc(1+i*g+j,L,mp.inf) for i in range(8)))
        a,b,c=map(moment,range(3))
        return (1+k-(c/a-(b/a)**2))/k
    x=M(11)/16;v=deficit(x);gain=deficit(x+M('1e-4'))-v
    must(v>M('.718') and gain>M('2.59e-7'),'d7')
    both('2.59');both('.718')
    print('d=7 signed projection counterexample',mp.nstr(gain,103))

def report():
    guard('start')
    print('Source SHA256',digest(P/(base+'.tex')))
    print('Python',sys.version.split()[0],'mpmath',mp.__version__,'decimal digits',mp.mp.dps)
    publication()
    print('PASS publication gates')
    provenance()
    price()
    strip_bounds()
    ratios()
    heavy(gauss())
    other()
    covers()
    print('PASS source/PDF anchors:',len(anchors),flush=True)
    guard('end')
    print('PASS pinned sign-cover evidence; no global variational chart or full formalization claimed.')
    print('PASS')
    return 0

if __name__=='__main__':
    raise SystemExit(report())

