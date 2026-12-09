"""Grover adaptive MaxCut research implementation, exported from Notebook 06."""

import numpy as np

from dataclasses import dataclass

from itertools import combinations

from collections import Counter

from math import asin, sin, sqrt, ceil, comb

from functools import lru_cache

MAX_ENUM_STATES=1<<20

MAX_JOINT_STATES=1<<20

MAX_WEIGHT=int(np.iinfo(np.int64).max)

def integer_scalar(x,name):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer)):
        raise TypeError(f'{name} must be an integer.')
    return int(x)

def reduction_flag(x):
    if not isinstance(x,(bool,np.bool_)):
        raise TypeError('Reduction flag must be Boolean.')
    return bool(x)

@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple  # Canonical triples (i, j, weight), i < j.

    def __post_init__(self):
        n=integer_scalar(self.n,'Vertex count')
        if not 1<=n<=62:
            raise ValueError('Number of vertices must be from 1 to 62.')
        if not isinstance(self.edges,tuple):
            raise TypeError('Edges must be a tuple of triples.')
        seen=set(); canonical=[]
        for edge in self.edges:
            if not isinstance(edge,(tuple,list)) or len(edge)!=3:
                raise TypeError('Expected edge triples.')
            i,j,w=(integer_scalar(v,'Edge entry') for v in edge)
            if not 0<=i<j<n or w<0 or (i,j) in seen:
                raise ValueError('Invalid or repeated undirected edge.')
            seen.add((i,j)); canonical.append((i,j,w))
        if sum(w for _,_,w in canonical)>MAX_WEIGHT:
            raise ValueError('Total weight exceeds signed 64 bit table range.')
        object.__setattr__(self,'n',n)
        object.__setattr__(self,'edges',tuple(sorted(canonical)))

    @property
    def W(self):
        return sum(int(w) for _, _, w in self.edges)

    @property
    def m(self):
        return len(self.edges)

    def matrices(self):
        A = np.zeros((self.n, self.n), dtype=object)  # exact Python integer arithmetic
        for i, j, w in self.edges:
            A[i,j] = A[j,i] = w
        D = np.diag(A.sum(axis=1))
        return A, D, D-A

def unweighted_graph(n, edges):
    return Graph(n, tuple((min(i,j), max(i,j), 1) for i,j in edges))

def space_size(graph, reduced=True):
    return 1 << (graph.n - int(reduction_flag(reduced)))

def enumeration_size(graph,reduced=True):
    N=space_size(graph,reduced)
    if N>MAX_ENUM_STATES:
        raise ValueError("Exhaustive enumeration exceeds configured limit.")
    return N

def decode(index, graph, reduced=True):
    reduced=reduction_flag(reduced)
    index=integer_scalar(index,"Index")
    if not 0 <= index < space_size(graph, reduced):
        raise ValueError('Index outside search domain.')
    full_index = int(index) << int(reduced)
    return np.array([(full_index >> i) & 1 for i in range(graph.n)], dtype=np.int64)

def encode(x, graph, reduced=True):
    reduced=reduction_flag(reduced)
    x = np.asarray(x)
    if x.shape != (graph.n,) or not np.all((x == 0) | (x == 1)):
        raise ValueError('Expected a binary assignment.')
    if reduced and x[0] != 0:
        raise ValueError('Reduced domain requires x[0] == 0.')
    return sum(int(b) << i for i,b in enumerate(x)) >> int(reduced)

def cut_value(graph, x):
    x = np.asarray(x)
    if x.shape != (graph.n,) or not np.all((x == 0) | (x == 1)):
        raise ValueError('Expected a binary assignment.')
    return sum(int(w) for i,j,w in graph.edges if x[i] != x[j])

def objective_table(graph, reduced=True):
    # The simulation data and reference spectrum; not the search controller.
    a = np.arange(enumeration_size(graph, reduced), dtype=np.int64) << int(reduced)
    values = np.zeros(a.size, dtype=np.int64)
    for i,j,w in graph.edges:
        values += w * (((a >> i) ^ (a >> j)) & 1)
    return values

def path_graph(n):
    return unweighted_graph(n, ((i,i+1) for i in range(n-1)))

def cycle_graph(n):
    if n < 3:
        raise ValueError('A simple cycle requires at least three vertices.')
    return unweighted_graph(n, list((i,i+1) for i in range(n-1)) + [(0,n-1)])

def complete_graph(n):
    return unweighted_graph(n, combinations(range(n),2))

def complete_bipartite(a,b):
    if a < 1 or b < 1:
        raise ValueError('Both vertex classes must be nonempty.')
    return unweighted_graph(a+b, ((i,j) for i in range(a) for j in range(a,a+b)))

def random_graph(n,p,rng):
    if not 0 <= p <= 1:
        raise ValueError('Edge probability must lie in [0,1].')
    return unweighted_graph(n, ((i,j) for i,j in combinations(range(n),2) if rng.random() < p))

def positive_support(graph):
    adj=[set() for _ in range(graph.n)]
    for i,j,w in graph.edges:
        if w>0: adj[i].add(j); adj[j].add(i)
    unseen=set(range(graph.n)); color={}; components=[]; bipartite=True
    while unseen:
        root=min(unseen); unseen.remove(root); stack=[root]; color[root]=0; comp=[]
        while stack:
            i=stack.pop(); comp.append(i)
            for j in adj[i]:
                if j not in color:
                    color[j]=1-color[i]; unseen.remove(j); stack.append(j)
                elif color[j]==color[i]: bipartite=False
        components.append(tuple(sorted(comp)))
    return tuple(components),bipartite,sum(not a for a in adj)

@dataclass(frozen=True)
class ClassicalResult:
    index: int
    value: int
    queries: int
    multiplicity: int

def exhaustive_maxcut(graph, reduced=True):
    best_index, best_value, multiplicity, queries = 0, -1, 0, 0
    for a in range(enumeration_size(graph, reduced)):
        c = cut_value(graph, decode(a, graph, reduced))
        queries += 1
        if c > best_value:
            best_index, best_value, multiplicity = a, c, 1
        elif c == best_value:
            multiplicity += 1
    return ClassicalResult(best_index, best_value, queries, multiplicity)

def grover_probability(N,t,j):
    if t==0: return 0.
    if t==N: return 1.
    return sin((2*j+1)*asin(sqrt(t/N)))**2

class EdgeValueRegister:
    def __init__(self,graph,reduced=True):
        self.N=enumeration_size(graph,reduced)
        self.R=1<<max(1,graph.W.bit_length())
        if self.N*self.R>MAX_JOINT_STATES:
            raise ValueError('Joint register exceeds allocation limit.')
        self._indices=np.arange(self.N,dtype=np.int64)<<int(reduced)
        self._z=np.arange(self.R,dtype=np.int64)[None,:]
        self._edges=graph.edges

    def _shift(self,joint,edge,inverse=False):
        u,v,w=edge
        delta=w*(((self._indices>>u)^(self._indices>>v))&1)
        gather=(self._z+delta[:,None] if inverse else self._z-delta[:,None])%self.R
        return np.take_along_axis(joint,gather,axis=1)

    def _checked_joint(self,joint):
        joint=np.asarray(joint)
        if joint.shape!=(self.N,self.R):
            raise ValueError(f'Joint state must have shape {(self.N,self.R)}.')
        return joint

    def compute(self,joint):
        joint=self._checked_joint(joint)
        for edge in self._edges: joint=self._shift(joint,edge)
        return joint

    def uncompute(self,joint):
        joint=self._checked_joint(joint)
        for edge in reversed(self._edges): joint=self._shift(joint,edge,True)
        return joint

    def marked_joint(self,psi,tau):
        psi=np.asarray(psi,dtype=complex)
        if psi.shape!=(self.N,): raise ValueError('Invalid search state shape.')
        joint=np.zeros((self.N,self.R),dtype=complex); joint[:,0]=psi
        tau=integer_scalar(tau,'Threshold')
        signs=(-1 if tau<0 else 1 if tau>=self.R-1 else np.where(self._z>tau,-1,1))
        return self.uncompute(self.compute(joint)*signs)

    def phase(self,psi,tau):
        return self.marked_joint(psi,tau)[:,0]

class MaxCutThresholdOracle:
    def __init__(self,graph,reduced,tau,backend,table,register):
        self.N=space_size(graph,reduced)
        self._graph,self._reduced,self._tau,self._backend=graph,reduced,tau,backend
        self._register=register
        self.phase_calls=self.verification_calls=0
        self._last_verified=None
        if backend!='reversible':
            self._mask=(np.ones(table.shape,dtype=bool) if tau<0 else
                        np.zeros(table.shape,dtype=bool) if tau>=MAX_WEIGHT else table>tau)
            self._signs=np.where(self._mask,-1,1)
            if backend=='probability':
                self._marked=np.flatnonzero(self._mask)
                self._unmarked=np.flatnonzero(~self._mask)

    def verify(self,x):
        value=cut_value(self._graph,decode(x,self._graph,self._reduced))
        self.verification_calls+=1
        hit=value>self._tau
        self._last_verified=(int(x),value) if hit else None
        return hit

    def verified_value(self,x):
        if self._last_verified is None or self._last_verified[0]!=x:
            raise ValueError('No matching verified improvement.')
        return self._last_verified[1]

    def statevector(self,j):
        j=integer_scalar(j,'Iteration count')
        if j<0: raise ValueError('Negative iteration count.')
        if self._backend=='probability': raise ValueError('State vector backend required.')
        psi=np.full(self.N,1/sqrt(self.N),dtype=complex)
        for _ in range(j):
            if self._backend=='reversible': psi=self._register.phase(psi,self._tau)
            else: psi*=self._signs
            self.phase_calls+=1
            psi=2*psi.mean()-psi
        return psi

    def sample_grover(self,j,rng):
        j=integer_scalar(j,'Iteration count')
        if j<0: raise ValueError('Negative iteration count.')
        if self._backend!='probability':
            p=abs(self.statevector(j))**2
            return int(rng.choice(self.N,p=p/p.sum()))
        self.phase_calls+=j
        t=len(self._marked)
        if t==0: group=self._unmarked
        elif t==self.N: group=self._marked
        else: group=self._marked if rng.random()<grover_probability(self.N,t,j) else self._unmarked
        return int(rng.choice(group))

class MaxCutProblem:
    def __init__(self,graph,backend='probability',reduced=True):
        if backend not in ('reversible','statevector','probability'): raise ValueError('Unknown backend.')
        self.N=enumeration_size(graph,reduced)
        self._graph,self._backend,self._reduced=graph,backend,reduced
        self._register=EdgeValueRegister(graph,reduced) if backend=='reversible' else None
        self._table=None if backend=='reversible' else objective_table(graph,reduced)

    def initial_value(self,x):
        return cut_value(self._graph,decode(x,self._graph,self._reduced))

    def threshold_oracle(self,tau):
        tau=integer_scalar(tau,'Threshold')
        return MaxCutThresholdOracle(self._graph,self._reduced,tau,self._backend,self._table,self._register)

@dataclass
class SearchResult:
    index: int | None
    status: str
    phase_calls: int
    verification_calls: int
    rounds: int
    trace: list

    @property
    def total_queries(self):
        return self.phase_calls + self.verification_calls

    @property
    def lookup_equivalent(self):
        return 2*self.phase_calls + self.verification_calls

def bbht_search(oracle, budget, rng, growth=6/5, dense_safeguard=True, keep_trace=False, phase_weight=1):
    """Randomized search using only the public oracle interface.

    budget=None denotes unrestricted search; finite expected termination then
    requires a nonempty marked set. A finite budget is measured in the
    chosen query model, including verification.
    """
    if budget is not None:
        budget=integer_scalar(budget,'Budget')
        if budget<0: raise ValueError('Budget must be nonnegative.')
    if not 1 < growth < 4/3:
        raise ValueError('Growth factor must lie in (1, 4/3).')
    phase_weight=integer_scalar(phase_weight,'Phase weight')
    if phase_weight not in (1, 2):
        raise ValueError('Phase weight must be one or two.')
    N = oracle.N
    m = 1.0
    start_phase = oracle.phase_calls
    start_verify = oracle.verification_calls
    rounds = 0
    trace = []

    def used():
        return phase_weight*(oracle.phase_calls-start_phase) + oracle.verification_calls-start_verify

    def remaining():
        return None if budget is None else budget-used()

    def result(x=None):
        return SearchResult(x, 'found' if x is not None else 'budget_exhausted',
                            oracle.phase_calls-start_phase, oracle.verification_calls-start_verify,
                            rounds, trace)

    def check(x, method, j, window=None):
        hit = oracle.verify(x)
        if keep_trace:
            trace.append(dict(round=rounds, m=m, window=window, method=method, j=j,
                              candidate=x, hit=hit, queries=used()))
        return hit

    while budget is None or remaining() > 0:
        rounds += 1
        if dense_safeguard:
            x = int(rng.integers(N))
            if check(x, 'uniform', 0):
                return result(x)
            if remaining() == 0:
                return result()
        M = ceil(m)
        if budget is not None:
            M = min(M, 1 + (remaining()-1)//phase_weight)
        j = int(rng.integers(M))
        x = oracle.sample_grover(j,rng)
        if check(x, 'grover', j, M):
            return result(x)
        m = min(growth*m,sqrt(N))
    return result()

@dataclass(frozen=True)
class Incumbent:
    index:int
    value:int
    phase_calls:int
    verification_calls:int
    @property
    def logical_queries(self): return 1+self.phase_calls+self.verification_calls
    @property
    def value_queries(self): return 1+2*self.phase_calls+self.verification_calls

@dataclass(frozen=True)
class MaxCutResult:
    index:int
    value:int
    phase_calls:int
    verification_calls:int
    history:tuple
    searches:tuple
    @property
    def total_queries(self): return 1+self.phase_calls+self.verification_calls
    @property
    def value_queries(self): return 1+2*self.phase_calls+self.verification_calls
    def cost(self,a): return 1+a*self.phase_calls+self.verification_calls

def adaptive_maxcut(problem,budget,rng,phase_weight=1,keep_trace=False):
    budget=integer_scalar(budget,'Budget')
    phase_weight=integer_scalar(phase_weight,'Phase weight')
    if budget<1 or phase_weight not in (1,2): raise ValueError('Invalid budget or phase weight.')
    y=int(rng.integers(problem.N)); tau=problem.initial_value(y)
    phase=verify=0; history=[Incumbent(y,tau,0,0)]; searches=[]
    while problem.N>1 and 1+phase_weight*phase+verify<budget:
        remaining=budget-(1+phase_weight*phase+verify)
        oracle=problem.threshold_oracle(tau)
        r=bbht_search(oracle,remaining,rng,growth=6/5,dense_safeguard=False,
                      keep_trace=keep_trace,phase_weight=phase_weight)
        phase+=r.phase_calls; verify+=r.verification_calls
        if keep_trace: searches.append(r)
        if r.index is None: break
        value=oracle.verified_value(r.index)
        if value<=tau: raise RuntimeError('Invalid improvement.')
        y,tau=r.index,value
        history.append(Incumbent(y,tau,phase,verify))
    return MaxCutResult(y,tau,phase,verify,tuple(history),tuple(searches))

def first_arrival(result,optimum):
    return next((h for h in result.history if h.value==optimum),None)

def sufficient_budget(N, phase_weight=1):
    N=integer_scalar(N,'Search dimension')
    if N<1 or N & (N-1): raise ValueError('Expected a positive power of two.')
    phase_weight=integer_scalar(phase_weight,'Phase weight')
    if phase_weight not in (1, 2):
        raise ValueError('Phase weight must be one or two.')
    if N == 1:
        return 1
    C = 1+30*sqrt(N)
    W = ceil(sqrt(N))
    return ceil(2*(phase_weight*C-(phase_weight-1))) + phase_weight*(W-1)+1

MAX_DP_ELEMENTS=8_000_000

def reference_dimension(N):
    N=integer_scalar(N,'Search dimension')
    if N<1 or N & (N-1) or N>MAX_ENUM_STATES:
        raise ValueError('Expected a positive power of two within the enumeration limit.')
    return N

def validated_groups(group_sizes):
    d=tuple(integer_scalar(x,'Group multiplicity') for x in group_sizes)
    if not d or any(x<=0 for x in d):
        raise ValueError('Expected nonempty positive integer multiplicities.')
    N=reference_dimension(sum(d))
    return np.asarray(d,dtype=np.int64),N

def search_windows(N):
    """Integer admissible counts from the real window schedule, through the cap."""
    N=reference_dimension(N)
    m=1.0; out=[ceil(m)]
    while m<sqrt(N):
        m=min(1.2*m,sqrt(N)); out.append(ceil(m))
    return tuple(out)

def expected_search_counts(N):
    """Read only expected phase and verification calls for t=1,...,N."""
    return _expected_search_counts(reference_dimension(N))

@lru_cache(maxsize=8)
def _expected_search_counts(N):
    t=np.arange(1,N+1,dtype=float)
    theta=np.arcsin(np.sqrt(t/N)); windows=search_windows(N)
    def average(M):
        p=np.ones(N)
        p[:-1]=.5-np.sin(4*M*theta[:-1])/(4*M*np.sin(2*theta[:-1]))
        return p
    W=windows[-1]; p=average(W)
    phase=(W-1)/(2*p); verify=1/p
    for M in reversed(windows[:-1]):
        fail=1-average(M)
        phase=(M-1)/2+fail*phase
        verify=1+fail*verify
    # Immutable bytes backing prevents re-enabling WRITEABLE on a cached array.
    return tuple(np.frombuffer(x.tobytes(),dtype=x.dtype) for x in (phase,verify))

def expected_hitting_counts(group_sizes):
    d,N=validated_groups(group_sizes); b=np.cumsum(d)
    phase,verify=expected_search_counts(N)
    weights=d[1:]/b[1:]; indices=b[:-1]-1
    p=np.dot(weights,phase[indices]); v=np.dot(weights,verify[indices])
    return dict(phase=p,verify=v,mean=1+p+v,value=1+2*p+v)

def bounded_success_curve(group_sizes,L,phase_weight=1):
    """Return p(1),...,p(L) for the clipped window controller in one DP pass."""
    d,N=validated_groups(group_sizes); b=np.cumsum(d)
    L=integer_scalar(L,'Budget'); phase_weight=integer_scalar(phase_weight,'Phase weight')
    if L<1 or phase_weight not in (1,2): raise ValueError('Invalid budget or query model.')
    windows=np.asarray(search_windows(N),dtype=int); k=len(d); ns=len(windows)
    W=int(windows[-1]); n_j=min(W,1+(L-1)//phase_weight)
    # Guard the persistent DP and largest temporary contribution array.
    if L*k*ns+n_j*k*ns>MAX_DP_ELEMENTS:
        raise ValueError('Finite budget reference exceeds allocation limit.')
    if k==1: return np.ones(L)
    S=np.zeros((L,k,ns)); S[:,0,:]=1
    theta=np.arcsin(np.sqrt(b[:-1]/N))
    probs=np.sin((2*np.arange(n_j)[:,None]+1)*theta[None,:])**2
    nxt=np.minimum(np.arange(ns)+1,ns-1)
    # Vectorize across the admissible j and search rounds for each remaining budget.
    for B in range(1,L):
        count=min(W,1+(B-1)//phase_weight)
        j=np.arange(count); rem=B-phase_weight*j-1
        p=probs[:count]
        improve=np.cumsum(d*S[rem,:,0],axis=1)[:,:-1]/b[:-1]
        failure=S[rem,1:,:][:,:,nxt]
        contributions=(1-p[:,:,None])*failure+(p*improve)[:,:,None]
        cumulative=np.cumsum(contributions,axis=0)
        effective=np.minimum(windows,count)
        S[B,1:,:]=cumulative[effective-1,:,np.arange(ns)].T/effective
    return np.clip(S[:,:,0]@(d/N),0.,1.)

def exact_bounded_success(group_sizes,L,phase_weight=1):
    return float(bounded_success_curve(group_sizes,L,phase_weight)[-1])

def classical_success(N,d,B):
    if B<0 or not 1<=d<=N: raise ValueError('Invalid budget or multiplicity.')
    return 1. if B>N-d else 1-comb(N-d,B)/comb(N,B)

def objective_groups(g):
    h=Counter(map(int,objective_table(g)))
    return tuple(h[c] for c in sorted(h,reverse=True))

def wilson(k,n,z=1.959963984540054):
    p=k/n; den=1+z*z/n; center=(p+z*z/(2*n))/den
    half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,center-half),min(1.,center+half)

def diagnostic_first_arrival(problem,optimum,rng,details=False):
    y=int(rng.integers(problem.N)); tau=problem.initial_value(y); phase=verify=updates=0
    while tau<optimum:
        oracle=problem.threshold_oracle(tau)
        r=bbht_search(oracle,None,rng,growth=6/5,dense_safeguard=False)
        phase+=r.phase_calls; verify+=r.verification_calls; updates+=1
        y=r.index; tau=oracle.verified_value(y)
    assert tau==optimum
    logical=1+phase+verify; value=1+2*phase+verify
    if details:
        return dict(index=y,cut=tau,phase_calls=phase,verification_calls=verify,
                    updates=updates,logical_queries=logical,value_queries=value)
    return logical,value

def trial_seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1,dtype=np.uint64)[0])


def first_attaining(curve,target):
    if not 0<target<=1: raise ValueError('Reliability target must lie in (0,1].')
    hits=np.flatnonzero(np.asarray(curve)>=target)
    return int(hits[0]+1) if hits.size else None


def classical_target_budget(N,d,target):
    # The classical success probability is monotone, so binary search is valid here.
    lo,hi=1,N
    while lo<hi:
        mid=(lo+hi)//2
        if classical_success(N,d,mid)>=target: hi=mid
        else: lo=mid+1
    return lo
