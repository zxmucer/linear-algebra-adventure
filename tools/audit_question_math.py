"""制作时数学核对：分数消元独立复算，不调用模板里的答案公式。

不会实例化Game或访问玩家存档；audit只含条件/矩阵，不含期望答案。
文字条件与定理适用性仍需人工审阅，不能用数值校验替代。
"""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from game import question as Q


def rref(A):
    A=[[F(x) for x in row] for row in A]
    if not A: return A,0
    pivot=0
    for j in range(len(A[0])):
        found=next((i for i in range(pivot,len(A)) if A[i][j]),None)
        if found is None: continue
        A[pivot],A[found]=A[found],A[pivot]
        v=A[pivot][j]; A[pivot]=[x/v for x in A[pivot]]
        for i in range(len(A)):
            if i!=pivot:
                v=A[i][j]; A[i]=[x-v*y for x,y in zip(A[i],A[pivot])]
        pivot+=1
        if pivot==len(A): break
    return A,pivot


def rank(A):
    return rref(A)[1]


def determinant(A):
    A=[[F(x) for x in row] for row in A]; result=F(1)
    for j in range(len(A)):
        found=next((i for i in range(j,len(A)) if A[i][j]),None)
        if found is None: return F(0)
        if found!=j: A[j],A[found]=A[found],A[j]; result=-result
        pivot=A[j][j]; result*=pivot
        for i in range(j+1,len(A)):
            scale=A[i][j]/pivot
            A[i]=[x-scale*y for x,y in zip(A[i],A[j])]
    return result


def array(A):
    return np.asarray(A,dtype=object)


def inverse(A):
    order=len(A); I=np.eye(order,dtype=int).tolist()
    R,r=rref([list(row)+identity for row,identity in zip(A,I)])
    if rank(A)!=order: raise ValueError('singular')
    return array([row[order:] for row in R])


def solution_count(A,b):
    r=rank(A); augmented=rank([list(row)+[value] for row,value in zip(A,b)])
    return '无解' if augmented>r else '唯一解' if r==len(A[0]) else '无穷多解'


def signs(A):
    eigen=np.linalg.eigvalsh(np.asarray(A,dtype=float))
    return sum(eigen>1e-8),sum(eigen<-1e-8),sum(np.abs(eigen)<=1e-8)


def shifted_degree(A,lam):
    M=array(A)-lam*np.eye(len(A),dtype=int)
    for k in range(1,len(A)+1):
        if not np.any(np.linalg.matrix_power(M,k)):
            return k
    raise AssertionError('不是所声明的单特征值移位幂零矩阵')


def oracle(a):
    op=a['op']
    if op=='square_parameter':
        return a['rows']-a['base']
    if op=='augmented_size':
        return a['rows']*a['variables']+a['rows']
    if op=='consistent_parameter':
        # 将增广矩阵最后一列作为参数列，消去第一列。
        M=a['A']
        return F(M[1][0],M[0][0])*a['rhs']
    if op=='real_spectrum_bound':
        # 固定迹时两个实根的积在两根相等时最大。
        return F(a['trace'],2)**2
    if op=='normal_rescalings':
        return sum(x not in (-1,0,1) for x in a['values'])
    if op=='right_angle_parameter':
        return next(t for t in range(-20,21) if np.dot([1,a['a']],[t,a['b']])==0)
    if op=='transfer_mass':
        # 用有理数转移矩阵逐步复算分量和。
        M=array([[F(1,2),F(1,3)],[F(1,2),F(2,3)]])
        return sum(np.linalg.matrix_power(M,a['steps'])@a['v'])
    if op=='orthogonal_sum_norm':
        assert len(set(a['values']))==2
        # 一组非坐标轴的标准正交基。
        u=array([F(3,5),F(4,5)])
        v=array([F(-4,5),F(3,5)])
        x=a['p']*u+a['q']*v
        return x@x
    if op in ('det','area'):
        value=determinant(a['A']); return abs(value) if op=='area' else value
    if op=='rank': return rank(a['A'])
    if op=='trace': return sum(a['A'][i][i] for i in range(len(a['A'])))
    if op=='dot': return sum(F(x)*F(y) for x,y in zip(a['u'],a['v']))
    if op=='matrix_add': return array(a['A'])+a['k']*array(a['B'])
    if op=='product_entry': return (array(a['A'])@array(a['B']))[a['row'],a['col']]
    if op=='transpose_product': return (array(a['A'])@array(a['B'])).T
    if op=='scaled_transpose': return a['k']*array(a['A']).T
    if op=='power_matrix': return np.linalg.matrix_power(array(a['A']),a['power'])
    if op=='power_entry': return np.linalg.matrix_power(array(a['A']),a['power'])[a['row'],a['col']]
    if op=='commutator_entry':
        A,B=array(a['A']),array(a['B']); return (A@B-B@A)[0,1]
    if op=='zero_product': return bool(np.any(a['A']) and np.any(a['B']) and not np.any(array(a['A'])@array(a['B'])))
    if op=='adjugate':
        A=a['A']; return array([[A[1][1],-A[0][1]],[-A[1][0],A[0][0]]])
    if op=='inverse_entry': return inverse(a['A'])[a['row'],a['col']]
    if op=='inverse_product': return inverse(array(a['A'])@array(a['B']))
    if op=='inverse_transpose': return inverse(array(a['A']).T)
    if op=='inverse_matrix': return inverse(a['A'])
    if op=='matrix_equation':
        C=array(a['C']); inv=inverse(a['A'])
        return inv@C if a['side']==3 else C@inv if a['side']==4 else inv@C@inverse(a['B'])
    if op=='swap_rows': return array(a['M'][::-1])
    if op=='subtract_rows':
        M=array(a['M']).copy(); M[1]-=M[0]; return M
    if op=='solve_pair': return tuple(inverse(a['A'])@array(a['b']))
    if op=='solution_count': return solution_count(a['A'],a['b'])
    if op=='matrix_nullity': return len(a['A'][0])-rank(a['A'])
    if op in ('vectors_dependent','vectors_independent'):
        independent=rank(a['vectors'])==len(a['vectors'])
        return independent if op=='vectors_independent' else not independent
    if op=='dependence_class': return '线性无关' if rank(a['A'])==len(a['A'][0]) else '线性相关'
    if op=='det_dependence':
        D=determinant(a['A'])
        return f'det A={D}，'+('相关' if rank(a['A'])<2 else '无关')
    if op=='scaled_relation':
        c=F(-a['u'],a['a'])
        assert a['v']+c*a['b']==0
        return c
    if op=='diagonalization_domain':
        A=a['A']
        trace=A[0][0]+A[1][1]
        delta=trace**2-4*determinant(A)
        if delta==0:
            shifted=array(A)-F(trace,2)*np.eye(2,dtype=int)
            domain='两域均可' if rank(shifted)==0 else '两域均不可'
        else:
            domain='两域均可' if delta>0 else '仅复数域'
        return f'Δ={delta}，{domain}'
    if op=='maximal_indices':
        r=rank(a['vectors'])
        return [label for label,ids in a['candidates'].items() if len(ids)==r==rank([a['vectors'][i] for i in ids])]
    if op=='span_choice':
        r=rank(a['vectors'])
        return [label for label,v in a['candidates'].items() if rank(a['vectors']+[v])==r]
    if op=='general_solution':
        A=array(a['A']); rhs=array(a['b']); nullity=A.shape[1]-rank(A)
        return [label for label,(base,direction) in a['candidates'].items()
                if np.array_equal(A@base,rhs) and not np.any(A@direction) and rank([direction])==nullity]
    if op=='fundamental_basis':
        A=array(a['A']); dim=A.shape[1]-rank(A)
        return [label for label,vs in a['candidates'].items()
                if len(vs)==dim==rank(vs) and all(not np.any(A@v) for v in vs)]
    if op=='solution_difference': return (array(a['A'])@(array(a['u'])-array(a['v'])))[0]
    if op=='consistent_judge': return solution_count(a['A'],a['b'])!='无解'
    if op=='invertible_judge': return bool(determinant(a['A']))
    if op=='eigen_pair':
        values=np.linalg.eigvals(np.array(a['A'],dtype=float))
        assert max(abs(values.imag))<1e-7
        return tuple(sorted(round(x) for x in values.real))
    if op=='eigenvector_judge':
        v=array(a['v']); return bool(np.any(v) and np.array_equal(array(a['A'])@v,a['lam']*v))
    if op=='zero_eigen': return not bool(determinant(a['A']))
    if op=='diagonalizable_judge':
        A=array(a['A']); vals={int(x) for x in np.diag(A)}
        return sum(len(A)-rank(A-v*np.eye(len(A),dtype=int)) for v in vals)==len(A)
    if op=='basis_change': return inverse(a['P'])@array(a['A'])@array(a['P'])
    if op in ('symmetric_diagonal','symmetric_diagonal_values'):
        A=array([[a['a'],a['b']],[a['b'],a['a']]])
        # 未归一基P满足PᵀP=2E，故QᵀAQ=PᵀAP/2。
        P=array([[1,1],[1,-1]]); B=(P.T@A@P)*F(1,2)
        return B if op=='symmetric_diagonal' else tuple(np.diag(B))
    if op=='orthonormalize_needed':
        V=np.array(a['vectors']); assert rank(V)==len(V) and np.any(V@V.T-np.eye(len(V)))
        return '先正交化，再单位化'
    if op=='geometric_multiplicity': return len(a['A'])-rank(array(a['A'])-a['lam']*np.eye(len(a['A']),dtype=int))
    if op=='total_eigendirections': return sum(len(a['A'])-rank(array(a['A'])-lam*np.eye(len(a['A']),dtype=int)) for lam in a['values'])
    if op=='multiplicities':
        eig=np.linalg.eigvals(np.asarray(a['A'],dtype=float)); algebraic=sum(abs(x-a['lam'])<1e-6 for x in eig)
        return (int(algebraic),len(a['A'])-rank(array(a['A'])-a['lam']*np.eye(len(a['A']),dtype=int)))
    if op=='minimal_shift_degree': return shifted_degree(a['A'],a['lam'])
    if op=='nilpotent_index': return shifted_degree(a['A'],0)
    if op=='ch_matrix': return -determinant(a['A'])*np.eye(len(a['A']),dtype=int)
    if op=='quadratic_value': return array(a['v'])@array(a['A'])@array(a['v'])
    if op in ('congruence','congruence_entry'):
        C=array(a['C']); B=C.T@array(a['A'])@C
        return B[a['row'],a['col']] if op=='congruence_entry' else B
    if op=='symmetric_part':
        B=array(a['B']); return (B+B.T)*F(1,2)
    if op=='congruent_diagonals':
        inertia=lambda v: (sum(x>0 for x in v),sum(x<0 for x in v),sum(x==0 for x in v))
        return inertia(a['left'])==inertia(a['right'])
    if op=='positive_judge': return signs(a['A'])[0]==len(a['A'])
    if op=='gram_positive':
        X=np.asarray(a['X']); return rank(X)==X.shape[1]
    if op=='definiteness':
        p,n,z=signs(a['A']); size=len(a['A'])
        return '正定' if p==size else '负定' if n==size else '半正定但不正定' if p and not n else '半负定但不负定' if n and not p else '不定'
    if op=='projection_coefficient': return F(sum(x*y for x,y in zip(a['u'],a['v'])),sum(x*x for x in a['v']))
    if op=='gram_schmidt':
        u,v=array(a['u']),array(a['v']); coefficient=F(int(u@v),int(u@u))
        return tuple(v-coefficient*u)
    if op=='distance_squared': return sum((x-y)**2 for x,y in zip(a['u'],a['v']))
    if op=='angle_type':
        value=sum(x*y for x,y in zip(a['u'],a['v']))
        return '锐角' if value>0 else '钝角' if value<0 else '直角'
    if op=='axis_residual': return a['candidate']==[0,a['u'][1]]
    if op=='orthogonal_judge':
        M=np.asarray(a['Q']); return bool(np.array_equal(M.T@M,np.eye(len(M))))
    if op=='orthogonal_inner':
        M=array(a['Q']); return (M@a['u'])@(M@a['v'])
    if op=='orthogonal_coordinates': return tuple(inverse(a['Q'])@a['x'])
    if op=='compose': return array(a['second'])@array(a['first'])
    if op=='recurrence': return (array(a['A'])@a['v'])[0]
    # 其余是直接条件、定理或一元参数；与生成器解耦的审校表。
    rules={
      'det_parameter':lambda: F(a['target']+a['b']*a['c'],a['d']),
      'scalar_identity':lambda: a['k']**a['order'],
      'non_square':lambda: '未定义' if a['rows']!=a['cols'] else None,
      'det_swaps':lambda: (-1)**a['swaps']*a['D'],
      'row_scale':lambda: a['D']*a['k'], 'row_add':lambda:a['D'],
      'transpose_det':lambda:a['D'], 'scalar_det':lambda:a['D']*a['k']**a['order'],
      'product_det':lambda:a['D']*a['E'], 'cofactor_sign':lambda:a['minor']*(-1)**(a['row']+a['col']),
      'cramer_condition':lambda:a['rank']==a['order'], 'cramer_ratio':lambda:F(a['Dj'],a['D']),
      'replace_column':lambda:f"第{a['col']}列换成b", 'cross_cofactor':lambda:0 if a['row']!=a['other'] else a['det'],
      'dimensions':lambda:f"{a['m']}×{a['p']}", 'adjugate_det':lambda:a['D']**(a['order']-1),
      'row_scale_valid':lambda:a['k']!=0,'nullity':lambda:a['variables']-a['rank'],
      'augmented_columns':lambda:a['columns']-1,'pivots':lambda:a['pivots'],
      'unchanged_rank':lambda:a['rank'],'rank_product_bound':lambda:min(a['ra'],a['rb']),
      'rank_sum_bound':lambda:min(a['rows'],a['cols'],a['ra']+a['rb']),
      'rank_dimension_bound':lambda:min(a['rows'],a['cols']),
      'full_rank_judge':lambda:a['order']==a['rank'],
      'rank_parameter':lambda:F(a['b'],a['a']), 'too_many_vectors':lambda:a['count']>a['dimension'],
      'vector_parameter':lambda:a['a']*a['b'], 'relation_coefficient':lambda:-1,
      'independent_subset':lambda:a.get('claim',a['take'])==a['take'],
      'dependent_extension':lambda:'bound' in a and a['bound']>=a['count']-1+a['extra'],
      'equal_lines':lambda:determinant([[1,a['a']],[1,a['b']]])==0,
      'one_dim_basis':lambda:'{'+str(a['a'])+'α}', 'new_direction':lambda:a['rank']+1,
      'nonzero_solution':lambda:a['rank']<a['variables'], 'affine_weight':lambda:1-a['weight'],
      'free_solution':lambda:a['c']-a['a']*a['y'],
      'polynomial_eigen':lambda:sum([a['lam']**2,a['c']*a['lam'],a['d']]),
      'inverse_eigen':lambda:F(1,a['lam']), 'eigen_parameter':lambda:a['lam']+F(a['b']*a['c'],a['d']-a['lam']),
      'similar_trace':lambda:a['trace'], 'enough_eigenvectors':lambda:a['order']==a['count'],
      'scalar_not_diagonalizable_claim':lambda:False,
      'scalar_eigenspace':lambda:a['claim']==a['order']-rank(np.zeros((a['order'],a['order']),dtype=int)),
      'swap_eigen_order':lambda:tuple(reversed(a['values'])), 'same_rank_similar_claim':lambda:a['x']==a['y'],
      'rotation_domain':lambda:'复数域可，实数域不可','symmetric_parameter':lambda:a['b'],
      'symmetric_real_spectrum':lambda:'全部为实数','distinct_symmetric_dot':lambda:0,
      'symmetric_multiplicity':lambda:a['repeat'],'trace_from_eigen':lambda:sum(a['values']),
      'eigen_power':lambda:a['lam']**a['power'],'idempotent':lambda:'A', 'markov_mass':lambda:1,
      'ch_coefficient':lambda:-a['det'],'squarefree_minimal':lambda:a['exponent']==1,
      'cross_entry':lambda:F(a['coefficient'],2),'diagonal_rank':lambda:sum(x!=0 for x in a['values']),
      'positive_inertia':lambda:sum(x>0 for x in a['values']),
      'complete_square':lambda:a['last']-F(a['cross']**2,4*a['a']),
      'inertia_pair':lambda:(sum(x>0 for x in a['values']),sum(x<0 for x in a['values'])),
      'normalized_form':lambda:'u²−v²', 'standard_not_normal':lambda:'是标准形，但不是规范形',
      'positive_eigen_judge':lambda:all(x>0 for x in a['values']),
      'pd_parameter':lambda:'t > '+str(F(a['off']**2,a['a'])),
      'preserved_norm':lambda:a['norm'],'reflection':lambda:(a['u'][0],-a['u'][1]),
    }
    if op not in rules: raise AssertionError('缺少独立核对器: '+op)
    return rules[op]()


def matches(text, expected):
    text=str(text).replace('−','-').strip()
    if isinstance(expected,(bool,np.bool_)): return text==('对' if expected else '错')
    if isinstance(expected,np.ndarray):
        try:
            actual=[[F(x) for x in row.strip().strip('|').split()] for row in text.splitlines()]
            return np.array_equal(array(actual),expected)
        except (ValueError,ZeroDivisionError): return False
    if isinstance(expected,tuple):
        try: return tuple(F(x) for x in text.strip('()').split(','))==expected
        except (ValueError,ZeroDivisionError): return False
    if isinstance(expected,list): return text in [str(x).replace('−','-') for x in expected]
    if isinstance(expected,str): return text==expected.replace('−','-')
    try: return F(text)==expected
    except (ValueError,ZeroDivisionError): return False


def verify(q):
    expected=oracle(q['audit'])
    if Q.qtype(q)==Q.T_FILL:
        assert matches(q['answer'],expected),(q,expected)
    else:
        valid=[i for i,text in enumerate(Q.options(q)) if matches(text,expected)]
        assert valid==[q['answer']],(q,expected,valid)
        assert len(set(map(Q.option_key,Q.options(q))))==len(Q.options(q)),q
        if q['audit']['op']=='inertia_pair':
            for text in Q.options(q):
                p,n=(int(x) for x in text.strip('()').split(','))
                assert p>=0 and n>=0 and p+n<=len(q['audit']['values']),q
    json.dumps(q,ensure_ascii=False)
    return True
