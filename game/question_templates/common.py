"""题目模板的公共格式；不依赖pygame，不接触存档。"""
from fractions import Fraction
import random
import numpy as np


def number(value):
    if isinstance(value, Fraction):
        return str(value).replace('-', '−')
    return str(int(value)).replace('-', '−')


def matrix(values):
    return '\n'.join('|' + ' '.join(number(x) for x in row) + '|' for row in values)


def vector(values):
    return '(' + ','.join(number(x) for x in values) + ')'


def nz(low=-4, high=4):
    return random.choice([x for x in range(low, high + 1) if x])


def det2(a):
    return int(a[0][0] * a[1][1] - a[0][1] * a[1][0])


def invertible():
    # 有限构造，行列式恒为1，不以无限重抽来保证可逆。
    a, b = nz(-2, 2), nz(-2, 2)
    return np.array([[1, a], [b, 1 + a * b]], dtype=int)


def audit(op, **values):
    return dict(op=op, **values)


def choice(text, correct, wrongs, explain, check):
    correct = str(correct)
    pool = []
    for x in wrongs:
        x = str(x)
        if x != correct and x not in pool:
            pool.append(x)
    if len(pool) < 3:
        raise ValueError('需要三个不同且不等于答案的干扰项')
    options = [correct] + random.sample(pool, 3)
    random.shuffle(options)
    return dict(text=text, options=options, answer=options.index(correct),
                explain=explain, audit=check)


def integer(text, value, explain, check, *, fill=None):
    value = int(value)
    op=check['op']; domain=None; mistakes=[]
    if op=='det' and len(check['A'])==2:
        a,b=check['A'][0]; c,d=check['A'][1]
        mistakes=[a*d+b*c,b*c-a*d,a*d,-b*c]
    elif op=='scalar_det':
        mistakes=[check['D']*check['k'],check['D'],check['D']*check['k']**(check['order']-1)]
    elif op=='dot':
        mistakes=[sum(check['u'])*sum(check['v']),sum(x+y for x,y in zip(check['u'],check['v'])),-value]
    elif op=='trace':
        A=check['A']; mistakes=[len(A),np.prod(np.diag(A)),-value]
    elif op=='product_entry':
        A,B=np.array(check['A']),np.array(check['B']); i,j=check['row'],check['col']
        mistakes=[int(A[i,j]*B[i,j]),int((B@A)[i,j]),int(A[i].sum()+B[:,j].sum())]
    if op in ('rank','matrix_nullity'):
        cap=min(len(check['A']),len(check['A'][0])) if op=='rank' else len(check['A'][0])
        domain=list(range(cap+1))
    elif op in ('diagonal_rank','positive_inertia'):
        domain=list(range(len(check['values'])+1))
    elif op=='nullity': domain=list(range(check['variables']+1))
    elif op=='pivots': domain=list(range(check['columns']+1))
    elif op=='rank_dimension_bound': domain=list(range(max(check['rows'],check['cols'])+1))
    elif op=='rank_product_bound': domain=list(range(5))
    elif op=='rank_sum_bound': domain=list(range(min(check['rows'],check['cols'])+1))
    elif op=='new_direction': domain=list(range(check['dimension']+1))
    elif op=='geometric_multiplicity': domain=list(range(len(check['A'])+1))
    elif op=='symmetric_multiplicity': domain=list(range(1,check['order']+1))
    elif op in ('minimal_shift_degree','nilpotent_index'): domain=list(range(1,len(check['A'])+1))
    if fill is None:
        fill = random.random() < .45
    if domain is not None and len(domain)<4:
        fill=True  # 只有两个可能的维数时，不捏造负维数来凑四个选项。
    if fill:
        return dict(type='fill', text=text + '\n（填整数）', answer=str(value), explain=explain, audit=check)
    # 随数值和误差变化，避免所有小整数题反复使用0/1/2/3。
    offsets = random.sample([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], 5)
    if domain is not None:
        candidates=[x for x in domain if x!=value]
    else:
        candidates=mistakes+[value+d for d in offsets]
        if op in ('area','distance_squared','quadratic_value','unchanged_rank') and value>=0:
            candidates=[x for x in candidates if x>=0]+[value+6,value+7,value+8]
    return choice(text, number(value), [number(x) for x in candidates], explain, check)


def judge(text, yes, explain, check):
    return dict(type='judge', text='判断：' + text, answer=0 if yes else 1, explain=explain, audit=check)


def matrix_choice(text, correct, explain, check):
    correct = np.asarray(correct, dtype=int)
    wrongs = []
    for i, j in ((0, 0), (0, correct.shape[1] - 1), (correct.shape[0] - 1, 0), (correct.shape[0] - 1, correct.shape[1] - 1)):
        for d in (-2, -1, 1, 2):
            value = correct.copy()
            value[i, j] += d
            wrongs.append(matrix(value))
    return choice(text, matrix(correct), wrongs, explain, check)


def pair_choice(text, correct, explain, check):
    a, b = map(int, correct)
    if check['op']=='inertia_pair':
        size=len(check['values'])
        candidates=[(p,n) for p in range(size+1) for n in range(size+1-p) if (p,n)!=(a,b)]
        return choice(text,vector([a,b]),[vector(v) for v in candidates],explain,check)
    return choice(text, vector([a, b]), [vector(v) for v in
                  ((a + 1, b), (a, b + 1), (a - 1, b), (a, b - 1), (-a, -b))], explain, check)
