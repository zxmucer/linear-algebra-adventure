"""第6–10章：消元、秩、相关性、张成空间与解结构。"""
import random
import numpy as np
from .common import (number as n, matrix as mat, vector as vec, nz, invertible,
                     integer, choice, judge, matrix_choice, pair_choice, audit)

SPECS={
 'gauss':[('row_swap','交换增广行','compute'),('row_scale','等价行变换条件','reason'),
          ('row_add','消元一步','compute'),('back_substitute','阶梯回代','compute'),
          ('inconsistent','矛盾行','reason'),('unique','唯一解条件','reason'),
          ('infinite','自由未知数','apply'),('augmented','增广信息','concept')],
 'rank':[('direct','计算矩阵秩','compute'),('pivots','主元与秩','concept'),
         ('row_equivalence','秩不变性','reason'),('product_bound','乘积秩界','reason'),
         ('sum_bound','和矩阵秩界','apply'),('nullity','秩与自由度','apply'),
         ('parameter_rank','参数与降秩','compute'),('outer_product','外积秩','compute'),
         ('dimension_bound','尺寸与秩上界','reason'),('full_rank','满秩与可逆','reason')],
 'linear_dep':[('zero_vector','零向量','reason'),('dimension','个数与维数','reason'),
               ('pair_depend','两向量比例','compute'),('determinant','行列式判别','compute'),
               ('parameter','参数相关性','apply'),('relation','非平凡关系','compute'),
               ('subset','无关组的子组','concept'),('extension','相关组扩充','concept'),
               ('rank_test','一般向量组的秩判别','reason')],
 'max_independent':[('maximal_count','极大组个数','compute'),('basis_indices','选极大无关组','reason'),
                    ('span','张成空间成员','apply'),('representation','线性表示系数','compute'),
                    ('row_column','行秩列秩','concept'),('equivalence','同秩不等于等价','reason'),
                    ('nonzero_basis','一维空间的基','reason'),('add_rank','加入新方向','apply')],
 'solution_structure':[('nullity','基础解系维数','compute'),('nonzero','齐次非零解','reason'),
                       ('general','非齐次通解','apply'),('difference','两特解之差','reason'),
                       ('affine','解的仿射组合','apply'),('free_solution','求解欠定系统','compute'),
                       ('column_span','列空间与有解','reason'),('fundamental','选择基础解系','reason')],
}


def rank_matrix():
    r=random.randrange(4); A=np.diag([1]*r+[0]*(3-r))
    # 随机可逆行/列操作，让低秩矩阵也不总是零行一眼可见。
    for _ in range(4):
        i,j=random.sample(range(3),2); A[i]+=nz(-2,2)*A[j]
        i,j=random.sample(range(3),2); A[:,i]+=nz(-2,2)*A[:,j]
    return A,r


def gauss(i):
    a,b,c=nz(-3,3),nz(-3,3),nz(-3,3)
    if i==0:
        M=[[1,a,b],[0,1,c]]
        return matrix_choice('交换这个增广矩阵的两行：\n'+mat(M),M[::-1],
                             '交换的是整行，包括右侧常数项，不能只换系数部分。',audit('swap_rows',M=M))
    if i==1:
        k=random.choice([0,-2,-1,2,3])
        return judge(f'把某个方程两边都乘{k}，总能保证与原方程组等价。',k!=0,
                     '行倍乘必须乘非零数；乘0会丢失原方程的信息。',audit('row_scale_valid',k=k))
    if i==2:
        M=[[a,b,c],[a,nz(),nz()]]; R=np.array(M); R[1]-=R[0]
        return matrix_choice('做R₂←R₂−R₁，写出新增广矩阵：\n'+mat(M),R,
                             '第二行每一项都减第一行对应项，常数列也一起变。',audit('subtract_rows',M=M))
    if i==3:
        x,y=random.randint(-3,3),random.randint(-3,3); M=[[a,b,a*x+b*y],[0,c,c*y]]
        return pair_choice('从阶梯形回代，求(x,y)：\n'+mat(M),[x,y],
                           f'末行先求y={y}，代入首行再求x={x}。',audit('solve_pair',A=[[a,b],[0,c]],b=[a*x+b*y,c*y]))
    if i==4:
        bad=random.choice([0,nz()]); M=[[1,a,b],[0,0,bad]]
        if random.choice([True,False]):
            return integer(f'方程x+({a})y={b}与{c}x+({a*c})y=t组成的方程组有解，求t。',c*b,
                           f'第二行减去第一行的{c}倍，左边为0。为了不出现矛盾，t应等于{c*b}。',
                           audit('consistent_parameter',A=[[1,a],[c,a*c]],rhs=b),fill=True)
        correct='无解' if bad else '无穷多解'
        return choice('这个两未知数增广矩阵对应方程组有多少解？\n'+mat(M),correct,
                      ['唯一解','信息不足','无穷多解' if bad else '无解'],
                      '末行0=非零时无解；末行全零且仅一主元时，有一个自由变量。',audit('solution_count',A=[[1,a],[0,0]],b=[b,bad]))
    if i==5:
        d=random.choice([0,nz()]); A=[[1,a],[0,d]]
        return judge('下面系数矩阵对任意右端b，Ax=b都有唯一解。\n'+mat(A),d!=0,
                     '两列都存在主元才有任意右端的唯一解；此处det(A)等于右下角。',audit('invertible_judge',A=A))
    if i==6:
        variables=random.randint(3,6); r=random.randint(1,variables-1)
        return integer(f'一个有解的{variables}元方程组，阶梯形有{r}个主元，自由变量有几个？',variables-r,
                       '自由变量数=未知数个数−系数矩阵的秩。',audit('nullity',variables=variables,rank=r))
    columns=random.randint(3,8)
    if random.choice([True,False]):
        rows=random.randint(2,6)
        return integer(f'{rows}个方程、{columns-1}个未知数，有一个右端列。增广矩阵共有几个元素？',
                       rows*columns,f'每行有{columns-1}个系数和1个常数，共{rows}行，所以为{rows}×{columns}个。',
                       audit('augmented_size',rows=rows,variables=columns-1),fill=True)
    return integer(f'增广矩阵(A|b)共有{columns}列，原方程组有几个未知数？',columns-1,
                   '最后一列是常数b，系数矩阵的其余列分别对应未知数。',audit('augmented_columns',columns=columns))


def rank(i):
    A,r=rank_matrix()
    if i==8:
        rows,cols=random.sample(range(2,7),2)
        return integer(f'A为{rows}×{cols}矩阵，它的秩最多是多少？',min(rows,cols),
                       '秩不能超过行数，也不能超过列数，上界是min(m,n)。',audit('rank_dimension_bound',rows=rows,cols=cols))
    if i==9:
        order=random.randint(2,5); r=random.randint(0,order)
        return judge(f'A为{order}阶方阵、r(A)={r}，A可逆。',r==order,
                     '方阵满秩等价于可逆；不是只有“秩大于0”就可以求逆。',audit('full_rank_judge',order=order,rank=r))
    if i==0:
        return integer('求矩阵的秩（不要只数原矩阵的非零行）：\n'+mat(A),r,
                       '将矩阵化为阶梯形，非零行/主元个数就是秩。',audit('rank',A=A.tolist()))
    if i==1:
        cols=random.randint(3,6); pivots=random.randint(0,cols)
        return integer(f'某矩阵的行最简形恰有{pivots}个主元，共{cols}列。它的秩是多少？',pivots,
                       '秩数主元，不数总列数，也不数自由列。',audit('pivots',pivots=pivots,columns=cols))
    if i==2:
        return integer(f'r(A)={r}，交换两行再做R₁←R₁+({nz()})R₂，所得秩是多少？',r,
                       '两步都是可逆的初等行变换，秩保持不变。',audit('unchanged_rank',rank=r))
    if i==3:
        ra,rb=random.randint(1,4),random.randint(1,4)
        return integer(f'A、B为4阶，r(A)={ra}、r(B)={rb}。r(AB)的通用上界是多少？',min(ra,rb),
                       '乘积的列空间/行空间都受因子限制，r(AB)≤min(r(A),r(B))。',audit('rank_product_bound',ra=ra,rb=rb))
    if i==4:
        ra,rb=random.randint(1,3),random.randint(1,3)
        return integer(f'A、B为3×4，r(A)={ra}、r(B)={rb}。由秩不等式可得r(A+B)≤多少？',min(3,ra+rb),
                       'r(A+B)≤r(A)+r(B)，同时不能超过3行。',audit('rank_sum_bound',ra=ra,rb=rb,rows=3,cols=4))
    if i==5:
        return integer('A为3阶，Ax=0的解空间维数是多少？\n'+mat(A),3-r,
                       '秩与零空间维数之和等于列数3。',audit('matrix_nullity',A=A.tolist()))
    if i==6:
        return _rank_parameter(nz())
    u=[nz(),nz(),nz()]; v=[nz(),nz()]
    if random.randrange(3)==0:
        if random.choice([True,False]):
            u=[0,0,0]
        else:
            v=[0,0]
    nonzero=any(u) and any(v)
    why=('各列均为u的倍数，且至少一列非零，故秩为1。' if nonzero
         else '一个因子为零向量，外积就是零矩阵，秩为0。')
    return integer(f'列向量u={vec(u)}ᵀ，v={vec(v)}ᵀ。求外积矩阵uvᵀ的秩。',int(nonzero),
                   why,audit('rank',A=np.outer(u,v).tolist()))


def _rank_parameter(a):
    # 可整除的构造，填空只需输入整数。
    t=random.randint(-4,4); A=[[1,a],[0,a*t]]
    return integer('左下角为t，求使矩阵秩为1的参数t：\n'+mat(A).replace('|0 ','|t ',1),t,
                   f'det(A)={a*t}−({a})t=0；非零元1保证秩恰为1。',audit('rank_parameter',a=a,b=a*t))


def linear_dep(i):
    k=nz(); a,b=nz(),nz()
    if i==8:
        cols=random.randint(2,4); r=random.randint(0,min(3,cols)); M=np.zeros((3,cols),dtype=int)
        for j in range(r): M[j,j]=1
        for _ in range(3):
            x,y=random.sample(range(3),2); M[x]+=nz(-2,2)*M[y]
        if random.choice([True,False]):
            return integer('A的各列满足的线性关系Ac=0，系数向量c的解空间有几维？\n'+mat(M),cols-r,
                           f'列数为{cols}，秩为{r}，所以有{cols-r}个自由变量。维数为0时各列无关。',
                           audit('matrix_nullity',A=M.tolist()),fill=True)
        label='线性无关' if r==cols else '线性相关'
        return choice('以A的各列作为一个向量组，如何判断其相关性？\n'+mat(M),label,
                      ['信息不足','只由非零元素个数决定','线性相关' if r==cols else '线性无关'],
                      '先求秩，再与列向量个数比较：相等为无关，小于为相关。非方阵不能直接算行列式。',audit('dependence_class',A=M.tolist()))
    if i==0:
        u=random.choice([[0,0],[0,k]])
        return judge(f'向量组{vec(u)}、({a},{b})线性无关。',u[1]!=0,
                     '零向量和含零分量的非零向量不同。'+(f'两向量作行得到行列式{-a*k}，故无关。' if u[1]
                     else '零向量的系数取1、另一系数取0就构成非平凡零组合。'),
                     audit('vectors_independent',vectors=[u,[a,b]]))
    if i==1:
        dimension=random.randint(2,7)
        count=random.choice([random.randint(2,dimension),dimension+random.randint(1,4)])
        return judge(f'{count}个{dimension}维实向量一定线性相关。',count>dimension,
                     ('向量个数超过维数，秩小于列数，所以必相关。' if count>dimension else
                      f'取前{count}个标准基向量就是无关组。个数不超过维数时不能断定必相关。'),
                     audit('too_many_vectors',dimension=dimension,count=count))
    if i==2:
        yes=random.choice([True,False]); u=[a,b]; v=[k*a,k*b+(0 if yes else 1)]
        return judge('下面两向量线性相关：\nα='+vec(u)+'，β='+vec(v),yes,
                     '两向量在二维中相关，当且仅当组成方阵的行列式为0。',audit('vectors_dependent',vectors=[u,v]))
    if i==3:
        A=invertible()
        # 原矩阵行列式为1。做列组合，相关时也可以两列都非零。
        det=random.choice([0,nz(-8,8)])
        A[:,0]=det*A[:,0]+k*A[:,1]
        label='相关' if det==0 else '无关'
        values={0,det,k,-k,k*k,-k*k,int(A[0,0]*A[1,1]+A[0,1]*A[1,0])}
        answers=[f'det A={n(v)}，'+('相关' if v==0 else '无关') for v in sorted(values)]
        answers.append(f'det A={n(det)}，'+('无关' if det==0 else '相关'))
        return choice('计算det A，并判断A的列向量组是否线性相关。\n'+mat(A),
                      f'det A={n(det)}，{label}',answers,
                      f'主对角线乘积减去副对角线乘积得{n(det)}。方阵的列向量组相关当且仅当行列式为0。',
                      audit('det_dependence',A=A.tolist()))
    if i==4:
        return integer(f'α=(1,{a})、β=({b},t)，求使二者相关的t。',a*b,
                       '相关要求β=bα，因此第二分量t=ab。',audit('vector_parameter',a=a,b=b))
    if i==5:
        return integer(f'α₁、α₂线性无关，α₃={a}α₁{b:+d}α₂。若{a*k}α₁{b*k:+d}α₂+cα₃=0，求c。',-k,
                       f'前两项合起来等于{k}α₃。因α₃非零，故c={-k}。',
                       audit('scaled_relation',a=a,b=b,u=a*k,v=b*k))
    if i==6:
        count=random.randint(3,9); take=random.randint(1,count-1)
        claim=random.choice([take,take-1])
        return judge(f'从{count}个线性无关向量中任取{take}个，所取向量组的秩为{claim}。',claim==take,
                     f'无关组的任一子组仍无关，所取向量组的秩等于向量个数{take}。',
                     audit('independent_subset',count=count,take=take,claim=claim))
    count=random.randint(2,8); extra=random.randint(1,5)
    bound=count+extra-random.choice([1,2])
    return judge(f'{count}个向量已线性相关，再加入{extra}个同维向量。无论原空间有多大，新组的秩都不会超过{bound}。',bound==count+extra-1,
                 f'原组秩至多为{count-1}，每次加入一个向量最多增加1。取一个零向量和{count+extra-1}个不同标准基向量能达到上限。',
                 audit('dependent_extension',count=count,extra=extra,bound=bound))


def max_independent(i):
    a,b=nz(),nz()
    if i==0:
        A,r=rank_matrix()
        return integer('下面列向量组的任一极大无关组有几个向量？\n'+mat(A),r,
                       '极大无关组的向量数等于整个向量组的秩。',audit('rank',A=A.tolist()))
    if i==1:
        perm=random.sample(range(4),4)
        axes=[[1,0],[0,1],[a,0],[1,b]]
        vectors=[axes[j] for j in perm]
        candidates=[sorted(perm.index(i) for i in subset) for subset in ([0,1],[0,2],[0],[0,1,3])]
        labels=['{'+','.join('α'+str(j+1) for j in ids)+'}' for ids in candidates]
        given='，'.join(f'α{j+1}={vec(v)}' for j,v in enumerate(vectors))
        return choice(given+'。选一个极大无关组。',labels[0],labels[1:],
                      labels[0]+'线性无关并张成二维空间。一个向量不够，三个二维向量则相关。',audit('maximal_indices',vectors=vectors,candidates=dict(zip(labels,candidates))))
    if i==2:
        vectors=[[a,0,0],[0,b,0]]; options=[[a,b,0],[a,b,1],[a,0,2],[0,b,-1]]; labels=list(map(vec,options))
        return choice(f'α₁=({a},0,0)，α₂=(0,{b},0)。哪个向量能由它们线性表示？',labels[0],labels[1:],
                      '张成空间中所有向量第三分量都为0；前两分量任意。',audit('span_choice',vectors=vectors,candidates=dict(zip(labels,options))))
    if i==3:
        U=invertible(); coeff=[a,b]; target=(U@coeff).tolist()
        return pair_choice('求β=c₁α₁+c₂α₂中的(c₁,c₂)：\nα₁='+vec(U[:,0])+'，α₂='+vec(U[:,1])+'\nβ='+vec(target),coeff,
                           '将α₁、α₂作为矩阵的列，解Uc=β；系数依照列的顺序。',audit('solve_pair',A=U.tolist(),b=target))
    if i==4:
        A,r=rank_matrix()
        return integer('矩阵的列秩是多少？\n'+mat(A),r,'矩阵秩=行向量组的秩=列向量组的秩。',audit('rank',A=A.tolist()))
    if i==5:
        other=random.choice([a,a+1]); yes=other==a
        return judge(f'组I只有(1,{a})，组II只有(1,{other})；它们的秩都为1，因此这两个具体向量组等价。',yes,
                     '等价要求张成空间相同；同秩只保证维数相同，两条不同直线并不等价。',audit('equal_lines',a=a,b=other))
    if i==6:
        vals=[0,a,2*a]; options=['{'+str(x)+'α}' for x in vals]+['{α,2α}']
        return choice(f'α≠0，向量组为0、{a}α、{2*a}α。以下哪个是其一个极大无关组？',options[1],
                      [options[0],options[3],'空集'], '一维张成空间只需一个非零向量；零向量无关性不成立。',audit('one_dim_basis',a=a))
    old=random.randint(1,3); dimension=old+random.randint(1,3)
    return integer(f'R^{dimension}中原组秩为{old}，新向量不在原张成空间。加入后秩是多少？',old+1,
                   '一个不能由原组表示的新方向，使秩恰增加1。',audit('new_direction',rank=old,dimension=dimension))


def solution_structure(i):
    a,b,c=nz(),nz(),random.randint(-5,5)
    if i==0:
        A,r=rank_matrix()
        return integer('这个齐次系统的基础解系含几个向量？\nA=\n'+mat(A),3-r,
                       '基础解系是零空间的一组基，向量数为列数减秩。',audit('matrix_nullity',A=A.tolist()))
    if i==1:
        rank=random.randint(0,3)
        return judge(f'A有3列、r(A)={rank}，Ax=0有非零解。',rank<3,
                     '自由变量至少一个才有非零解，条件为r(A)<未知数个数。',audit('nonzero_solution',rank=rank,variables=3))
    if i==2:
        v=[-a,1]; base=[c,0]; labels=[]; options=[]
        for point,direction in [(base,v),([c+1,0],v),(base,[a,1]),(base,[1,0])]:
            label=vec(point)+'+t'+vec(direction); labels.append(label); options.append([point,direction])
        return choice(f'方程x+({a})y={c}，t∈R。哪个是通解？',labels[0],labels[1:],
                      '特解代入右端，方向向量代入齐次式；还需覆盖唯一的自由方向。',audit('general_solution',A=[[1,a]],b=[c],candidates=dict(zip(labels,options))))
    if i==3:
        c=nz(); u=[c-a*b,b]; v=[c-a*(b+1),b+1]
        return integer(f'η₁={vec(u)}、η₂={vec(v)}均满足x+({a})y={c}。求A(η₁−η₂)。',0,
                       '线性性给出Aη₁−Aη₂=b−b=0，差是导出齐次组的解。',audit('solution_difference',A=[[1,a]],u=u,v=v))
    if i==4:
        weight=random.randint(-3,4); c=nz()
        return integer(f'Aη₁=Aη₂=b≠0。要使{weight}η₁+kη₂对所有这类系统仍为解，k应为多少？',1-weight,
                       '代入得(weight+k)b，系数和必须为1，这与齐次解的任意线性组合不同。',audit('affine_weight',weight=weight))
    if i==5:
        y=random.randint(-3,3); target=c-a*y
        return integer(f'x+({a})y={c}。选定自由变量y={y}后，x是多少？',target,
                       f'代入选定的y，再移项得到x={target}；不是宣称系统只有这一个解。',audit('free_solution',a=a,c=c,y=y))
    if i==6:
        A=[[1,0],[0,0]]; rhs=[a,random.choice([0,b])]; yes=rhs[1]==0
        return judge('b属于A的列空间，因此Ax=b有解。\nA=\n'+mat(A)+'\nb='+vec(rhs),yes,
                     'A的列只能生成第二分量为0的向量；有解等价于b属于列空间。',audit('consistent_judge',A=A,b=rhs))
    u,v=[-a,1,0],[-b,0,1]
    candidates=[[u,v],[u,[b,0,1]],[[a,1,0],v],[u,[-2*a,2,0]]]
    labels=['\n'.join(map(vec,pair)) for pair in candidates]
    return choice(f'方程x+({a})y+({b})z=0。哪组向量构成基础解系？',labels[0],labels[1:],
                  '取(y,z)为(1,0)和(0,1)，分别反求x。两向量均需满足方程，且不能成比例。',
                  audit('fundamental_basis',A=[[1,a,b]],candidates=dict(zip(labels,candidates))))


BUILDERS={'gauss':gauss,'rank':rank,'linear_dep':linear_dep,
          'max_independent':max_independent,'solution_structure':solution_structure}
