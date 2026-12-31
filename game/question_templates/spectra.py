"""第11–15章：谱、对角化、递推及若尔当/最小多项式。"""
from fractions import Fraction
import random
import numpy as np
from .common import (number as n, matrix as mat, vector as vec, nz, invertible,
                     integer, choice, judge, matrix_choice, audit)

SPECS={
 'eigenvalue':[('pair','求特征值','compute'),('trace','迹与谱','compute'),
               ('det_product','行列式与谱','compute'),('vector_test','检验特征向量','reason'),
               ('polynomial','多项式作用','apply'),('inverse','逆矩阵的谱','compute'),
               ('zero','零特征值与可逆','reason'),('parameter','特征值反求参数','apply')],
 'diagonalization':[('invariants','相似不变量','concept'),('eigenvector_count','特征向量个数','reason'),
                    ('repeated_diagonal','重根仍可对角化','reason'),('defective','缺特征方向','reason'),
                    ('columns','对角化换基','compute'),('order','列序与谱序','apply'),
                    ('same_rank','同秩不保证相似','reason'),('real_domain','实数域与复数域','concept')],
 'symmetric_matrix':[('symmetry','对称元素条件','compute'),('real_spectrum','实谱','concept'),
                     ('distinct_orthogonal','不同谱的正交性','reason'),('repeat_basis','重根空间正交化','apply'),
                     ('orthogonal_diagonal','正交对角化结果','compute'),('multiplicity','重根几何重数','reason'),
                     ('trace','实对称谱求迹','compute'),('positive_counter','对称不等于正定','reason'),
                     ('orthogonal_inverse','正交阵逆等于转置','compute')],
 'matrix_power':[('diagonal','对角阵幂','compute'),('nilpotent','幂零平方','compute'),
                 ('eigen_power','特征方向上的幂','compute'),('idempotent','幂等阵','reason'),
                 ('recurrence','递推一步','apply'),('markov','概率总量','apply'),
                 ('similar_power','相似幂的元素','compute'),('polynomial','多项式约简','apply')],
 'eigen_comprehensive':[('geometric','特征空间维数','compute'),('directions','缺陷与方向总数','reason'),
                        ('jordan_power','若尔当块的幂','compute'),('minimal_degree','最小多项式次数','compute'),
                        ('cayley_hamilton','特征多项式约简','apply'),('nilpotent_index','幂零指数','compute'),
                        ('multiplicities','代数与几何重数','reason'),('minimal_roots','最小多项式与对角化','concept')],
}


def similar_pair():
    values=sorted(random.sample(range(-4,5),2)); P=invertible()
    A=np.rint(P@np.diag(values)@np.linalg.inv(P)).astype(int)
    return A,values,P


def eigenvalue(i):
    A,values,P=similar_pair(); a,b=values
    if i==0:
        correct=vec(values); wrong=[vec([a+1,b+1]),vec([a-1,b-1]),vec([a,a]),vec([b,b])]
        return choice('求A的两个特征值（按从小到大列出）：\n'+mat(A),correct,wrong,
                      f'解λ²−tr(A)λ+det(A)=0，得到{a}、{b}。',audit('eigen_pair',A=A.tolist()))
    if i==1:
        return integer('不用求每个特征向量，求A全部特征值之和：\n'+mat(A),int(np.trace(A)),
                       '按代数重数计，特征值之和等于主对角元素之和tr(A)。',audit('trace',A=A.tolist()))
    if i==2:
        return integer('求A全部特征值之积：\n'+mat(A),a*b,
                       '特征值之积等于det(A)，可直接求二阶行列式。',audit('det',A=A.tolist()))
    if i==3:
        v=P[:,0].copy(); lam=a+random.choice([0,0,1]); yes=lam==a
        return judge(f'v={vec(v)}是A对应λ={lam}的特征向量。\nA=\n'+mat(A),yes,
                     '先确认v≠0，再逐项检查Av=λv；向量非零本身并不充分。',audit('eigenvector_judge',A=A.tolist(),v=v.tolist(),lam=lam))
    if i==4:
        lam=nz(); c,d=nz(),nz(); value=lam*lam+c*lam+d
        return integer(f'Aα={lam}α，α≠0。若f(t)=t²+({c})t+({d})，f(A)α=μα，求μ。',value,
                       f'同一方向上用λ代入多项式，μ=f({lam})={value}。',audit('polynomial_eigen',lam=lam,c=c,d=d))
    if i==5:
        lam=random.choice([-4,-3,-2,2,3,4]); value=Fraction(1,lam)
        return choice(f'A可逆，Aα={lam}α，α≠0。A⁻¹在这个方向的特征值为？',n(value),
                      [n(lam),n(-value),n(Fraction(1,lam+1))],
                      '左乘A⁻¹，得到A⁻¹α=(1/λ)α；可逆确保λ不为0。',audit('inverse_eigen',lam=lam))
    if i==6:
        a=random.choice([0,nz()]); A=[[a,nz()],[0,nz()]]; yes=a==0
        return judge('A有特征值0。\n'+mat(A),yes,
                     '0是特征值等价于det(A)=0，也等价于A不可逆。',audit('zero_eigen',A=A))
    lam=nz(); b,c=nz(),nz()
    # 构造d−λ=b≠0，左上角参数的唯一答案为λ+c。
    d=lam+b; expected=lam+c
    return integer(f'A左上角为t，已知λ={lam}是特征值，求t：\n'+mat([[0,b],[c,d]]).replace('|0 ','|t ',1),expected,
                   f'det(A−λE)=(t−{lam})×{b}−({b})×({c})=0，得t={expected}。',audit('eigen_parameter',lam=lam,b=b,c=c,d=d))


def diagonalization(i):
    A,values,P=similar_pair(); a,b=values
    if i==0:
        return integer(f'A与B相似，tr(A)={a+b}，求tr(B)。',a+b,
                       '相似只改变基，迹、行列式、秩与特征值不变；各元素不必相同。',audit('similar_trace',trace=a+b))
    if i==1:
        total=random.randint(2,5); count=random.randint(1,total)
        return judge(f'{total}阶矩阵的所有特征空间合计只有{count}个线性无关特征向量，它可以对角化。',count==total,
                     '需要凑足n个线性无关特征向量组成可逆P；“所有”保证不是只挑少了。',audit('enough_eigenvectors',order=total,count=count))
    if i==2:
        lam=nz(); order=random.randint(2,6)
        claim=random.choice([order,random.randint(1,order-1)])
        return judge(f'A={lam}E为{order}阶。特征值{lam}对应的特征空间维数是{claim}。',claim==order,
                     f'A−λE为零矩阵，核的维数为{order}。只有一个不同特征值也能对角化。',
                     audit('scalar_eigenspace',lam=lam,order=order,claim=claim))
    if i==3:
        lam=nz(); mu=random.choice([lam,lam+nz()]); A=[[lam,nz()],[0,mu]]
        return judge('这个实矩阵可以在实数域上对角化。\n'+mat(A),mu!=lam,
                     ('三角矩阵的两个对角元互异，给出两个不同实特征值。' if mu!=lam else
                      '重特征值对应的特征空间只有一维，缺少第二个独立方向。'),audit('diagonalizable_judge',A=A))
    if i==4:
        return matrix_choice('已给可逆P，求P⁻¹AP：\nA=\n'+mat(A)+'\nP=\n'+mat(P),np.diag(values),
                             'P两列是按顺序对应的特征向量，结果对角元按相同顺序排列。',audit('basis_change',A=A.tolist(),P=P.tolist()))
    if i==5:
        return choice(f'AP=P·diag({a},{b})。交换P的两列后，对角元应如何排列？',vec([b,a]),
                      [vec([a,b]),vec([a,a]),vec([b,b])],
                      '特征向量列换序，对应的特征值也必须同步换序。',audit('swap_eigen_order',values=values))
    if i==6:
        x,y=random.sample(range(2,10),2)
        y=random.choice([x,y])
        return judge(f'A=diag(1,{x})、B=diag({y},1)均为满秩矩阵。这两个矩阵相似。',x==y,
                     ('交换两个基向量就能把A变成B，因此相似。' if x==y else
                      '同秩只是必要条件。两矩阵的迹不同，因此不可能相似。'),audit('same_rank_similar_claim',x=x,y=y))
    # 同时考查复根、实根和重根，不能通过记住一个固定答案过关。
    k=nz()
    A,domain,why=random.choice([
        ([[a,-k],[k,a]],'仅复数域','共轭非实根在复数域互异，在实数域没有特征值'),
        ([[a,k],[0,b]],'两域均可','两个不同实根对应两个独立特征向量'),
        ([[a,k],[0,a]],'两域均不可','重根只有一个独立特征向量，扩大数域也无用'),
        ([[a,0],[0,a]],'两域均可','标量矩阵本身就是对角阵，重根不妨碍对角化'),
    ])
    delta=(A[0][0]-A[1][1])**2+4*A[0][1]*A[1][0]
    other=-delta if delta else 4*k*k
    labels=('仅复数域','两域均可','两域均不可')
    answers=[f'Δ={n(x)}，{label}' for x in (delta,other) for label in labels]
    return choice('求特征多项式的判别式Δ，并判断A在实、复数域能否对角化。\n'+mat(A),
                  f'Δ={n(delta)}，{domain}',answers,
                  f'Δ=(tr A)²−4det A={n(delta)}。{why}。',audit('diagonalization_domain',A=A))


def symmetric_matrix(i):
    a,b=nz(),nz()
    if i==8:
        # 带符号的置换阵覆盖镜像、旋转和坐标轮换，不能靠给原矩阵取负猜逆。
        order=random.choice([2,3])
        Q=np.eye(order,dtype=int)[random.sample(range(order),order)]*random.choices([-1,1],k=order)
        return matrix_choice('Q为下面的正交阵，求Q⁻¹：\n'+mat(Q),Q.T,
                             '列向量标准正交，QᵀQ=E，所以逆矩阵就是转置；取负不是通用求逆规则。',audit('inverse_matrix',A=Q.tolist()))
    if i==0:
        return integer('A的右上角是t，要使A实对称，t为多少？\n'+mat([[a,0],[b,nz()]]).replace(' 0|',' t|',1),b,
                       '实对称要求关于主对角线的对应元素相等：a₁₂=a₂₁。',audit('symmetric_parameter',b=b))
    if i==1:
        order=random.randint(2,5)
        if random.choice([True,False]):
            return integer(f'二阶实对称矩阵的特征多项式为λ²−({2*a})λ+t。t最大为多少？',a*a,
                           f'特征值均为实数，故判别式{4*a*a}−4t≥0。取A=({a})E时等号成立。',
                           audit('real_spectrum_bound',trace=2*a),fill=True)
        return choice(f'对于{order}阶实对称矩阵，其特征值一定满足哪一项？','全部为实数',
                      ['必全为正数','必互不相同','必全为整数'],
                      '谱定理保证实特征值；正负、是否重复、是否为整数都另当别论。',audit('symmetric_real_spectrum',order=order))
    if i==2:
        values=random.sample(range(-4,5),2)
        if random.choice([True,False]):
            p,q=random.randint(1,4),random.randint(1,4)
            return integer(f'实对称阵的单位特征向量α、β对应不同特征值{values[0]}、{values[1]}。'
                           f'求‖{p}α+{q}β‖²。',p*p+q*q,
                           f'不同特征值对应的方向正交，交叉项为0。单位向量的范数为1，结果为{p}²+{q}²。',
                           audit('orthogonal_sum_norm',values=values,p=p,q=q),fill=True)
        return integer(f'A实对称，α、β分别对应不同特征值{values[0]}、{values[1]}，则αᵀβ是多少？',0,
                       '不同特征值的特征向量正交，内积为0，但向量本身均非零。',audit('distinct_symmetric_dot',values=values))
    if i==3:
        if random.choice([True,False]):
            v=[b,nz()]
            return integer(f'A=({a})E。同一特征空间内u=(1,0)，v={vec(v)}。若v−ku与u正交，求k。',b,
                           f'要使uᵀ(v−ku)=0，须取k=(uᵀv)/(uᵀu)={b}。再单位化即可作为正交阵的列。',
                           audit('projection_coefficient',u=v,v=[1,0]),fill=True)
        return choice(f'A={a}E，v₁=(1,{b})，v₂=(0,1)。要作为正交对角化Q的列，应怎样处理？','先正交化，再单位化',
                      ['原样直接放入Q','只把两个向量相加','把Q的行列式强制改为1'],
                      '同一特征值内可任取基，但给定基可能不正交；标准正交化后才满足QᵀQ=E。',audit('orthonormalize_needed',vectors=[[1,b],[0,1]]))
    if i==4:
        A=[[a,b],[b,a]]; diagonal=np.diag([a+b,a-b])
        return matrix_choice('Q的列依次为(1,1)/√2、(1,−1)/√2，求QᵀAQ：\nA=\n'+mat(A),diagonal,
                             '沿(1,1)方向的特征值为a+b，沿(1,−1)为a−b，单位化不改特征值。',audit('symmetric_diagonal',a=a,b=b))
    if i==5:
        order=random.randint(2,5); repeat=random.randint(1,order)
        return integer(f'A为{order}阶实对称矩阵，特征值λ的代数重数为{repeat}。对应特征空间维数是多少？',repeat,
                       '实对称矩阵必可对角化，因此每个特征值的几何重数等于代数重数。',audit('symmetric_multiplicity',order=order,repeat=repeat))
    if i==6:
        values=[random.randint(-4,4) for _ in range(3)]
        return integer('实对称A的全部特征值按重数为'+vec(values)+'，求tr(A)。',sum(values),
                       '重复特征值也按其重数计入求和。',audit('trace_from_eigen',values=values))
    A=[[a,0],[0,abs(b)]]
    return judge('下面的实对称矩阵A正定。\n'+mat(A),a>0,
                 ('对角元都是正数，任意非零向量的二次型值都大于0。' if a>0 else
                  '取x=(1,0)时二次型为负值。对称性本身不能保证正定。'),audit('positive_judge',A=A))


def matrix_power(i):
    a,b=nz(-3,3),nz(-3,3); power=random.randint(2,4)
    if i==0:
        return matrix_choice(f'求A^{power}：\nA=\n'+mat([[a,0],[0,b]]),np.diag([a**power,b**power]),
                             '对角阵的幂是各对角元取幂；这不是一般矩阵的逐元素幂规则。',audit('power_matrix',A=[[a,0],[0,b]],power=power))
    if i==1:
        link=random.choice([0,b])
        A=[[0,a,nz()],[0,0,link],[0,0,0]]
        return matrix_choice('求严格上三角矩阵N的平方：\nN=\n'+mat(A),[[0,0,a*link],[0,0,0],[0,0,0]],
                             f'N²只有第1行第3列可能非零，该项为({a})×({link})={a*link}。N³才一定为零。',
                             audit('power_matrix',A=A,power=2))
    if i==2:
        return integer(f'Aα={a}α，α≠0，则A^{power}α=μα中的μ是多少？',a**power,
                       '沿特征方向反复作用，每次乘同一个λ，所以系数为λ^k。',audit('eigen_power',lam=a,power=power))
    if i==3:
        k=power+random.randint(2,6)
        if random.choice([True,False]):
            A=[[1,a],[0,0]]
            return integer(f'已知A²=A。求A^{k}的第1行第2列元素。\nA=\n'+mat(A),a,
                           f'每次把A²换成A，最终A^{k}=A。读取右上角元素{a}。',
                           audit('power_entry',A=A,power=k,row=0,col=1),fill=True)
        return choice(f'对任意满足A²=A的方阵，k={k}。Aᵏ恒等于什么？','A',
                      ['kA','零矩阵','必为单位阵'], '幂等关系不断代入，所有正整数次幂都等于A，不要求A=E。',audit('idempotent',power=k))
    if i==4:
        A=[[1,a],[0,1]]; v=[b,nz()]; out=np.array(A)@v
        return integer('状态递推vₙ₊₁=Avₙ，求下一步第一分量：\nA=\n'+mat(A)+'\nvₙ='+vec(v),out[0],
                       '下一步状态用矩阵乘当前列向量；第一分量来自A第一行与vₙ的内积。',audit('recurrence',A=A,v=v))
    if i==5:
        steps=random.randint(2,8)
        if random.randrange(3):
            v=[random.randint(1,30),random.randint(1,30)]
            return integer(f'非负方阵M每列和为1。初始人数列向量为{vec(v)}ᵀ，按x→Mx转移{steps}次后，分量和是多少？',
                           sum(v),f'每列和为1，总量保持不变。初始总量为{v[0]}+{v[1]}={sum(v)}。',
                           audit('transfer_mass',v=v,steps=steps),fill=True)
        return integer(f'非负矩阵M每列和为1，初始概率列向量分量和为1。连续转移{steps}次后分量和是多少？',1,
                       '1ᵀM=1ᵀ，所以每一步都保持概率总和，不必知道具体转移次数。',audit('markov_mass',steps=steps),fill=True)
    if i==6:
        A,values,P=similar_pair(); r,c=random.randrange(2),random.randrange(2); result=np.linalg.matrix_power(A,power)
        return integer(f'A=PΛP⁻¹，求A^{power}的({r+1},{c+1})元素：\nA=\n'+mat(A),result[r,c],
                       '可直接连乘，也可把Λ对角元取幂后再换回原基；不能漏掉P和P⁻¹。',audit('power_entry',A=A.tolist(),power=power,row=r,col=c))
    trace,det=a+b,a*b
    return integer(f'A为2阶，特征多项式为λ²−({trace})λ+({det})。A²−({trace})A=cE，求c。',-det,
                   '由特征多项式代入A得到A²−tr(A)A+det(A)E=O，移项注意负号。',audit('ch_coefficient',trace=trace,det=det))


def eigen_comprehensive(i):
    lam=nz(-3,3); mu=lam+nz()
    if i in (0,1,6):
        # 重根阶数和非零上对角元共同决定若尔当块的个数。
        multiplicity=random.choice([2,3])
        dimension=random.randint(1,multiplicity)
        values=[lam] if multiplicity==3 else [lam,mu]
        A=[[lam,0,0],[0,lam,0],[0,0,values[-1]]]
        for j in range(multiplicity-dimension):
            A[j][j+1]=nz(-3,3)
        why=(f'{lam}是{multiplicity}重根。A−({lam})E的秩为{3-dimension}，'
             f'所以对应特征空间维数为3−{3-dimension}={dimension}。')
        if i==0:
            return integer(f'求A对应λ={lam}的特征空间维数：\n'+mat(A),dimension,why,
                           audit('geometric_multiplicity',A=A,lam=lam),fill=True)
        if i==1:
            total=dimension+3-multiplicity
            if multiplicity==2:
                why+=f'另一个单根{mu}贡献1个独立方向，共{total}个。'
            return integer('最多能从A的特征向量中选出几个线性无关的向量？\n'+mat(A),total,why,
                           audit('total_eigendirections',A=A,values=values),fill=True)
        pairs=[vec([m,d]) for m in range(1,4) for d in range(1,m+1)]
        return choice(f'对A的特征值λ={lam}，(代数重数,几何重数)为？\n'+mat(A),
                      vec([multiplicity,dimension]),pairs,why,audit('multiplicities',A=A,lam=lam))
    if i==2:
        k=random.randint(2,4); J=[[lam,1],[0,lam]]
        return integer(f'求若尔当块J^{k}的(1,2)元素：\nJ=\n'+mat(J),k*lam**(k-1),
                       '写J=λE+N，N²=O；二项式只余λ^kE+kλ^(k−1)N。',audit('power_entry',A=J,power=k,row=0,col=1))
    if i==3:
        size=random.randint(1,3); A=np.eye(3,dtype=int)*lam
        for j in range(size-1): A[j,j+1]=1
        return integer('这个A的最小多项式次数是多少？\n'+mat(A),size,
                       '只有特征值λ，(A−λE)的最小归零幂等于最大若尔当块大小。',audit('minimal_shift_degree',A=A.tolist(),lam=lam))
    if i==4:
        B,_,_=similar_pair(); trace=int(np.trace(B)); det=round(np.linalg.det(B))
        return matrix_choice(f'利用凯莱—哈密顿定理，求A²−({trace})A：\nA=\n'+mat(B),-det*np.eye(2,dtype=int),
                             '二阶特征多项式代入矩阵为0，因此结果为−det(A)E。',audit('ch_matrix',A=B.tolist()))
    if i==5:
        size=random.randint(2,4); N=np.zeros((size,size),dtype=int)
        for j in range(size-1): N[j,j+1]=nz(-2,2)
        return integer('求幂零指数：最小正整数k使Nᵏ=O。\nN=\n'+mat(N),size,
                       '非零上次对角线连成长度n的链，N^(n−1)仍非零，N^n才为0。',audit('nilpotent_index',A=N.tolist()))
    repeat=random.choice([False,True]); exponent=2 if repeat else 1
    return judge(f'复数域上，最小多项式m(t)=(t−({lam}))^{exponent}(t−({mu}))的矩阵可对角化。',not repeat,
                 '在分裂域上，可对角化等价于最小多项式无重根；不要把“特征多项式有重根”混为一谈。',
                 audit('squarefree_minimal',lam=lam,mu=mu,exponent=exponent))


BUILDERS={'eigenvalue':eigenvalue,'diagonalization':diagonalization,'symmetric_matrix':symmetric_matrix,
          'matrix_power':matrix_power,'eigen_comprehensive':eigen_comprehensive}
