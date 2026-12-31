"""第16–20章：二次型、正定性、投影与正交坐标。"""
from fractions import Fraction
import random
import numpy as np
from .common import (number as n, matrix as mat, vector as vec, nz, invertible,
                     integer, choice, judge, matrix_choice, pair_choice, audit)

SPECS={
 'quadratic':[('cross','交叉项折半','compute'),('value','二次型取值','compute'),
              ('rank','二次型秩','compute'),('inertia','正惯性指数','reason'),
              ('congruence','合同变换','apply'),('symmetric_part','非对称表示的对称化','reason'),
              ('rank_preserve','合同保持秩','concept'),('sign_example','用向量检验符号','apply')],
 'quadratic_standard':[('complete_square','配方后的系数','compute'),('spectral','谱与标准形','compute'),
                       ('normal_inertia','规范形惯性','reason'),('rank_preserve','标准形非零项','reason'),
                       ('variable_change','换元后的系数','apply'),('normalized','尺度归一','apply'),
                       ('congruent_class','惯性判合同','reason'),('standard_normal','标准形与规范形区别','concept')],
 'positive_definite':[('sylvester','二阶顺序主子式','compute'),('eigen_sign','谱符号条件','reason'),
                      ('parameter','正定参数范围','apply'),('det_counter','只看行列式的反例','reason'),
                      ('diagonal_counter','正对角元的反例','reason'),('gram','Gram矩阵与满列秩','apply'),
                      ('energy','正定能量值','compute'),('classification','五类符号判定','reason'),
                      ('definition','任意非零与存在正值','reason')],
 'orthogonality':[('dot','内积','compute'),('norm','范数平方','compute'),
                  ('projection','投影系数','apply'),('gram_schmidt','施密特残量','compute'),
                  ('independence','正交组与零向量','reason'),('distance','距离平方','apply'),
                  ('angle','夹角类型','reason'),('residual','投影残量正交','reason')],
 'orthogonal_transform':[('test','检验正交阵','reason'),('determinant','旋转与镜像定向','compute'),
                         ('length','长度保持','concept'),('inner','内积保持','compute'),
                         ('quadratic_change','正交合同','apply'),('reflection','镜像坐标','apply'),
                         ('coordinates','正交基坐标','compute'),('composition','先后变换合成','apply')],
}


def signed_orthogonal():
    return np.array(random.choice([[[1,0],[0,1]],[[0,-1],[1,0]],
                                   [[-1,0],[0,1]],[[0,1],[1,0]],[[1,0],[0,-1]]]))


def quadratic(i):
    a,b,c=nz(),nz(),nz(); A=np.array([[a,b],[b,c]])
    if i==0:
        return integer(f'f={a}x₁²+({2*b})x₁x₂+({c})x₂²。对称矩阵的a₁₂为多少？',b,
                       'x₁x₂同时来自a₁₂与a₂₁，两者相等，因此交叉项系数折半。',audit('cross_entry',coefficient=2*b))
    if i==1:
        v=[nz(-2,2),nz(-2,2)]; value=int(np.array(v)@A@v)
        return integer('求f(x)=xᵀAx在x='+vec(v)+'处的值：\nA=\n'+mat(A),value,
                       '展开为a₁₁x₁²+2a₁₂x₁x₂+a₂₂x₂²，注意交叉项不能漏掉2。',audit('quadratic_value',A=A.tolist(),v=v))
    if i==2:
        weights=[random.choice([0,nz()]) for _ in range(3)]
        return integer('二次型的标准形系数为'+vec(weights)+'，其秩为多少？',sum(x!=0 for x in weights),
                       '二次型的秩等于标准形中非零平方项个数，不是正项个数。',audit('diagonal_rank',values=weights))
    if i==3:
        weights=[random.randint(-3,3) for _ in range(3)]
        return integer('实二次型已化成对角系数'+vec(weights)+'，求正惯性指数。',sum(x>0 for x in weights),
                       '只数严格大于0的平方项系数，0不算正项。',audit('positive_inertia',values=weights))
    if i==4:
        C=invertible(); B=C.T@A@C
        return matrix_choice('作可逆换元x=Cy，求新二次型矩阵：\nA=\n'+mat(A)+'\nC=\n'+mat(C),B,
                             'xᵀAx=yᵀ(CᵀAC)y，是合同CᵀAC，不是相似C⁻¹AC。',audit('congruence',A=A.tolist(),C=C.tolist()))
    if i==5:
        off=nz(); B=[[a,b],[2*off-b,c]]; S=[[a,off],[off,c]]
        return matrix_choice('B未必对称。按对称矩阵约定，xᵀBx应对应哪个A？\nB=\n'+mat(B),S,
                             '反对称部分对xᵀBx贡献为0，取A=(B+Bᵀ)/2。',audit('symmetric_part',B=B))
    if i==6:
        r=random.randint(0,4); order=max(2,r)
        return integer(f'{order}阶实对称A的秩为{r}，C可逆。CᵀAC的秩是多少？',r,
                       '左右乘可逆矩阵不改变秩；可逆换元也保持正负惯性指数。',audit('unchanged_rank',rank=r))
    A=[[abs(a),0],[0,-abs(c)]]; v=[random.choice([0,nz()]),nz()]; value=int(np.array(v)@A@v)
    return integer('检验具体方向，计算xᵀAx：\nA=\n'+mat(A)+'\nx='+vec(v),value,
                   '不定二次型的不同方向可能取不同符号；先代入指定向量再判断数值。',audit('quadratic_value',A=A,v=v))


def quadratic_standard(i):
    a,b,c=nz(-3,3),nz(-3,3),nz(-3,3)
    if i==0:
        last=a*b*b+c
        return integer(f'f={a}x²+({2*a*b})xy+({last})y²，配成{a}(x+({b})y)²+dy²，求d。',c,
                       f'平方项展开已有{a*b*b}y²，因此剩余系数为{last}−({a*b*b})={c}。',audit('complete_square',a=a,cross=2*a*b,last=last))
    if i==1:
        A=[[a,b],[b,a]]; values=[a+b,a-b]
        return choice('沿单位方向(1,1)/√2、(1,−1)/√2换元，标准形的平方项系数依次为？\nA=\n'+mat(A),vec(values),
                      [vec([a,b]),vec([a-b,a+b]),vec([a+b+1,a-b]),vec([a+b,a+b]),vec([a-b,a-b])],
                      '正交标准形系数是对应特征值，且次序与列方向一致。',audit('symmetric_diagonal_values',a=a,b=b))
    if i==2:
        values=[random.randint(-3,3) for _ in range(3)]; pos=sum(x>0 for x in values); neg=sum(x<0 for x in values)
        return pair_choice('标准形对角系数为'+vec(values)+'。规范形中(+1项数,−1项数)为？',[pos,neg],
                           '可逆尺度换元把非零系数归一为±1，正负个数不会改变。',audit('inertia_pair',values=values))
    if i==3:
        values=[random.randint(-2,2) for _ in range(4)]
        return integer('标准形有4个平方项，系数依次为'+vec(values)+'。原二次型秩是多少？',sum(x!=0 for x in values),
                       '标准形中系数为0的项不贡献秩，其余项每项贡献1。',audit('diagonal_rank',values=values))
    if i==4:
        A=[[a,b],[b,c]]; C=[[1,nz(-2,2)],[0,1]]; B=np.array(C).T@A@C
        return integer('换元x=Cy后，y₂²的系数是多少？\nA=\n'+mat(A)+'\nC=\n'+mat(C),B[1,1],
                       '先求CᵀAC，再取(2,2)元素；交叉项仍需按对称矩阵处理。',audit('congruence_entry',A=A,C=C,row=1,col=1))
    if i==5:
        p,q=random.randint(2,5),random.randint(2,5)
        return choice(f'f={p*p}x²−{q*q}y²，令u={p}x、v={q}y，规范形是什么？','u²−v²',
                      ['u²+v²','−u²−v²',f'{p}u²−{q}v²'],
                      '按绝对系数的平方根缩放坐标，符号保留；此换元可逆但一般不正交。',audit('normalized_form',p=p,q=q))
    if i==6:
        values=[abs(a),-abs(b),0]; other=random.choice([[1,-1,0],[1,1,0]])
        return judge('两个实二次型的标准形系数分别为'+vec(values)+'与'+vec(other)+'，它们合同。',other[1]<0,
                     '实二次型合同当且仅当正、负、零惯性指数相同；系数大小不必相同。',audit('congruent_diagonals',left=values,right=other))
    p,q=random.randint(2,5),random.randint(2,5)
    if random.choice([True,False]):
        values=random.choices([-p,-1,0,1,q],k=4)
        count=sum(abs(x)>1 for x in values)
        return integer('实二次型标准形的系数依次为'+vec(values)+'。逐项缩放成规范形时，至少几个变量需要缩放？',
                       count,'实规范形只含0、1、−1三类系数。只需缩放绝对值大于1的那几项。',
                       audit('normal_rescalings',values=values),fill=True)
    return choice(f'f={p}y₁²−{q}y₂²，目前属于哪一种形式？','是标准形，但不是规范形',
                  ['已经是规范形','有交叉项，不是标准形','只有系数都为正才是标准形'],
                  '标准形只要求无交叉项；规范形还要求非零系数为±1。',audit('standard_not_normal',p=p,q=q))


def positive_definite(i):
    a,b=abs(nz()),nz()
    if i==8:
        first=random.choice([a,-a]); A=[[first,0],[0,abs(b)]]; k=nz()
        return judge(f'f(x)=xᵀAx，已知f(0,{k})={abs(b)*k*k}>0。对下列A，任意非零x均满足f(x)>0。\nA=\n'+mat(A),first>0,
                     '只检查一个方向不够。'+('两个平方项系数都为正，非零向量至少有一个分量非零。' if first>0 else
                     f'取x=(1,0)得到{first}，已经找到反例。'),audit('positive_judge',A=A))
    if i==0:
        k=random.choice([-2,-1,0,1,2,3]); A=[[1,b],[b,b*b+k]]
        return integer('用顺序主子式法，求第二个顺序主子式D₂：\nA=\n'+mat(A),k,
                       f'D₁=1>0，D₂=det(A)={k}；两个都严格为正才正定。',audit('det',A=A))
    if i==1:
        vals=[random.choice([-3,0,1,2,4]) for _ in range(3)]
        return judge('实对称矩阵的全部特征值是'+vec(vals)+'，该矩阵正定。',all(x>0 for x in vals),
                     '实对称矩阵正定等价于所有特征值严格大于0，不能把0当成正数。',audit('positive_eigen_judge',values=vals))
    if i==2:
        threshold=a*b*b; off=a*b
        return choice(f'A=[{a},{off};{off},t]为实对称矩阵。正定需要t满足？',f't > {threshold}',
                      [f't ≥ {threshold}',f't < {threshold}','任意实数t'],
                      f'D₁={a}>0，D₂={a}t−{off*off}>0，所以t>{threshold}；等号只有半正定。',audit('pd_parameter',a=a,off=off))
    if i==3:
        sign=random.choice([-1,1])
        vals=[sign*a,sign*abs(b),random.randint(1,4)]
        random.shuffle(vals)
        A=np.diag(vals).tolist()
        return judge('已知det(A)>0。下面这个矩阵A正定。\n'+mat(A),sign>0,
                     '行列式为正不能单独证明正定。'+('这里三个特征值都为正。' if sign>0 else
                      '这里有两个负特征值，相乘仍为正。'),audit('positive_judge',A=A))
    if i==4:
        off=random.choice([-1,1])*random.choice([random.randrange(a),a+random.randint(0,3)])
        A=[[a,off],[off,a]]; det=a*a-off*off
        return judge('下列矩阵的对角元均为正。该矩阵正定。\n'+mat(A),det>0,
                     f'第一顺序主子式为{a}，第二顺序主子式为{det}。两者必须都严格大于0才正定。',audit('positive_judge',A=A))
    if i==5:
        X=invertible(); full=random.choice([True,False])
        if not full: X[:,1]=nz(-2,2)*X[:,0]
        return judge('令A=XᵀX，下面的X使A正定。\nX=\n'+mat(X),full,
                     'xᵀXᵀXx=‖Xx‖²，只有X满列秩时，所有非零x都严格取正。',audit('gram_positive',X=X.tolist()))
    if i==6:
        X=invertible(); A=X.T@X; v=[nz(-2,2),nz(-2,2)]; value=int(np.array(v)@A@v)
        return integer('正定能量f=xᵀAx。求给定状态的能量：\nA=\n'+mat(A)+'\nx='+vec(v),value,
                       '代入指定非零状态得到正数；正定是“所有非零状态”严格为正。',audit('quadratic_value',A=A.tolist(),v=v))
    kind=random.randrange(5); p,q=random.randint(1,4),random.randint(1,4)
    ds=[[p,q],[-p,-q],[p,0],[-p,0],[p,-q]][kind]; P=invertible(); A=P.T@np.diag(ds)@P
    labels=['正定','负定','半正定但不正定','半负定但不负定','不定']
    return choice('对非零实对称矩阵A作符号分类：\n'+mat(A),labels[kind],
                  [x for x in labels if x!=labels[kind]],
                  '判断正负与零方向：全正/全负为定型，有零方向为半定，正负兼有为不定。',audit('definiteness',A=A.tolist()))


def orthogonality(i):
    u=[random.randint(-3,3) for _ in range(3)]; v=[nz(-3,3) for _ in range(3)]
    if i==0:
        return integer('求αᵀβ：\nα='+vec(u)+'，β='+vec(v),int(np.dot(u,v)),
                       '各坐标对应相乘再相加，不是各自分量先求和再相乘。',audit('dot',u=u,v=v))
    if i==1:
        return integer('求范数平方‖α‖²，α='+vec(v),int(np.dot(v,v)),
                       '范数平方等于自身内积，各分量平方相加；题目不要求再开平方。',audit('dot',u=v,v=v))
    if i==2:
        value=Fraction(int(np.dot(u,v)),int(np.dot(v,v)))
        return choice('将α投影到β方向，projβ(α)=cβ，求c：\nα='+vec(u)+'，β='+vec(v),n(value),
                      [n(value+1),n(value-1),n(value+2)],
                      '投影系数c=(αᵀβ)/(βᵀβ)，分母是被投影方向β的范数平方。',audit('projection_coefficient',u=u,v=v))
    if i==3:
        a,b,c=nz(),nz(),nz(); u=[1,1,0]; v=[a+b,a-b,c]; residual=[b,-b,c]
        correct=vec(residual); wrong=[vec(v),vec([a,a,0]),vec([b,b,c])]
        return choice('施密特第二步：β₂=α₂−projα₁(α₂)，求β₂。\nα₁='+vec(u)+'，α₂='+vec(v),correct,wrong,
                      f'投影系数为{a}，减去({a},{a},0)后得到{correct}，与α₁内积为0。',audit('gram_schmidt',u=u,v=v))
    if i==4:
        include_zero=random.choice([False,True]); vectors=[[nz(),0],[0,nz()]]
        if include_zero: vectors[1]=[0,0]
        return judge('这组两两正交的向量必线性无关：\n'+','.join(map(vec,vectors)),not include_zero,
                     '两两正交还需每个向量非零；零向量虽然与所有向量正交，却破坏无关性。',audit('vectors_independent',vectors=vectors))
    if i==5:
        delta=np.array(u)-v
        return integer('求两点间距离的平方：\nP='+vec(u)+'，Q='+vec(v),int(delta@delta),
                       '先做坐标差，再求各差分量平方之和；距离平方无须开根号。',audit('distance_squared',u=u,v=v))
    if i==6:
        a=random.randint(-3,3); b=nz(); labels=['锐角','直角','钝角','夹角未定义']; correct=labels[0 if a>0 else 1 if a==0 else 2]
        if random.choice([True,False]):
            return integer(f'向量(1,{a})与(t,{b})的夹角为直角。求t。',-a*b,
                           f'两个非零向量的内积为0，所以t+({a})×({b})=0。',
                           audit('right_angle_parameter',a=a,b=b),fill=True)
        return choice(f'非零向量α=(1,0)、β=({a},{b})，夹角属于哪类？',correct,
                      [x for x in labels if x!=correct], '内积正/零/负分别对应锐角/直角/钝角，两个向量均非零。',audit('angle_type',u=[1,0],v=[a,b]))
    a,b=nz(),nz(); residual=[0,b]; candidate=[random.choice([0,a]),b]; yes=candidate[0]==0
    return judge(f'α=({a},{b})投影到x轴后，以下是正交残量：r={vec(candidate)}。',yes,
                 '投影为(a,0)，残量为(0,b)，必须与x轴方向(1,0)正交。',audit('axis_residual',u=[a,b],candidate=candidate))


def orthogonal_transform(i):
    Q=signed_orthogonal(); u=[nz(),nz()]; v=[nz(),nz()]
    if i==0:
        yes=random.choice([True,False]); A=Q.copy()
        if not yes: A[:,0]*=2
        return judge('Q是正交矩阵：\n'+mat(A),yes,
                     '检查QᵀQ=E；只有列向量正交还不够，还必须单位长度。',audit('orthogonal_judge',Q=A.tolist()))
    if i==1:
        return integer('求这个正交矩阵的行列式，区分旋转与镜像：\n'+mat(Q),round(np.linalg.det(Q)),
                       '正交矩阵行列式为±1；+1保定向，−1反定向，不能一律填1。',audit('det',A=Q.tolist()))
    if i==2:
        norm=int(np.dot(u,u))
        return integer(f'Q正交，已知‖x‖²={norm}。令y=Qx，求‖y‖²。',norm,
                       '‖Qx‖²=xᵀQᵀQx=xᵀx，保持长度，也保持长度平方。',audit('preserved_norm',norm=norm))
    if i==3:
        return integer('Q为下面正交阵，求(Qα)ᵀ(Qβ)：\nQ=\n'+mat(Q)+'\nα='+vec(u)+'，β='+vec(v),int(np.dot(u,v)),
                       '由QᵀQ=E，变换后的内积等于原内积，无须重复算两次向量变换。',audit('orthogonal_inner',Q=Q.tolist(),u=u,v=v))
    if i==4:
        a,b,c=nz(),nz(),nz(); A=np.array([[a,b],[b,c]])
        return matrix_choice('x=Qy，求二次型在y坐标下的矩阵：\nA=\n'+mat(A)+'\nQ=\n'+mat(Q),Q.T@A@Q,
                             '新矩阵是QᵀAQ；Q正交时这同时是相似与合同变换。',audit('congruence',A=A.tolist(),C=Q.tolist()))
    if i==5:
        return pair_choice('关于过原点的x轴镜像，点'+vec(u)+'变成什么？',[u[0],-u[1]],
                           '镜像矩阵diag(1,−1)，第一坐标保持，第二坐标反号。',audit('reflection',u=u))
    if i==6:
        x=(Q@u).tolist()
        return pair_choice('Q的列为标准正交基。x=Qy，求y：\nQ=\n'+mat(Q)+'\nx='+vec(x),u,
                           '用Q⁻¹=Qᵀ，故新基坐标y=Qᵀx，注意不要再乘Q。',audit('orthogonal_coordinates',Q=Q.tolist(),x=x))
    # 四种镜像和两种转向，交换执行顺序会改变结果。
    k=random.choice([-1,1])
    Q1=np.array([[0,-k],[k,0]])
    Q2=random.choice([-1,1])*random.choice([np.diag([1,-1]),np.array([[0,1],[1,0]])])
    if random.choice([True,False]):
        Q1,Q2=Q2,Q1
    product=Q2@Q1
    return matrix_choice('先施加Q₁，再施加Q₂，合成矩阵是什么？\nQ₁=\n'+mat(Q1)+'\nQ₂=\n'+mat(Q2),product,
                         '列向量先受右边矩阵作用，最终x↦Q₂(Q₁x)，因此合成为Q₂Q₁。',audit('compose',first=Q1.tolist(),second=Q2.tolist()))


BUILDERS={'quadratic':quadratic,'quadratic_standard':quadratic_standard,'positive_definite':positive_definite,
          'orthogonality':orthogonality,'orthogonal_transform':orthogonal_transform}
