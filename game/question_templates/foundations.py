"""第1–5章：每章八个可参数化的不同考点。"""
import random
import numpy as np
from .common import (number as n, matrix as mat, nz, det2, invertible,
                     integer, choice, judge, matrix_choice, audit)

SPECS = {
    'det_basic': [('det_2x2','二阶计算','compute'), ('det_triangular','三角行列式','compute'),
                  ('det_zero','退化与零行列式','reason'), ('det_parameter','反求参数','apply'),
                  ('det_area','面积与方向','apply'), ('det_definition','定义与阶数','concept'),
                  ('det_unit','数乘单位阵','compute'), ('det_3x3','三阶展开','compute')],
    'det_props': [('swap','交换行','compute'), ('scale_row','单行倍乘','compute'),
                  ('row_add','行倍加','reason'), ('transpose','转置不变','concept'),
                  ('scalar_all','整阵数乘','compute'), ('product','乘积行列式','compute'),
                  ('singular_rows','比例行','reason'), ('block_triangle','三角化求值','apply')],
    'det_expand': [('cofactor','余子式符号','compute'), ('expand_value','按行展开','compute'),
                   ('cramer_condition','克拉默条件','reason'), ('cramer_ratio','行列式比值','compute'),
                   ('replace_column','替换列','apply'), ('cross_row','异行代数余子式','concept'),
                   ('sparse_expand','稀疏列展开','compute'), ('cofactor_matrix','伴随矩阵','apply')],
    'matrix_ops': [('add','加法与数乘','compute'), ('product_entry','行乘列','compute'),
                   ('transpose','转置反序','compute'), ('dimensions','乘积维数','reason'),
                   ('noncommute','不可交换反例','reason'), ('zero_product','零因子反例','reason'),
                   ('power','矩阵平方','compute'), ('scalar_transpose','数乘与转置','apply')],
    'matrix_inverse': [('inverse_entry','求逆元素','compute'), ('inverse_product','乘积逆序','reason'),
                       ('transpose_inverse','转置与求逆','compute'), ('left_equation','左系数方程','apply'),
                       ('right_equation','右系数方程','apply'), ('two_sided','双侧矩阵方程','apply'),
                       ('invertible_parameter','可逆参数','reason'), ('adjugate','伴随矩阵','compute')],
}


def det_basic(i):
    a, b, c, d = [random.randint(-4, 4) for _ in range(4)]
    A = [[a, b], [c, d]]
    if i == 0:
        return integer('计算 det(A)：\n' + mat(A), det2(A),
                       f'det(A)=ad−bc={a}×{d}−{b}×{c}={det2(A)}。', audit('det', A=A))
    if i == 1:
        ds = [nz() for _ in range(3)]
        A = [[ds[0], a, b], [0, ds[1], c], [0, 0, ds[2]]]
        return integer('三角矩阵的行列式是多少？\n' + mat(A), np.prod(ds),
                       '三角行列式取主对角线之积，不把非对角元素相乘。', audit('det', A=A))
    if i == 2:
        k = nz(); A = [[a, nz()], [0, 0]]; A[1] = [k*x for x in A[0]]
        return integer('两条边方向成比例，变换后面积因子 det(A) 为多少？\n' + mat(A), 0,
                       f'第二行是第一行的{k}倍，行相关，因此行列式为0。', audit('det', A=A))
    if i == 3:
        d = nz(); t = random.randint(-5, 5); target = t*d-b*c
        return integer(f'A的左上角为t。若 det(A)={target}，求t：\n' + mat([[0,b],[c,d]]).replace('|0 ', '|t ', 1), t,
                       f'{d}t−({b})×({c})={target}，解得t={t}。', audit('det_parameter', b=b,c=c,d=d,target=target))
    if i == 4:
        A = [[nz(), a], [0, nz()]]
        return integer('两列向量张成平行四边形，面积是多少？\n' + mat(A), abs(det2(A)),
                       '面积是行列式的绝对值；负号只表示定向改变。', audit('area', A=A))
    if i == 5:
        rows = random.randint(2, 4); cols = rows + random.randint(1, 3)
        if random.choice([True,False]):
            base=random.randint(1,6)
            return integer(f'A有{rows}行、t+{base}列。若det(A)有定义，整数t为多少？',rows-base,
                           f'行列式要求行列数相等，所以t+{base}={rows}，得t={rows-base}。',
                           audit('square_parameter',rows=rows,base=base),fill=True)
        return choice(f'A是{rows}×{cols}矩阵。det(A)的普通方阵行列式如何理解？', '未定义',
                      ['一定为0','等于元素之和','一定为1'], '普通行列式只对方阵定义，非方阵不是“行列式等于0”。', audit('non_square', rows=rows,cols=cols))
    if i == 6:
        order, k = random.randint(2, 4), nz(-3,3)
        return integer(f'E是{order}阶单位阵，求det({n(k)}E)。', k**order,
                       f'每个对角元都是{k}，乘{order}次得{k**order}。', audit('scalar_identity', order=order,k=k))
    A = [[a,b,0],[0,nz(),c],[nz(),0,nz()]]
    val = A[0][0]*A[1][1]*A[2][2]+A[0][1]*A[1][2]*A[2][0]
    return integer('按含零较多的行展开，求det(A)：\n'+mat(A), val,
                   '按第一行展开，保留下的两项为a₁₁a₂₂a₃₃+a₁₂a₂₃a₃₁。', audit('det', A=A))


def det_props(i):
    D, k = nz(-9,9), nz(-3,3)
    if i == 0:
        swaps=random.randint(1,4); value=(-1)**swaps*D
        return integer(f'det(A)={D}。连续交换两行共{swaps}次后，det(B)=？', value,
                       '每交换一次变号，交换偶数次恢复原符号。', audit('det_swaps', D=D,swaps=swaps))
    if i == 1:
        return integer(f'det(A)={D}，只将第2行乘{k}，求新行列式。', D*k,
                       f'只改变一行，行列式只乘一次{k}。', audit('row_scale',D=D,k=k))
    if i == 2:
        return integer(f'det(A)={D}。第1行加上第2行的{k}倍后，求行列式。', D,
                       '一行的倍数加到另一行，行列式不变。', audit('row_add',D=D,k=k))
    if i == 3:
        return integer(f'det(A)={D}，求det(Aᵀ)。', D, '行列互换不改变行列式。', audit('transpose_det',D=D))
    if i == 4:
        order=random.randint(2,4)
        return integer(f'A为{order}阶，det(A)={D}，求det({n(k)}A)。', k**order*D,
                       f'全部{order}行都乘{k}，因子是{k}^{order}，不是只乘{k}。', audit('scalar_det',D=D,k=k,order=order))
    if i == 5:
        E=nz(-6,6)
        return integer(f'A、B同阶，det(A)={D}、det(B)={E}，求det(AB)。',D*E,
                       '同阶方阵满足det(AB)=det(A)det(B)。',audit('product_det',D=D,E=E))
    if i == 6:
        a,b=nz(),nz()
        delta=random.choice([0,nz(-2,2)])
        A=[[a,b],[k*a,k*b+delta]]
        why=(f'第二行减去第一行的{k}倍，得到(0,{delta})。'
             f'行列式为{a*delta}，'+('矩阵可逆。' if delta else '两行成比例，矩阵不可逆。'))
        return judge('下面矩阵可逆。\n'+mat(A),delta!=0,why,audit('invertible_judge',A=A))
    ds=[nz(-3,3) for _ in range(3)]; A=[[ds[0],k,D],[0,ds[1],k],[0,0,ds[2]]]
    return integer('把“非零元很多”与可逆性分开，求det(A)：\n'+mat(A),np.prod(ds),
                   '上三角矩阵只取对角元之积，右上角不会额外贡献乘积。',audit('det',A=A))


def det_expand(i):
    a,b,c,d=[nz(-3,3) for _ in range(4)]
    if i == 0:
        row,col=random.randint(1,3),random.randint(1,3); minor=random.randint(-8,8)
        return integer(f'已知M{row}{col}={minor}，求代数余子式A{row}{col}。',(-1)**(row+col)*minor,
                       f'Aᵢⱼ=(−1)^(i+j)Mᵢⱼ，此处i+j={row+col}。',audit('cofactor_sign',row=row,col=col,minor=minor))
    if i == 1:
        row=[a,b,c]; cof=[d,nz(),nz()]
        return integer(f'某行元素为{row}，对应代数余子式为{cof}，求行列式。',sum(x*y for x,y in zip(row,cof)),
                       '按同一行展开：元素与各自代数余子式相乘再相加。',audit('dot',u=row,v=cof))
    if i == 2:
        rank=random.randint(1,3); order=3; yes=rank==order
        return judge(f'A为{order}阶，r(A)={rank}，可以直接用克拉默法则求Ax=b的唯一解。',yes,
                     '克拉默法则要求方阵且det(A)≠0，即满秩；奇异时不能除以det(A)。',audit('cramer_condition',rank=rank,order=order))
    if i == 3:
        x=random.randint(-5,5); D=nz(-5,5)
        return integer(f'det(A)={D}，将第2列换为b得到det(A₂)={D*x}，求x₂。',x,
                       '克拉默法则x₂=det(A₂)/det(A)，不是倒过来。',audit('cramer_ratio',D=D,Dj=D*x))
    if i == 4:
        order=random.randint(2,4); col=random.randint(1,order)
        return choice(f'用克拉默法则求{order}元方程组的x{col}，应怎样构造A{col}？',f'第{col}列换成b',
                      [f'第{col}行换成b','所有列都换成b','先把A转置再乘b'],
                      '系数矩阵中第j列对应未知数xⱼ，因此替换列，保持其他列不动。',audit('replace_column',order=order,col=col))
    if i == 5:
        row=random.randint(1,3)
        other=random.choice([row,random.choice([j for j in range(1,4) if j!=row])])
        det=nz(-8,8)
        why=('同一行按余子式展开，结果就是给定的行列式。' if row==other
             else '相当于把另一行替换成这一行，两行相同，行列式为0。')
        return integer(f'三阶矩阵det(A)={det}。第{row}行元素与第{other}行代数余子式对应相乘再求和，结果为？',
                       det if row==other else 0,why,audit('cross_cofactor',row=row,other=other,det=det))
    if i == 6:
        A=[[a,0,b],[0,c,0],[d,0,nz()]]; val=c*(a*A[2][2]-b*d)
        return integer('选第二列展开求行列式：\n'+mat(A),val,
                       '第二列只有中间非零项，符号为正，乘上删除第2行第2列后的二阶行列式。',audit('det',A=A))
    A=[[a,b],[c,d]]; adj=[[d,-b],[-c,a]]
    return matrix_choice('写出A的伴随矩阵（不要求A可逆）：\n'+mat(A),adj,
                         '先算代数余子式矩阵，再转置；二阶结果为[d,−b;−c,a]。',audit('adjugate',A=A))


def matrix_ops(i):
    A=np.array([[nz(),random.randint(-3,3)],[random.randint(-3,3),nz()]])
    B=np.array([[random.randint(-3,3) for _ in range(2)] for _ in range(2)])
    if i == 0:
        k=nz(-2,2); C=A+k*B
        return matrix_choice(f'计算A+({k})B：\nA=\n'+mat(A)+'\nB=\n'+mat(B),C,
                             '先数乘，再逐位置相加；这不是矩阵乘法。',audit('matrix_add',A=A.tolist(),B=B.tolist(),k=k))
    if i == 1:
        r,c=random.randrange(2),random.randrange(2); value=int((A@B)[r,c])
        return integer(f'只求AB的第{r+1}行第{c+1}列元素：\nA=\n'+mat(A)+'\nB=\n'+mat(B),value,
                       f'取A的第{r+1}行与B的第{c+1}列做内积。',audit('product_entry',A=A.tolist(),B=B.tolist(),row=r,col=c))
    if i == 2:
        return matrix_choice('求(AB)ᵀ：\nA=\n'+mat(A)+'\nB=\n'+mat(B),(A@B).T,
                             '转置要反序：(AB)ᵀ=BᵀAᵀ。',audit('transpose_product',A=A.tolist(),B=B.tolist()))
    if i == 3:
        m,n_,p=random.sample(range(2,7),3)
        return choice(f'A为{m}×{n_}，B为{n_}×{p}，AB的尺寸是？',f'{m}×{p}',
                      [f'{n_}×{n_}',f'{p}×{m}',f'{m}×{n_}',f'{n_}×{p}'],
                      '中间维数配对，结果保留左边行数、右边列数。',audit('dimensions',m=m,n=n_,p=p))
    if i == 4:
        a,b=random.sample(range(1,5),2); A=np.diag([a,b]); B=np.array([[0,1],[0,0]])
        return integer('用反例检查交换律：求AB−BA的(1,2)元素。\nA=\n'+mat(A)+'\nB=\n'+mat(B),a-b,
                       f'该元素为{a}−{b}，不为0，因此AB与BA不同。',audit('commutator_entry',A=A.tolist(),B=B.tolist()))
    if i == 5:
        a,b,k=nz(),nz(),nz()
        delta=random.choice([0,nz(-2,2)])
        A=[[a,k*a],[0,0]]; B=[[-k*b+delta,0],[b,0]]
        return judge('对下面两个非零矩阵，AB是零矩阵。\nA=\n'+mat(A)+'\nB=\n'+mat(B),delta==0,
                     f'仅左上角可能非零。第一行乘第一列得{a*delta}。非零矩阵的乘积也可能为零。',audit('zero_product',A=A,B=B))
    if i == 6:
        return matrix_choice('求A²（不是每个元素分别平方）：\n'+mat(A),A@A,
                             'A²=AA，行乘列计算，不能逐项平方。',audit('power_matrix',A=A.tolist(),power=2))
    k=nz(-3,3)
    return matrix_choice(f'求({k}A)ᵀ：\n'+mat(A),k*A.T,
                         '转置交换行列，数乘因子可以移到转置之外。',audit('scaled_transpose',A=A.tolist(),k=k))


def matrix_inverse(i):
    A=invertible(); inv=np.array([[A[1,1],-A[0,1]],[-A[1,0],A[0,0]]]); X=np.array([[nz(),nz()],[nz(),nz()]])
    if i == 0:
        r,c=random.randrange(2),random.randrange(2)
        return integer(f'求A⁻¹的第{r+1}行第{c+1}列元素：\n'+mat(A),inv[r,c],
                       'det(A)=1，二阶求逆为[d,−b;−c,a]，再取指定位置。',audit('inverse_entry',A=A.tolist(),row=r,col=c))
    if i == 1:
        B=invertible()
        return matrix_choice('求(AB)⁻¹：\nA=\n'+mat(A)+'\nB=\n'+mat(B),np.rint(np.linalg.inv(A@B)).astype(int),
                             '两矩阵都可逆，(AB)⁻¹=B⁻¹A⁻¹，次序反过来。',audit('inverse_product',A=A.tolist(),B=B.tolist()))
    if i == 2:
        return matrix_choice('计算(Aᵀ)⁻¹：\n'+mat(A),inv.T,
                             '求逆与转置可交换：(Aᵀ)⁻¹=(A⁻¹)ᵀ。',audit('inverse_transpose',A=A.tolist()))
    if i in (3,4,5):
        B=invertible(); C=A@X if i==3 else X@A if i==4 else A@X@B
        head='AX=C' if i==3 else 'XA=C' if i==4 else 'AXB=C'
        text=f'解矩阵方程{head}，求X：\nA=\n'+mat(A)+'\nC=\n'+mat(C)
        if i==5: text+='\nB=\n'+mat(B)
        explain='左侧系数从左乘逆、右侧系数从右乘逆，不能随意换乘法次序。'
        return matrix_choice(text,X,explain,audit('matrix_equation',A=A.tolist(),B=B.tolist(),C=C.tolist(),side=i))
    if i == 6:
        b,c,d=nz(),nz(),nz(); forbidden=b*c
        # 设左上角td，改用[[t,b],[c,1]]，不可逆参数就是bc，答案为整数。
        A=[[0,b],[c,1]]
        return integer('A的左上角是t，求使A不可逆的t：\n'+mat(A).replace('|0 ','|t ',1),forbidden,
                       f'det(A)=t−({b})×({c})，令其等于0，t={forbidden}。',audit('det_parameter',b=b,c=c,d=1,target=0))
    D=nz(-4,4); order=random.randint(2,4)
    return integer(f'A为{order}阶，det(A)={D}，求det(A*)（A*是伴随矩阵）。',D**(order-1),
                   'AA*=det(A)E，取行列式可得det(A*)=det(A)^(n−1)。',audit('adjugate_det',D=D,order=order))


BUILDERS={'det_basic':det_basic,'det_props':det_props,'det_expand':det_expand,
          'matrix_ops':matrix_ops,'matrix_inverse':matrix_inverse}
