## 卷积要旋转180度？
[维基百科:卷积](https://wikipedia.hlhmf.com/wiki/%E5%8D%B7%E7%A7%AF)

### 离散卷积

离散卷积	编辑
对于定义在整数 $ {\displaystyle \mathbb {Z} }$  上的函数 ${\displaystyle f,g}$ ，卷积定义为

$(f*g)[n]\ \ {\stackrel {\mathrm {def} }{=}}\ \sum _{m=-\infty }^{\infty }{f[m]g[n-m]}  \\  \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \  =\sum _{m=-\infty }^{\infty }f[n-m]\,g[m]$


这里一样把函数定义域以外的值当成零，所以可以扩展函数到所有整数上（如果本来不是的话）。

当${\displaystyle g[n]}$ 的支撑集（support）为有限长度${\displaystyle M}$，上式会变成有限和：

$(f*g)[n]=\sum _{m=-M}^{M}f[n-m]g[m]$

### 卷积计算 直接计算方法
+ 作法：利用卷积的定义 $y[n]=f[n]*g[n]=\sum _{m=0}^{M-1}f[n-m]g[m]$

### 示例

![xxxx](https://upload-images.jianshu.io/upload_images/4964755-84582ee5f62e0955.png?imageMogr2/auto-orient/strip|imageView2/2/w/476/format/webp)

$I = \begin{pmatrix} 1& 2& 3\\ 4& 5& 6\\ 7& 8& 9 \end{pmatrix} \ \ \ K = \begin{pmatrix} -1& -2\\ 2& 1 \end{pmatrix}$

做full卷积 结果为 4*4矩阵  

$(I*K)(0,0) = \sum_{m=0}^{1} \sum_{n=0}^{2} I(m,n)K（0-m,0-n）\\ = I(0,0)K(0,0) + I(0,1)K(0,-1) + I(0,2)K(0,-2) + I(1,0)K(-1,0)+ I(1,1)K(-1,-1) + I(0,2)K(-1,-2) \\ = 1 * (-1) \\ = -1  \\
\  \  (I*K)(0,1) = \sum_{m=0}^{1} \sum_{n=0}^{2} I(m,n)K（0-m,1-n）= -4 \\
\  \  (I*K)(0,2) = \sum_{m=0}^{1} \sum_{n=0}^{2} I(m,n)K（0-m,2-n）= -7 \\
\  \  (I*K)(0,3) = \sum_{m=0}^{1} \sum_{n=0}^{2} I(m,n)K（0-m,3-n）= -6 $   
    ... ...  
$\  \  (I*K)(3,3) = \sum_{m=0}^{1} \sum_{n=0}^{2} I(m,n)K（3-m,3-n）= 9 $  

#### result
$ \begin{pmatrix} -1& -4& -7& -6\\ -2& -8& -8& -9\\ 1& -8& -8& -12 \\14& 23& 26& 9 \end{pmatrix}$ 
### 相当于逆转K  $180^{o}$ 扫描$I$ 

$I = \begin{pmatrix} 1& 2& 3\\ 4& 5& 6\\ 7& 8& 9 \end{pmatrix} \ \ \ K_{t180} = \begin{pmatrix} 1& 2\\ -2& -1 \end{pmatrix}$

``` python
from numpy import *
import numpy as np
from scipy import signal
I=np.array([[1,2,3],[4,5,6],[7,8,9]],np.float32)
K=np.array([[-1,-2],[2,1]],np.float32)
K_t180=np.rot90(K, 2)
I_1=np.column_stack((I, np.zeros((3,1))))
I_1=np.column_stack((np.zeros((3,1)),I_1))
I_1=np.row_stack((np.zeros((1,5)),I_1))
I_1=np.row_stack((I_1,np.zeros((1,5))))
c=signal.convolve2d(I,K,mode='full')
c1=np.zeros(shape=(4,4))
for r_idx in range(0,4):
    for c_idx in range(0,4):
        conv_temp=I_1[r_idx:r_idx+2,c_idx:c_idx+2] * K_t180
        sum_temp=numpy.sum(conv_temp)
        c1[r_idx,c_idx]=sum_temp
print('conv by scipy:\n', c)
print('conv by numpy:\n', c1)
## output:
#  conv by scipy:         
#  [[ -1.  -4.  -7.  -6.] 
#  [ -2.  -8.  -8.  -9.]  
#  [  1.  -8.  -8. -12.]  
#  [ 14.  23.  26.   9.]] 
# conv by numpy:          
#  [[ -1.  -4.  -7.  -6.] 
#  [ -2.  -8.  -8.  -9.]  
#  [  1.  -8.  -8. -12.]  
#  [ 14.  23.  26.   9.]] 
```
