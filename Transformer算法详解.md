# Transformer 架构详细算法

> **对应论文**：Vaswani et al., *Attention Is All You Need* (NeurIPS 2017), [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)  
> **配套代码**：[transformer_numpy.py](transformer_numpy.py) —— 纯 NumPy 的完整前向实现 + 数值算例 + 自检  
> **互动讲解**：[Transformer互动图解.html](Transformer互动图解.html) —— 动画、可点击演示、掩码棋盘和自测，适合先培养直觉  
> **适用对象**：会一点线性代数、softmax 和 Python，想把 Transformer 的每个公式、每个张量形状都弄清楚的读者。

---

## 目录

1. [一张图看全貌](#1-一张图看全貌)
2. [符号表与原版超参数](#2-符号表与原版超参数)
3. [输入层：词嵌入与位置编码](#3-输入层词嵌入与位置编码)
4. [核心算法：缩放点积注意力（含手算例子）](#4-核心算法缩放点积注意力含手算例子)
5. [多头注意力](#5-多头注意力)
6. [逐位置前馈网络 FFN](#6-逐位置前馈网络-ffn)
7. [残差连接、LayerNorm 与 Dropout](#7-残差连接layernorm-与-dropout)
8. [完整的 Encoder / Decoder 前向算法](#8-完整的-encoder--decoder-前向算法)
9. [张量形状、计算复杂度、参数量](#9-张量形状计算复杂度参数量)
10. [训练算法](#10-训练算法)
11. [推理算法与 KV Cache](#11-推理算法与-kv-cache)
12. [从原版到现代 Transformer](#12-从原版到现代-transformer)
13. [常见误区与排错清单](#13-常见误区与排错清单)
14. [自测题与参考答案](#14-自测题与参考答案)
15. [参考资料与阅读路线](#15-参考资料与阅读路线)

---

## 1. 一张图看全貌

Transformer 最初是为**序列到序列（seq2seq）任务**设计的，例如机器翻译：输入源语言句子 $x_{1:n}$，输出目标语言句子 $y_{1:m}$。

```
源序列 x ──► token 嵌入 + 位置编码 ──► Encoder × N ──► memory (B, n, d)
                                                          │
                                                          │ K, V（每一层都会用）
                                                          ▼
目标序列 y（右移一位）──► token 嵌入 + 位置编码 ──► Decoder × N ──► Linear ──► softmax
                                 ▲
                                 └─ 训练时：完整目标序列一次并行送入（靠 causal mask 防止偷看未来）
```

**Encoder** 的每一层只有两个子层：

1. 自注意力（Self-Attention）：每个源 token 看所有源 token；
2. 逐位置前馈网络（FFN）。

**Decoder** 的每一层有三个子层：

1. **带因果 mask 的自注意力**：每个目标位置只能看它自己和之前的目标 token；
2. **交叉注意力（Cross-Attention）**：Query 来自 decoder 自己，Key/Value 来自 encoder 的 memory；
3. 逐位置前馈网络。

每个子层都包着「**残差连接 + LayerNorm**」，原版顺序是：

$$
\text{output} = \mathrm{LayerNorm}\big(x + \mathrm{Dropout}(\mathrm{Sublayer}(x))\big)
$$

整个模型的核心就是两个公式：

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

$$
\mathrm{FFN}(x)=\max(0,\;xW_1+b_1)\,W_2+b_2
$$

记住这两式 + 「多头拼接」「位置编码」「mask」「残差 + LayerNorm」，原版 Transformer 就没有秘密了。

---

## 2. 符号表与原版超参数

| 符号 | 含义 | 原版 base 取值 |
|---|---|---:|
| $B$ | batch 大小（论文里未强调） | — |
| $n$ | 源序列长度 | — |
| $m$ | 目标序列长度 | — |
| $d_{\text{model}}$ | 模型隐藏维度，残差流宽度 | 512 |
| $h$ | 注意力头数 | 8 |
| $d_k$ | 每个头的 query/key 维度 | $512/8=64$ |
| $d_v$ | 每个头的 value 维度 | 64（原版令 $d_v=d_k$） |
| $d_{ff}$ | FFN 隐层维度 | 2048（$=4d_{\text{model}}$） |
| $N$ | Encoder 层数 = Decoder 层数 | 6 |
| $P_{\text{drop}}$ | dropout 概率 | 0.1（big 0.3） |
| $\lvert V\rvert$ | 共享词表大小 | 约 3.7 万（BPE） |
| base / big 参数量 | 论文报告值 | 约 65M / 213M |

**张量布局约定**（本文与配套代码一致）：

- token 序列：$(B, T)$，整数 token id；
- 隐藏状态：$(B, T, d_{\text{model}})$；
- 多头注意力的 $Q,K,V$：$(B, h, T_q, d_k)$ 与 $(B, h, T_k, d_k)$；
- 注意力权重：$(B, h, T_q, T_k)$；**每一行是某个 query 对所有 key 的分布，行和为 1**；
- 词表 logits：$(B, T, \lvert V\rvert)$。

原版 base 的其它关键配置：Adam ($\beta_1=0.9,\beta_2=0.98,\epsilon=10^{-9}$)、Noam 学习率调度、warmup 4000 步、label smoothing 0.1、beam size 4、长度惩罚 $\alpha=0.6$。

---

## 3. 输入层：词嵌入与位置编码

### 3.1 Token 嵌入

词表 $\{1,\dots,\lvert V\rvert\}$ 中每个 token 对应一个可学习的 $d_{\text{model}}$ 维向量，所有 token 的向量组成嵌入矩阵

$$
E \in \mathbb{R}^{\lvert V\rvert\times d_{\text{model}}}.
$$

token id 序列 $x\in\{1,\dots,\lvert V\rvert\}^{B\times T}$ 的嵌入就是按行查表：

$$
X = E[x] \in \mathbb{R}^{B\times T\times d_{\text{model}}}.
$$

**除以/乘以 $\sqrt{d_{\text{model}}}$？** 原论文写的是嵌入向量**乘以 $\sqrt{d_{\text{model}}}$**（不是除以），再与位置编码相加：

$$
\tilde X = \sqrt{d_{\text{model}}}\cdot E[x] + PE.
$$

原因是正弦位置编码的每个分量在 $[-1,1]$ 内，量级与单位方差的嵌入比较接近；乘 $\sqrt{d_{\text{model}}}$ 后嵌入的欧氏长度约为 $\sqrt{d_{\text{model}}}$。实现时这一步不写也不会改变模型表达能力，但会影响初始化/训练；**复现原版时要写**。

**权重绑定（weight tying）**：原版让「源嵌入矩阵 = 目标嵌入矩阵 = 输出层线性投影的权重矩阵」三处共享同一个 $E$。参数只算一次；输出 logits 为

$$
\text{logits}_t = h_t E^{\top} \in \mathbb{R}^{\lvert V\rvert}.
$$

（若用分开的输出矩阵 $W_{\text{out}}\in\mathbb{R}^{d_{\text{model}}\times\lvert V\rvert}$ 也可以，只是多一份参数。）

### 3.2 为什么需要位置编码

如果没有位置编码，自注意力的输出对输入 token 的**排列是等变的（permutation-equivariant）**：把输入顺序打乱，输出只是跟着同样打乱，每个位置看到的是同一个「词袋」。这样「狗咬人」和「人咬狗」没法区分。RNN 靠时序递推天然知道顺序；Transformer 没有递推，必须**显式注入位置信息**。

### 3.3 原版正弦位置编码

对位置 $pos=0,1,2,\dots$，维度下标 $2i$ 与 $2i+1$（$i=0,\dots,d_{\text{model}}/2-1$）：

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{\,2i/d_{\text{model}}}}\right),
\qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{\,2i/d_{\text{model}}}}\right).
$$

实现方式：

```python
angle = pos / 10000 ** (2 * i / d_model)   # (L, d_model/2)
pe[:, 0::2] = np.sin(angle)                # 偶数维
pe[:, 1::2] = np.cos(angle)                # 奇数维
```

要点：

- 位置编码矩阵形状 $(L_{\max}, d_{\text{model}})$，**加到**词嵌入上，不是拼接；
- $pos$ 从 0 开始；
- 每一对 $(\sin,\cos)$ 的频率是 $\omega_i = 10000^{-2i/d_{\text{model}}}$，波长 $2\pi/\omega_i$，从 $2\pi$（高频、变化快）到约 $2\pi\cdot 10000$（低频、变化慢）；
- 低维捕捉局部/细粒度次序，高维捕捉长距离/粗粒度次序；无参数、可计算到比训练时更长的位置；
- 任意位置 $pos$ 的 $d_{\text{model}}$ 维向量互不相同。

**它为什么「聪明」？** 对每一对 sin/cos，有

$$
\begin{bmatrix}\sin((pos+k)\omega_i)\\ \cos((pos+k)\omega_i)\end{bmatrix}
=
\begin{bmatrix}\cos(k\omega_i) & \sin(k\omega_i)\\ -\sin(k\omega_i) & \cos(k\omega_i)\end{bmatrix}
\begin{bmatrix}\sin(pos\omega_i)\\ \cos(pos\omega_i)\end{bmatrix}.
$$

所以 $PE(pos+k)$ 是 $PE(pos)$ 的**线性变换**（每个频率对是旋转矩阵）。模型因此可以相对容易地学到「看相对距离 $k$」的关系。此外内积 $PE(p)^{\top}PE(p+k)$ 只依赖 $k$、与 $p$ 无关。注意这只是一种编码上的有用性质，不代表模型的注意力本身严格平移不变。

**d_model = 4 的具体数值**：

| pos | dim0 sin | dim1 cos | dim2 sin | dim3 cos |
|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | -0.4161 | 0.0200 | 0.9998 |
| 3 | 0.1411 | -0.9900 | 0.0300 | 0.9996 |

### 3.4 其它位置编码（先知道名字）

- **可学习绝对位置编码**：直接学一个 $(L_{\max}, d)$ 的矩阵，BERT、GPT 早期都用；
- **相对位置偏置**：在注意力分数上加一个只依赖 $(i-j)$ 的偏置，如 T5 的 relative position bias；
- **RoPE**、**ALiBi**：现代大模型最常用，见第 12 节。

---

## 4. 核心算法：缩放点积注意力（含手算例子）

### 4.1 直觉

把注意力想成一次**软字典查询**：

- **Query（查询）**：我现在想要什么信息？
- **Key（键）**：每个位置「自我介绍」能提供什么线索？
- **Value（值）**：每个位置真正包含的内容。

Query 与每个 Key 做点积得到「匹配分数」，softmax 变成权重，再对所有 Value 加权求和。它是**可微、可端到端学习**的查表：硬查表只取最相似的一条，注意力对所有条目按相似度分配 0~1 的权重。

### 4.2 定义

设

$$
Q\in\mathbb{R}^{T_q\times d_k},\qquad
K\in\mathbb{R}^{T_k\times d_k},\qquad
V\in\mathbb{R}^{T_k\times d_v}.
$$

先算每对 query $i$ 与 key $j$ 的分数并缩放：

$$
s_{ij}=\frac{q_i^{\top} k_j}{\sqrt{d_k}},
\qquad S = \frac{QK^{\top}}{\sqrt{d_k}}\in\mathbb{R}^{T_q\times T_k}.
$$

对**每一行**做 softmax（即固定 query $i$，对 key 维度归一化）：

$$
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{l=1}^{T_k}\exp(s_{il})},
\qquad \sum_{j=1}^{T_k}\alpha_{ij}=1.
$$

加权求和：

$$
o_i = \sum_{j=1}^{T_k}\alpha_{ij}v_j,
\qquad O=\mathrm{softmax}(S)\,V\in\mathbb{R}^{T_q\times d_v}.
$$

一句话：**Q 和 K 决定「看谁、看多重」，V 决定「拿走什么内容」。**

### 4.3 为什么要除以 $\sqrt{d_k}$

假设 $q$ 和 $k$ 的各分量独立、均值 0、方差 1，则点积

$$
q^{\top}k=\sum_{r=1}^{d_k}q_r k_r,
\qquad \mathbb{E}[q^{\top}k]=0,
\qquad \mathrm{Var}(q^{\top}k)\approx d_k.
$$

即分数的标准差约 $\sqrt{d_k}$。当 $d_k=64$ 时标准差约 8，logits 会很大、softmax 输出接近 one-hot，梯度 $\partial \mathrm{softmax}$ 里出现 $\alpha(1-\alpha)\approx 0$，训练容易停滞。除以 $\sqrt{d_k}$ 后方差回到约 1，softmax 处于较平滑、梯度健康的区域。

**注意是除以 $\sqrt{d_k}$（每个头的维度，base 中为 64），不是 $\sqrt{d_{\text{model}}}$。**

### 4.4 Mask：让不该看的位置权重为 0

在 softmax **之前**给分数加一个 mask 矩阵 $M$：

$$
\tilde S = \frac{QK^{\top}}{\sqrt{d_k}} + M,
\qquad
M_{ij}=
\begin{cases}
0, & \text{允许 } i \text{ 看 } j,\\
-\infty\ (\text{实现用 }-10^9\text{ 或 }-\text{inf}), & \text{禁止}.
\end{cases}
$$

这样被屏蔽位置的 $\exp$ 为 0，softmax 后权重精确为 0。**不能用 0 作为屏蔽值**（加 0 什么都没发生）；也不能在 softmax 之后直接乘 0 而不重新归一化（除非你对剩余项重归一）。

三种 mask：

| 位置 | 用什么 mask | 说明 |
|---|---|---|
| Encoder 自注意力 | 源端 **padding mask** | 真实 token 之间全连接；pad 不能作为 key 被注意 |
| Decoder 自注意力 | **causal mask** + 目标 padding mask | 位置 $i$ 只能看 $j\le i$ |
| Decoder 交叉注意力 | 源端 padding mask | Query 是 decoder 的 $m$ 个位置，Key 是 encoder 的 $n$ 个位置；源端全部可见（无因果限制） |

**Causal mask**（下三角可见）对 $T\times T$ 分数矩阵：位置 $(i,j)$ 在 $j>i$ 时屏蔽。实现：

```python
causal = np.triu(np.ones((T, T), dtype=bool), k=1)   # 上三角（不含对角线）=True=屏蔽
scores = np.where(causal, -1e9, scores)
```

解码器第 $i$ 个位置的输出只依赖输入位置 $0,\dots,i$，因此训练时可以把整个目标序列**一次性并行**送进 decoder；不会看到未来答案。

**padding mask**：batch 中短句要补齐到同一长度，pad 位置不是真实内容。它们有两重身份：

1. 作为 key：必须屏蔽，否则真实 token 会注意到无意义的 pad；
2. 作为 query 产生的输出以及该位置的 loss：训练时用 `ignore_index` 忽略。

**坑**：如果某一行所有 key 都被屏蔽，softmax 是 $0/0$ 会得到 NaN。要保证每个 query 至少有一个可见 key（例如 causal 下的当前 token，或给 pad query 留一个安全位置）。

### 4.5 一个可以手算的例子

取 $T=3$、$d_k=2$、$d_v=2$：

$$
Q=K=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},
\qquad
V=\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}.
$$

**第 1 步：分数与缩放**

$$
QK^{\top}=
\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix},
\qquad
\frac{QK^{\top}}{\sqrt{2}}\approx
\begin{bmatrix}
0.7071&0&0.7071\\
0&0.7071&0.7071\\
0.7071&0.7071&1.4142
\end{bmatrix}.
$$

**第 2 步：逐行 softmax**。第一行 $\exp$ 后为 $[2.028,1,2.028]$，除以和 $5.056$ 得 $[0.4011,0.1978,0.4011]$。完整权重矩阵：

$$
\alpha\approx
\begin{bmatrix}
0.4011&0.1978&0.4011\\
0.1978&0.4011&0.4011\\
0.2483&0.2483&0.5035
\end{bmatrix}.
$$

每行和都是 1。**不是每列和为 1。**

**第 3 步：加权求和 $O=\alpha V$**

$$
O\approx
\begin{bmatrix}
3.0000&4.0000\\
3.4067&4.4067\\
3.5105&4.5105
\end{bmatrix}.
$$

例如第三行：$0.2483\cdot[1,2]+0.2483\cdot[3,4]+0.5035\cdot[5,6]\approx[3.5105,4.5105]$。

**第 4 步：加上因果 mask**（位置 0 只能看 0，位置 1 只能看 0,1）：

$$
\alpha_{\text{causal}}\approx
\begin{bmatrix}
1&0&0\\
0.3302&0.6698&0\\
0.2483&0.2483&0.5035
\end{bmatrix},
\qquad
O_{\text{causal}}\approx
\begin{bmatrix}
1&2\\
2.3395&3.3395\\
3.5105&4.5105
\end{bmatrix}.
$$

（这里令 $Q=K$ 只是为了让手算简单；真实模型中 $Q=XW^Q$、$K=XW^K$，投影矩阵不同，分数矩阵一般不对称。）

### 4.6 复杂度

单头注意力：

- $QK^{\top}$：$O(T_q T_k d_k)$；
- softmax：$O(T_q T_k)$；
- $\alpha V$：$O(T_q T_k d_v)$；
- 权重矩阵显式存下来：$O(T_q T_k)$（每个头、每条样本）。

自注意力 $T_q=T_k=n$ 时：时间 $O(n^2 d)$，分值矩阵内存 $O(n^2)$（多头是 $O(hn^2)$）。所以 Transformer 对**序列长度是平方复杂度**，长上下文的主要瓶颈就在这。好处是：任意两个 token 的信息路径长度是 $O(1)$（一层即可直接交互），且训练时沿序列维度可并行，不像 RNN 必须逐步递推。

---

## 5. 多头注意力

### 5.1 公式

把 $d_{\text{model}}$ 维空间分成 $h$ 个「子空间」，每个头用自己的一套投影：

$$
W_i^{Q},W_i^{K}\in\mathbb{R}^{d_{\text{model}}\times d_k},
\qquad
W_i^{V}\in\mathbb{R}^{d_{\text{model}}\times d_v},
\qquad i=1,\dots,h.
$$

每个头：

$$
\mathrm{head}_i=\mathrm{Attention}(XW_i^{Q},\;XW_i^{K},\;XW_i^{V})
\in\mathbb{R}^{T_q\times d_v}.
$$

拼接所有头再做一个输出投影 $W^{O}\in\mathbb{R}^{h d_v\times d_{\text{model}}}$：

$$
\mathrm{MultiHead}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^{O}.
$$

原版 $h=8$、$d_k=d_v=d_{\text{model}}/h=64$，所以 $h d_v=512=d_{\text{model}}$，输出可以继续接残差。

**交叉注意力**只是把 Query 换成 decoder 的输出 $Y$：

$$
\mathrm{CrossAttn}(Y,\text{memory})
=\mathrm{Concat}_i\!\left(\mathrm{Attention}(YW_i^Q,\;\text{memory}\,W_i^K,\;\text{memory}\,W_i^V)\right)W^O.
$$

即：**Q 来自 decoder（长度 $m$），K、V 来自 encoder memory（长度 $n$）**，分数矩阵形状 $(B,h,m,n)$。注意 K 和 V 的投影矩阵是**每一层、每个头各自独立的**，不是 encoder 输出后只投影一次就复用到底。

### 5.2 为什么要多头

若只有一个头，softmax 只能产生**一种**注意力分配，所有信息混在一个加权平均里。多头让模型在多个不同的投影子空间里同时学习不同的关系模式（比如有的头看前一个词、有的看句法依存、有的看远距离指代），再把各头结果拼接融合。「多头」不是把同一份注意力算 $h$ 次，而是 $Q,K,V$ 被切成 $h$ 套不同的线性投影，**每个头的参数不同**。注意力权重可解释性有限，但确有研究发现如 induction head、previous-token head 等模式。

### 5.3 高效实现：先投影再 reshape

代码里不会写 $h$ 个循环。把 $h$ 个头的权重**列拼接**成一个大矩阵：

$$
W^{Q}\in\mathbb{R}^{d\times d}, \quad XW^Q \in (B,T,h d_k)
\;\xrightarrow{\text{reshape}}\;(B,T,h,d_k)
\;\xrightarrow{\text{transpose}}\;(B,h,T,d_k).
$$

同样得到 $K,V$。然后一次批量矩阵乘算所有头：

$$
S=(B,h,T_q,d_k)\times(B,h,d_k,T_k)\;\to\;(B,h,T_q,T_k).
$$

`softmax` 在最后一维；乘 $V$ 得 $(B,h,T_q,d_k)$；再 `transpose(1,2).reshape(B,T_q,d)` 把各头**拼接**回去，最后乘 $W^O$。熟悉下面这条形状流就够写任何实现：

```
X (B,T,d) ──linear──► (B,T,h·dk) ──view──► (B,T,h,dk) ──transpose──► (B,h,T,dk)
                                                                          │
             Q,K,V 都按这种方式得到；scores=(B,h,Tq,Tk)，softmax 后 @V
                                                                          ▼
out (B,h,Tq,dv) ──transpose──► (B,Tq,h,dv) ──reshape──► (B,Tq,d) ──linear Wo──► (B,Tq,d)
```

### 5.4 参数量

原版每个（自/交叉）注意力模块有 $W^Q,W^K,W^V,W^O$ 四个 $d\times d$ 权重和对应的 bias：

$$
4d^2 + 4d,\qquad d=512 \Rightarrow 1{,}048{,}576+2{,}048=1{,}050{,}624.
$$

交叉注意力的 $W^K,W^V$ 投影的是 encoder memory（也是 $d$ 维），所以参数量同样是 $4d^2$。Transformer 的注意力本身没有位置相关参数。

---

## 6. 逐位置前馈网络 FFN

对序列中**每个位置独立、且用同一组参数**应用一个两层 MLP：

$$
\mathrm{FFN}(x)=W_2\,\max(0,\;xW_1+b_1)+b_2,
$$

$$
W_1\in\mathbb{R}^{d_{\text{model}}\times d_{ff}},\quad
b_1\in\mathbb{R}^{d_{ff}},\quad
W_2\in\mathbb{R}^{d_{ff}\times d_{\text{model}}},\quad
b_2\in\mathbb{R}^{d_{\text{model}}}.
$$

原版用 ReLU、$d_{ff}=2048=4d_{\text{model}}$。逐位置：token 之间在这里**不交换信息**，交换信息只发生在注意力。可把每个位置的 FFN 看作先升维到 $4d$、非线性、再降维回 $d$。

**参数量**（$d=512,d_{ff}=2048$）：

$$
\underbrace{d\cdot d_{ff}}_{W_1} + \underbrace{d_{ff}}_{b_1}
+\underbrace{d_{ff}\cdot d}_{W_2}+\underbrace{d}_{b_2}
=2{,}097{,}152+2{,}560=2{,}099{,}712.
$$

**直觉/现代视角**：FFN 占 Transformer 参数的大头（约 2/3），可视为「逐 token 的键值记忆」：第一层把 token 表示投影到很多模式上，ReLU 选通，第二层把模式内容写回。原版的 4× 宽度是经验选择。

**现代变体**：GELU、SwiGLU。SwiGLU 形如

$$
\mathrm{SwiGLU}(x)=\big(\mathrm{SiLU}(xW_{\text{gate}})\odot xW_{\text{up}}\big)W_{\text{down}},
\qquad \mathrm{SiLU}(z)=z\sigma(z),
$$

有三个矩阵，为了与 4× ReLU FFN 参数/计算量相当，通常取 $d_{ff}\approx \frac{8}{3}d$。

---

## 7. 残差连接、LayerNorm 与 Dropout

### 7.1 残差连接

每个子层外面套一条恒等捷径：

$$
y = x + \mathrm{Sublayer}(x).
$$

前向可理解为：保留输入信息，只学习「增量」。反向时梯度有直接路径回到前面，使深层（原版 6 层、现代上百层）可训练；残差流（residual stream）宽度恒为 $d_{\text{model}}$，所有子层从它读、再写回去。注意力/FFN 的输出形状必须与输入完全一致，才能相加。

### 7.2 LayerNorm

$$
\mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,
\qquad
\mu=\frac1{d}\sum_{j=1}^{d}x_j,\quad
\sigma^2=\frac1{d}\sum_{j=1}^{d}(x_j-\mu)^2.
$$

- 对**每个 token 的最后一维 $d_{\text{model}}$** 做归一化，这与 batch、与序列长度都无关（不像 BatchNorm 依赖 batch 统计）；
- $\gamma,\beta\in\mathbb{R}^{d}$ 是可学习的缩放和偏移（各 $d$ 个参数），$\epsilon\approx10^{-5}\sim10^{-6}$；
- 可把它理解为：每个 token 在进入下一个子层之前，被重新缩放到稳定的分布尺度；
- 原始前馈/注意力线性层有 bias，但 LayerNorm 自己仍有 $\beta$。

### 7.3 原版是 Post-LN

原版每个子层（省略 dropout）：

$$
\begin{aligned}
\text{Encoder}:&\quad
H=\mathrm{LN}(X+\mathrm{SelfAttn}(X)),\qquad
Z=\mathrm{LN}(H+\mathrm{FFN}(H));\\[2mm]
\text{Decoder}:&\quad
U=\mathrm{LN}(Y+\mathrm{MaskedSelfAttn}(Y)),\\
&\quad V=\mathrm{LN}(U+\mathrm{CrossAttn}(U,\text{memory})),\\
&\quad O=\mathrm{LN}(V+\mathrm{FFN}(V)).
\end{aligned}
$$

这就是 **Post-LN**（先残差相加，再归一化）。

现代大模型普遍改用 **Pre-LN**：

$$
x_{l+1}=x_l+\mathrm{Sublayer}(\mathrm{LN}(x_l)),
$$

最后（输出投影之前）再加一个 final LayerNorm / RMSNorm。Pre-LN 让残差主干始终保持一条无归一化的恒等通路，深层训练通常更稳定，可以用更大的学习率/更少依赖 warmup；但这不是绝对的，且 **Post-LN / Pre-LN 的权重不兼容**。阅读/复现代码时要先确认是哪种，否则形状对得上也会训不动。

### 7.4 Dropout

原版 $P_{\text{drop}}=0.1$（big 用 0.3），训练时对以下位置加 dropout：

- 每个子层的输出，在加回残差之前；
- 词嵌入 + 位置编码的和；
- 常见实现还会对 softmax 后的注意力权重做 dropout（attention dropout）。

Dropout 仅在 training 模式启用，推理时关闭（等价于乘 1 的缩放）。配套 NumPy 文件只做推理，因此没有写 dropout。

---

## 8. 完整的 Encoder / Decoder 前向算法

### 8.1 Encoder 层算法（一层，共 $N$ 层堆叠）

输入 $X\in\mathbb{R}^{B\times n\times d}$，源 padding mask $M_{\text{src}}$：

```
1. Q = X W^Q, K = X W^K, V = X W^V              # 每个都切成 h 个头
2. S = Q Kᵀ / sqrt(dk)                           # (B,h,n,n)
3. S = S + mask_penalty(M_src)                   # 源 padding 位置为 -∞
4. A = softmax(S, dim=-1)                        # 每行归一
5. O = concat_heads(A V) W^O                     # (B,n,d)
6. H = LayerNorm(X + O)                          # 原版子层 1
7. F = W2 · ReLU(W1 H + b1) + b2                 # 逐位置
8. Z = LayerNorm(H + F)                          # 原版子层 2
```

堆叠 $N$ 层（每层参数不共享）：$X^{(0)}=\sqrt d\,E[x]+PE$，$X^{(l)}=\mathrm{EncoderLayer}_l(X^{(l-1)})$，输出 memory $M=X^{(N)}$。Encoder 自注意力是**双向**的（非因果）：每个源 token 看所有真实源 token。

### 8.2 Decoder 层算法（一层）

输入 $Y\in\mathbb{R}^{B\times m\times d}$（右移后的目标序列）、encoder memory $M$、源 mask $M_{\text{src}}$：

```
1. 掩码自注意力：
   Q=Y W^Q, K=Y W^K, V=Y W^V
   S = Q Kᵀ / sqrt(dk) + causal_mask + tgt_pad_mask
   A = softmax(S); Y1 = LayerNorm(Y + concat(A V) W^O)

2. 交叉注意力：
   Q = Y1 W^Q                                     # 来自 decoder
   K = M W^K, V = M W^V                           # 来自 encoder memory
   S = Q Kᵀ / sqrt(dk) + src_pad_mask             # 无 causal mask
   A = softmax(S); Y2 = LayerNorm(Y1 + concat(A V) W^O)

3. 前馈：
   Y3 = LayerNorm(Y2 + FFN(Y2))
```

$N$ 层后得到 $H^{(N)}\in\mathbb{R}^{B\times m\times d}$；输出层

$$
\text{logits}=H^{(N)} E^{\top}\in\mathbb{R}^{B\times m\times \lvert V\rvert},
\qquad
p(y_t=\cdot\mid y_{<t},x)=\mathrm{softmax}(\text{logits}_t).
$$

**右移（shifted right）具体长什么样**：

```
decoder 输入:  <BOS>   y₁    y₂   ...  y_{m-1}
预测目标:        y₁    y₂    y₃   ...   y_m   (末尾的 y_m 也可以是 <EOS>)
```

第一个位置输入 `<BOS>` 预测第一个真实 token；最后把 `<EOS>` 作为目标训练停止。每个位置都能并行算 loss，因为 causal mask 保证位置 $t$ 的输出只用到 $\le t$ 的输入；**不是**训练时串行。

### 8.3 与原论文公式的对应

| 原论文符号 | 本文/代码 |
|---|---|
| $\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)$ | 第 5 节每个头 |
| $\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots)W^O$ | 第 5 节 |
| $\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2$ | 第 6 节 |
| $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$ | 第 7 节 Post-LN |
| $PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$ | 第 3 节 |
| $h=8,d_k=d_v=d_{\text{model}}/h=64$ | 多头 base |
| $d_{ff}=2048$ | FFN base |

---

## 9. 张量形状、计算复杂度、参数量

### 9.1 一次训练前向的完整形状（base 配置）

设 $B=2,n=5,m=6,d=512,h=8,d_k=d_v=64,d_{ff}=2048,\lvert V\rvert=37000$。

| 阶段 | 运算 | 形状 |
|---|---|---:|
| 源 token id | — | $(2,5)$ |
| 源嵌入 + PE | $\sqrt d\,E[x]+PE$ | $(2,5,512)$ |
| Encoder 每头 $Q,K,V$ | $XW$ 后 reshape/transpose | 各 $(2,8,5,64)$ |
| Encoder 自注意力分数 | $QK^{\top}/\sqrt{64}$ | $(2,8,5,5)$ |
| Encoder 注意力权重 | 行 softmax（加 padding mask） | $(2,8,5,5)$ |
| 每头输出 | $\alpha V$ | $(2,8,5,64)$ |
| 多头拼接 + $W^O$ | — | $(2,5,512)$ |
| FFN 隐层 | 升维、ReLU | $(2,5,2048)$ |
| 一层输出 | 残差 + LN | $(2,5,512)$ |
| 6 层后 memory | — | $(2,5,512)$ |
| decoder 输入 id | `<BOS> y₁ … y₅` | $(2,6)$ |
| decoder 因果自注意力分数 | 加 causal mask | $(2,8,6,6)$ |
| decoder 自注意力输出 | — | $(2,6,512)$ |
| 交叉注意力 $Q$ | 由 decoder 投影 | $(2,8,6,64)$ |
| 交叉注意力 $K,V$ | 由 memory 投影 | 各 $(2,8,5,64)$ |
| 交叉注意力分数 | $QK^{\top}$（mask 源 pad） | $(2,8,6,5)$ |
| decoder 输出 | 6 层后 | $(2,6,512)$ |
| logits | $H E^{\top}$ | $(2,6,37000)$ |
| loss | 与右移标签逐位置交叉熵 | 标量 |

### 9.2 时间/空间复杂度

单个 Encoder 层、序列长度 $n$：

| 部分 | 时间 | 主要中间量 |
|---|---|---|
| QKV/O 线性投影 | $O(n d^2)$ | $O(nd)$ |
| 注意力分数 + softmax + 加权 | $O(n^2 d)$（$h$ 头合计） | $O(h n^2)$ 权重 |
| FFN | $O(n d\,d_{ff})$ | $O(n d_{ff})$ |
| **合计** | $O(n^2 d + n d^2 + n d d_{ff})$ | 权重矩阵 $O(hn^2)$ |

Decoder 自注意力用 $m$ 代替 $n$，交叉注意力额外有 $O(mn d)$。**判断谁主导**：$n \ll d$ 时线性投影/FFN 主导；$n\gg d$ 时 $n^2$ 注意力主导。因此长上下文时二次内存/计算是核心问题。

对比 RNN：RNN 每步依赖前一步，训练不能沿时间并行，任意两位置路径长度 $O(n)$；Transformer 任意两 token 一层内直接交互，路径 $O(1)$，可并行，代价是 $O(n^2)$ 且需要位置编码。

### 9.3 参数量

每个 Encoder 层（$d=512,d_{ff}=2048$）：

| 组件 | 参数量 |
|---|---:|
| 自注意力 $W^Q,W^K,W^V,W^O$ 权重 | $4d^2=1{,}048{,}576$ |
| 上述 4 个线性层 bias | $4d=2{,}048$ |
| FFN | $2d\,d_{ff}+d_{ff}+d=2{,}099{,}712$ |
| 2 个 LayerNorm（各 $\gamma,\beta$） | $2\times 2d=2{,}048$ |
| **合计** | **3,152,384** |

每个 Decoder 层：自注意力 $1{,}050{,}624$ + 交叉注意力 $1{,}050{,}624$ + FFN $2{,}099{,}712$ + 3 个 LayerNorm $3{,}072$ = **4,204,032**。

再加共享嵌入 $\lvert V\rvertd\approx37000\times512=18{,}944{,}000$（三处绑定，只算一次）。

$$
6\times3{,}152{,}384+6\times4{,}204{,}032+18{,}944{,}000\approx63.1\text{M}
$$

论文报告的 base 约 65M、big 约 213M（词表大小、是否含最终 LN、bias/共享等统计口径会带来少量差异）。big：$d=1024,d_{ff}=4096,h=16,N=6,P_{\text{drop}}=0.3$。

**经验法则**：对不含注意力的部分，一次前向的乘加 FLOPs 约是 $2\times$ 参数量 $\times$ token 数；注意力额外 $O(n^2 d)$。推理时每生成一个 token 的权重读取量 ≈ 模型参数量，所以大模型解码常是 memory-bandwidth bound。

---

## 10. 训练算法

### 10.1 损失函数：逐位置交叉熵 + 标签平滑

给定源 $x$ 与目标 $y_{1:m}$，模型分解

$$
p_\theta(y_{1:m}\mid x)=\prod_{t=1}^{m}p_\theta(y_t\mid y_{<t},x),
\qquad
\mathcal{L}=-\sum_{t=1}^{m}\log p_\theta(y_t^\star\mid y_{<t}^\star,x).
$$

（实际 batch 中按有效 token 平均，pad 用 `ignore_index` 不算。）

**Teacher forcing**：训练时 decoder 的输入用**真实**的前缀 $y_{<t}^\star$（右移一位），而不是模型自己上一步的预测；因此所有位置 loss 可以一次并行算。这也造成训练/推理的 exposure bias：训练时它总看到正确前缀，推理时只能看自己生成的前缀（见第 11 节）。

**标签平滑**（原版 $\epsilon=0.1$）：把 one-hot 目标 $y$ 换成

$$
q(k)=(1-\epsilon)\,\mathbf{1}[k=y]+\frac{\epsilon}{\lvert V\rvert},
\qquad
\mathcal{L}_{\text{LS}}=-\sum_{k=1}^{\lvert V\rvert}q(k)\log p_\theta(k).
$$

等价于「正确类 loss 权重 $1-\epsilon$，所有类的均匀项 $\epsilon/\lvert V\rvert$」。它不让模型对训练标签过度自信。论文报告 label smoothing 伤 perplexity 但提升 BLEU/准确率。

### 10.2 优化器与学习率

原版 Adam：$\beta_1=0.9,\beta_2=0.98,\epsilon=10^{-9}$。学习率随步数 $t$（从 1 计）按 **Noam schedule**：

$$
lr(t)=d_{\text{model}}^{-0.5}\cdot
\min\!\left(t^{-0.5},\;t\cdot \mathrm{warmup}^{-1.5}\right),
\qquad \mathrm{warmup}=4000.
$$

- $t<\mathrm{warmup}$：$lr\propto t$，线性升温；
- $t\ge\mathrm{warmup}$：$lr\propto t^{-0.5}$，按步数平方根倒数衰减；
- 峰值在 $t=\mathrm{warmup}$，约 $d_{\text{model}}^{-0.5}\mathrm{warmup}^{-0.5}$。

实践中 Adam 的 $\beta_2$ 通常设得比 0.999 小（0.98/0.95）以更快适应稀疏梯度；Transformer 对 warmup/学习率很敏感，过大的初始学习率易导致 loss 爆炸或停滞。

### 10.3 原论文训练配置速查

| 项目 | 原版设置 |
|---|---|
| 数据 | WMT 2014 EN-DE 4.5M 句对；EN-FR 36M 句对；共享 BPE 词表约 37k token |
| 每 batch | 约 25k 源 token + 25k 目标 token（按 token 数组 batch） |
| 训练步数 | base 100k；big 300k |
| 优化器 | Adam ($\beta_1=.9,\beta_2=.98,\epsilon=1e-9$) + Noam warmup 4000 |
| 正则 | dropout 0.1（big 0.3）、label smoothing 0.1 |
| 推理 | beam search size 4，length penalty $\alpha=0.6$，最大长度 = 训练长度 + 300 |
| 硬件 | 8 × NVIDIA P100；base 12 小时，big 3.5 天 |
| BLEU | base EN-DE 27.3；big EN-DE 28.4、EN-FR 41.8 |

（复现时常用的现代技巧：混合精度、梯度累积/裁剪、激活重计算、FlashAttention；这些不改变算法数学。）

### 10.4 PyTorch 训练骨架（伪代码）

```python
model = Transformer(vocab_size=V, d_model=512, n_heads=8, d_ff=2048,
                    num_encoder_layers=6, num_decoder_layers=6, dropout=0.1)
opt = torch.optim.Adam(model.parameters(), lr=1e-9, betas=(0.9, 0.98), eps=1e-9)

for src_ids, tgt_ids in loader:
    # tgt_ids 已含 <BOS> ... <EOS>
    tgt_in  = tgt_ids[:, :-1]      # <BOS> y1 ... y_{m-1}
    tgt_out = tgt_ids[:, 1:]       # y1 ... y_{m-1} <EOS>
    logits = model(src_ids, tgt_in)                 # (B, m, V)
    loss = F.cross_entropy(
        logits.reshape(-1, V), tgt_out.reshape(-1),
        ignore_index=PAD, label_smoothing=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
    # lr 按 Noam schedule 更新；梯度裁剪可选
```

关键：`tgt_in` 与 `tgt_out` 差一位；`causal mask` 在 decoder 自注意力内部施加（不是靠数据截断）；pad 不计 loss。

---

## 11. 推理算法与 KV Cache

### 11.1 自回归生成

推理时没有真实前缀，必须逐 token 生成：

```
Y = [<BOS>]
for t = 1..max_len:
    logits = Transformer(src, Y)          # 只看最后一个位置的 logits
    y_t = 选择(logits[:, -1, :])          # argmax / 采样 / beam
    Y.append(y_t)
    if y_t == <EOS>: break
```

**贪婪解码**：每步取概率最大 token，快但可能错过全局更优句子。
**Beam search**：保留 $K$ 个累计对数概率最高的候选前缀，每步扩展、剪枝到 $K$ 个。原版用 $K=4$ 及长度惩罚

$$
\mathrm{lp}(Y)=\left(\frac{5+|Y|}{6}\right)^{\alpha},\qquad \alpha=0.6,
\qquad
\mathrm{score}(Y)=\frac{\log p(Y\mid x)}{\mathrm{lp}(Y)}.
$$

（对数概率为负、越长的句子累计值越负，所以需要用长度惩罚避免模型偏向短句。）
**采样**：温度 $T$ 修改 logits 为 $z/T$ 再 softmax，$T<1$ 更确定、$T>1$ 更多样；top-k 只保留概率最高的 $k$ 个；top-p 保留累计概率达 $p$ 的最小集合，再做归一化采样。

### 11.2 KV Cache：推理加速的关键

没有 cache 时，生成第 $t$ 个 token 要把长度为 $t$ 的前缀重新过一遍所有层，总复杂度 $O(T^3)$ 量级。其实 decoder **因果自注意力**中，前面 token 的 $K,V$ 在每一层已经算过、且不会随新 token 改变（新 token 不能影响过去）：

- **Prefill**：一次并行处理整段 prompt，存下每一层每个头的 $K,V$ 到 cache；
- **Decode**：每步只输入新 token，计算它的 $Q,K,V$；$Q$ 与 cache 中所有历史 $K$ 做注意力，对历史 $V$ 加权；得到的新 $K,V$ 追加到 cache；
- 交叉注意力中由 encoder memory 产生的 $K,V$ 也可以每层算一次后缓存（不随解码步变化）；
- 因为有 cache，单步 decoder 自注意力的 $Q$ 只有 1 个位置，分数形状 $(B,h,1,t)$；不再需要显式的 causal mask（它只能看已缓存的过去，都是合法的；padding mask 仍需保留）。

**KV cache 显存**（每条样本，FP16，只计 decoder 自注意力，不计交叉注意力）：

$$
\text{bytes}=2\,(K,V)\times N_{\text{layers}}\times B\times h\times d_k\times T\times \text{bytes/elem}.
$$

原版 base：$2\times6\times8\times64\times T\times2$ 字节 $=12{,}288\,T$ 字节，即每 token 12 KiB，$T=1024$ 时约 12 MiB / 条序列。这也是为什么现代模型要发明 MQA/GQA 减少 KV cache（见下节）。

**注意**：cache 只涉及推理加速，不改变模型数学输出；训练通常不用 KV cache（整段并行、有 causal mask）。生成式模型里位置 id 必须对应真实绝对位置（RoPE/ learned PE 时尤其注意左 padding 和 cache 偏移）。

---

## 12. 从原版到现代 Transformer

原版架构是一个起点，现代模型大多保留「注意力 + FFN + 残差 + 归一化」骨架，改动集中在以下几点。下表是**常见选择，不是统一标准**。

| 组件 | 原版 2017 | 现代常见做法 |
|---|---|---|
| 整体结构 | Encoder + Decoder | GPT/LLaMA 系 decoder-only；BERT 系 encoder-only；T5/Whisper 仍 encoder-decoder |
| 归一化位置 | Post-LN | Pre-LN（+ 最终 norm） |
| 归一化类型 | LayerNorm | RMSNorm |
| FFN 激活 | ReLU | GELU；SwiGLU（门控） |
| FFN 宽度 | $4d$ | $4d$ 或 SwiGLU 的约 $8d/3$；MoE 更多专家 |
| 位置信息 | 正弦绝对位置编码 | 学习绝对 PE（BERT/GPT-2）、RoPE（LLaMA/Qwen 等）、ALiBi、相对偏置（T5） |
| 注意力头 | 全部头独立 $K,V$（MHA） | GQA / MQA（分组共享 K/V） |
| 线性层 bias | 有 | 许多现代 LLM 去掉 bias |
| Dropout | 0.1 | 大语料预训练常设 0 或很小 |
| 注意力实现 | 显式 $O(n^2)$ 矩阵 | FlashAttention（数学等价，省显存带宽）；长上下文稀疏/线性变体 |
| 输出层权重 | 三处共享 | 各模型不同（有的绑定、有的不绑） |
| 目标 | 机器翻译 seq2seq 交叉熵 | 自回归 next-token prediction 为主 |

### 12.1 Pre-LN + RMSNorm

**Pre-LN**：

$$
x_{l+1}=x_l+\mathrm{Sublayer}(\mathrm{LN}(x_l)),
\qquad \text{最后在输出头前加 final LN}.
$$

**RMSNorm**：

$$
\mathrm{RMSNorm}(x)=\gamma\odot\frac{x}{\sqrt{\frac1d\sum_j x_j^2+\epsilon}}.
$$

它不减均值、没有 $\beta$，只按均方根缩放，更快且效果相当。注意它和 LayerNorm 的权重不通用。

### 12.2 RoPE 旋转位置编码

对 $d$ 维向量按位置 $m$ 做分块旋转（每对分量 $(x_{2i},x_{2i+1})$，$i=0,\dots,d/2-1$），角度 $\theta_i=b^{-2i/d}$（$b$ 常取 10000，长上下文模型会调大）：

$$
\begin{aligned}
x'_{2i}   &= x_{2i}\cos(m\theta_i) - x_{2i+1}\sin(m\theta_i),\\
x'_{2i+1} &= x_{2i}\sin(m\theta_i) + x_{2i+1}\cos(m\theta_i).
\end{aligned}
$$

**只对 $Q,K$ 施加旋转**（$V$ 不变）。它的美妙之处：

$$
\langle R_m q,\;R_n k\rangle = \langle q,\;R_{n-m} k\rangle,
$$

即注意力分数只依赖**相对位置差** $n-m$，且不增加参数；通过调整 base 等可以扩展上下文。它是目前主流 LLM 的位置编码方案。

### 12.3 ALiBi

不加位置向量，而在注意力分数上加一个头相关的线性偏置：

$$
\text{score}_{ij}\;\leftarrow\;\text{score}_{ij}-m_h\,(i-j),\qquad j\le i,
$$

$m_h$ 是每个头固定的斜率（常按几何序列取不同值）。距离越远惩罚越大；无需学习参数，对长于训练长度的序列外推较好。

### 12.4 MQA / GQA

- **MHA**：$h$ 个 query 头各有自己的 K、V 头；
- **MQA**（Multi-Query Attention）：所有 query 头**共享同一组** K、V 头，KV cache 变成 $1/h$；
- **GQA**（Grouped-Query Attention）：把 $h$ 个 query 头分成 $G$ 组，每组共享一组 K、V（$G=1$ 即 MQA，$G=h$ 即 MHA）。kv cache 缩小为 MHA 的 $G/h$，质量接近 MHA。LLaMA-2/3、Mistral 等常用。

### 12.5 FlashAttention（不是新模型，只是更快的精确注意力）

普通实现把 $S=QK^{\top}$（$n\times n$）与 softmax 矩阵写入 GPU 显存（HBM），再读出来做 $\alpha V$，长序列时显存带宽成为瓶颈且 $O(n^2)$ 内存爆掉。FlashAttention：

- 把 Q/K/V 沿序列维分块（tiling），在片上 SRAM 中逐块计算；
- 用 **online softmax**：边遍历 key 块边维护当前最大值 $m$ 和归一化和 $\ell$，用新块更新 $m,\ell$ 并重缩放累加输出，不需要先看完整行；
- 反向传播时**重计算**注意力矩阵而不是存储它，用额外计算换显存；
- 数学上与标准注意力**完全等价**（非近似），显存从 $O(n^2)$ 降到 $O(n)$，实际速度大幅提升。

### 12.6 其它长上下文与稀疏化

- **滑动窗口/局部注意力**：每个 token 只看附近窗口，可叠层扩大感受野（Longformer、Mistral sliding window）；
- **稀疏注意力**：只算部分 $(i,j)$ 对；
- **线性注意力 / 核方法**：用可分解的相似度替代 softmax，使复杂度 $O(n)$；
- **MoE（混合专家）**：FFN 换成很多个专家，路由器对每个 token 选 top-$k$ 个专家（稀疏激活），总参数很大但每 token 计算小；需要负载均衡辅助损失；
- **状态空间模型（如 Mamba）** 是另一条非 Transformer 的长序列路线，可作延伸了解。

### 12.7 三种主流架构家族

| 家族 | 代表 | 注意力 | 训练目标 | 适合 |
|---|---|---|---|---|
| Encoder-only | BERT | 双向自注意力 | Masked LM（随机遮词预测）、NSP 等 | 理解、分类、检索表示 |
| Decoder-only | GPT、LLaMA、Qwen | 因果自注意力（无交叉注意力） | 自回归 next-token prediction | 生成、对话、in-context learning |
| Encoder-Decoder | 原版、T5、Whisper | 编码器双向 + 解码器因果 + 交叉注意力 | 条件生成（翻译、摘要、语音转录） | 输入→输出序列映射 |

**Vision Transformer (ViT)**：把图像切成 $16\times16$ 的 patch，每个 patch 展平后经线性层投影成 token embedding（等价于卷积核=patch 的卷积），加位置编码后直接送入标准 **Encoder**，最后取 `[CLS]` token 或池化做分类。它把图像当作 patch 序列，证明 Transformer 不限于文本。

---

## 13. 常见误区与排错清单

1. **$d_k$ 与 $d_{\text{model}}$ 混淆**：每个头的维度是 $d_k=d_{\text{model}}/h$，缩放分母是 $\sqrt{d_k}$，不是 $\sqrt{d_{\text{model}}}$。
2. **多头 reshape 顺序错**：$(B,T,d)\to(B,T,h,d_k)\to(B,h,T,d_k)$ 要先 reshape 再 transpose；拼接时是逆过程。直接按 $(B,T,h,d_k)$ 算矩阵乘会错（把头和序列混在一起）。
3. **softmax 轴错**：是「每个 query 对 key 的分布」，对最后一个维度（key 轴）做 softmax；检查行和是否为 1，而不是列。
4. **mask 加到 0**：屏蔽应把分数改成 $-10^9$ 或 $-\infty$ 再 softmax；加 0 无效，softmax 后再乘 mask 忘记重新归一化会导致行和不等于 1。
5. **causal mask 把对角线也挡了**：只能挡 $j>i$（`triu(k=1)`）；否则当前位置也看不到自己甚至整行全屏蔽 → NaN。
6. **encoder 也加 causal mask / cross 加 causal mask**：encoder 自注意力双向（只挡源 padding）；decoder→encoder 的 cross 没有因果性，只挡源 padding。
7. **整行被 mask 产生 NaN**：padding 的 query 行可能全被屏蔽或 padding mask 分布异常，保证至少一个可见 key；训练 loss 忽略 pad 位置。
8. **混淆 self / cross 的 Q 来源**：self 的 Q、K、V 同源；cross 的 Q 来自 decoder，K/V 来自 encoder memory；K/V 投影矩阵每层每头各自独立。
9. **位置编码与嵌入拼接/顺序**：原版是**相加**到 $\sqrt d\,E[x]$ 上，不是 concat（concat 会改变 $d_{\text{model}}$）；正弦编码奇偶维对应 sin/cos，别把 interleaved 与 half-half 混用。
10. **忘了 $\sqrt{d_{\text{model}}}$ 缩放嵌入**：复现原版时嵌入要乘；跟输出 logits 缩放是另一回事。
11. **LayerNorm 的轴错**：对最后一维 $d_{\text{model}}$（逐 token 的特征）归一化，不是对序列/batch 维；$\gamma,\beta$ 每个特征一份。RMSNorm 没有均值项/偏移 $\beta$。
12. **Post-LN 与 Pre-LN 混用**：两种公式和预训练权重不兼容；看代码先确认残差是在 LN 里还是外，以及有没有 final LN。
13. **训练/推理的 dropout、shift 错位**：dropout 只在 train；`tgt_in` 与 `tgt_out` 必须错开一位；自回归训练靠 causal mask 防未来泄漏（不是不喂未来 token，而是喂了但挡住）。
14. **用了 softmax 后再做交叉熵**：`F.cross_entropy` 输入是 logits；若自己输出用了 log_softmax 别再 softmax。数值稳定用「减最大值」的 softmax。
15. **训练根本没学/发散**：检查 warmup、学习率峰值、没有 mask 泄漏、loss 是否忽略 pad、输入 embedding scale、是否 eval 时忘了关 dropout。
16. **把注意力权重当严格解释**：注意力权重表示信息混合比例，不等于因果重要性或可解释归因；不同头/层模式也不同。
17. **以为没有位置编码也能区分词序**：无 PE 的 Transformer 对 token 重排等变，句子顺序信息无法区分；必须注入位置。
18. **PyTorch API mask 语义不同**：`nn.MultiheadAttention` 的 `key_padding_mask`（及布尔 `attn_mask`）True 表示屏蔽；而 `F.scaled_dot_product_attention` 的布尔 `attn_mask` True 表示参与注意力。移植/手写时务必核对版本文档与 dtype，建议自己的 mask 约定固定为「True=屏蔽」，进 attention 前统一取反/填充。
19. **$W^O$ 的输入维度**：是 $h d_v$ 不是 $d_v$；$h d_v$ 一般要等于 $d_{\text{model}}$ 才能接残差；若改了 $d_v$ 要相应调 $W^O$ 形状。
20. **参数量被重复计**：绑定嵌入/输出层权重只算一次；推理 KV cache 不算参数；head 分成多份不增加参数（只是 reshape）。

---

## 14. 自测题与参考答案

先自己写，再对照下方答案。

**Q1** 写出缩放点积注意力公式和各张量形状。注意力权重的每一行/列分别满足什么？
**Q2** 为什么除以 $\sqrt{d_k}$？请用方差解释；base 的 $\sqrt{d_k}$ 是多少？
**Q3** base 配置下一个自注意力模块（$W^Q,W^K,W^V,W^O$+bias）有多少参数？一个 FFN 呢？
**Q4** Encoder 自注意力、Decoder 自注意力、Decoder 交叉注意力分别用什么 mask？
**Q5** 为什么训练时能把完整目标序列一次送进 Decoder？右移一位是为了什么？
**Q6** 写出 Post-LN 和 Pre-LN 的公式，各有什么直觉和注意点。
**Q7** 多头注意力如何从 $(B,T,d)$ 得到 $(B,h,T,d_k)$？$W^O$ 的输入输出形状？
**Q8** 原版中一个 decoder 层有几个子层？写出各归一化前后的变量。
**Q9** 写一个 base 模型的 KV cache 公式；FP16、$T=1024$、$B=1$ 时自注意力 KV cache 大约多大？
**Q10** 为什么去掉位置编码后 Transformer 无法区分词序？举一个例子。
**Q11** 自注意力的时间/显存复杂度；什么情况下 FFN/线性层比注意力更耗计算？
**Q12** 标签平滑的目标分布和 loss 是什么？为什么用？
**Q13** beam search 为什么需要长度惩罚？
**Q14** RoPE 和 ALiBi 分别怎么注入位置信息？MQA/GQA 节省了什么？
**Q15** 原版 $PE$ 的任意位置为何可以由相对偏移线性变换得到？这对模型有什么用？

### 参考答案（简明）

1. $\mathrm{softmax}(QK^{\top}/\sqrt{d_k})V$；$Q:(B,h,T_q,d_k)$，$K:(B,h,T_k,d_k)$，$V:(B,h,T_k,d_v)$，权重 $(B,h,T_q,T_k)$，输出 $(B,h,T_q,d_v)$。权重**每行和为 1**（query 分布），列一般不等 1。
2. 若 $q,k$ 分量独立均值 0 方差 1，点积方差 $\approx d_k$、标准差 $\sqrt{d_k}$；不缩放会让 softmax 饱和、梯度消失。base $d_k=64$，$\sqrt{d_k}=8$。
3. 自注意力 $4d^2+4d=1{,}050{,}624$；FFN $2d\,d_{ff}+d_{ff}+d=2{,}099{,}712$（$d=512,d_{ff}=2048$）。
4. Encoder 自注意力：源 padding mask；Decoder 自注意力：causal mask + 目标 padding mask；cross：源 padding mask（对源无因果限制）。
5. causal mask 保证位置 $t$ 只能看到 $\le t$ 的输入，所有位置可并行；右移使位置 $t$ 的输入是前缀 $y_{\le t}$，其输出用来预测 $y_{t+1}$，也避免把答案本身作为输入泄漏（训练目标与输入差一位）。
6. Post-LN：$x_{l+1}=\mathrm{LN}(x_l+\mathrm{Sublayer}(x_l))$，原版；Pre-LN：$x_{l+1}=x_l+\mathrm{Sublayer}(\mathrm{LN}(x_l))$ + final LN，现代深层更稳定。权重不能直接互换。
7. linear→$(B,T,h d_k)$→reshape $(B,T,h,d_k)$→transpose(1,2) 得 $(B,h,T,d_k)$；输出逆变换后 $(B,T,h d_v)$→reshape $(B,T,d)$→乘 $W^O\in\mathbb{R}^{h d_v\times d}$。
8. 三个子层：masked self-attn、cross-attn、FFN。$Y_1=\mathrm{LN}(Y+\mathrm{MSA}(Y))$，$Y_2=\mathrm{LN}(Y_1+\mathrm{Cross}(Y_1,M))$，$Y_3=\mathrm{LN}(Y_2+\mathrm{FFN}(Y_2))$（原版 Post-LN）。
9. 字节数 $=2 N_{\text{layers}}B h d_k T\times$ 每元素字节；base FP16：$2\times6\times1\times8\times64\times1024\times2=12{,}582{,}912$ B $=12$ MiB。若用 GQA 则 $h$ 换成 KV 头数。
10. 没有 PE，自注意力对 token 是置换等变、FFN 逐位置，输入排列只会让输出同样排列；例如「狗咬人」与「人咬狗」词袋相同，模型表示无法区分。需位置编码。
11. 自注意力 $O(T^2 d)$ 时间、$O(hT^2)$ 分值内存；线性投影 $O(Td^2)$、FFN $O(Td\,d_{ff})$。$T\ll d$ 时 FFN/投影主导，$T\gg d$ 时注意力主导。
12. $q(k)=(1-\epsilon)\mathbf{1}[k=y]+\epsilon/\lvert V\rvert$；loss 是 $q$ 与模型分布 $p$ 的交叉熵。防止过度自信、改善泛化/BLEU；原版 $\epsilon=0.1$。
13. 对数概率都是负的，越长的句子累计 log-prob 越小，若直接比较会系统性偏向短句；除以长度惩罚 $\mathrm{lp}(Y)=((5+|Y|)/6)^\alpha$ 平衡长度，原版 $\alpha=0.6$。
14. RoPE：对 $Q,K$ 的每对分量按位置角 $m\theta_i$ 旋转，使内积只依赖相对位置差，无额外参数；ALiBi：在分数上加头相关线性偏置 $-m_h(i-j)$，无需位置嵌入。MQA/GQA 使多个 query 头共享 K/V 头，减少 KV cache 的显存/带宽（$1/h$ 或 $G/h$）。
15. 每个频率对 $(\sin,\cos)$ 前进 $k$ 步是一个旋转矩阵：$[\sin((p+k)\omega),\cos((p+k)\omega)]^{\top}=R(k\omega)[\sin(p\omega),\cos(p\omega)]^{\top}$。因此模型能方便地用线性变换表示相对偏移，$PE(p)^{\top}PE(p+k)$ 只依赖 $k$。

---

## 15. 参考资料与阅读路线

### 15.1 配套代码怎么读

打开 [transformer_numpy.py](transformer_numpy.py)，建议按下面顺序对照本文：

| 代码位置 | 对应内容 |
|---|---|
| `softmax`、`layer_norm`、`sinusoidal_pe` | 第 3、7 节基础算子 |
| `scaled_dot_product_attention` | 第 4 节单头公式 + 数值算例/因果 mask |
| `MultiHeadAttention` | 第 5 节；看 `split_heads` 的 reshape/transpose 和 `scores` 的 mask/softmax |
| `PositionwiseFFN` | 第 6 节 |
| `EncoderLayer` / `DecoderLayer` | 第 8 节；看 Post-LN 的残差位置、decoder 三个子层顺序 |
| `make_padding_mask` / `make_causal_mask` | 第 4.4 节 |
| `Transformer.encode` / `decode` | 第 8–9 节完整前向和形状 |
| `Transformer.greedy_decode` | 第 11 节推理循环（未做 KV cache，便于看公式） |
| `print_attention_example` / `run_self_checks` | 第 4.5 节手算结果和因果/padding 自检 |

运行方式（只需 NumPy）：

```powershell
python transformer_numpy.py
```

你会看到：第 4.5 节的三 token 注意力权重、一个微型 Transformer 的 `src ids → memory → logits` 形状、一个 greedy 解码示例，以及三条自检（softmax 行和为 1、因果 mask 不泄漏未来、padding 不影响合法 token）。

### 15.2 推荐阅读顺序

1. **先精读**：本文第 3–8 节 + 配套代码，能手写 MHA/EncoderLayer 就过关；
2. **原论文**：Vaswani et al. 2017（重点 Section 3、5、模型图 Figure 1、Table 1/2）；
3. **可视化**：Jay Alammar, *The Illustrated Transformer*（直觉最佳）；
4. **逐行代码**：Harvard NLP, *The Annotated Transformer*（PyTorch 版）；
5. **现代演进**：RoPE、ALiBi、GQA、FlashAttention、SwiGLU/RMSNorm 对应论文；
6. **大模型视角**：GPT-3/BERT/T5/ViT 论文与 LLaMA 技术报告。

### 15.3 参考文献

- Vaswani et al., *Attention Is All You Need*, 2017. arXiv:1706.03762
- Bahdanau, Cho, Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*, 2015. arXiv:1409.0473（注意力起源）
- Ba, Kiros, Hinton, *Layer Normalization*, 2016. arXiv:1607.06450
- Devlin et al., *BERT*, 2019. arXiv:1810.04805
- Radford et al., *GPT-2*, 2019（decoder-only / Pre-LN 常用化）
- Raffel et al., *T5*, 2020. arXiv:1910.10683
- Brown et al., *GPT-3*, 2020. arXiv:2005.14165
- Dosovitskiy et al., *ViT*, 2021. arXiv:2010.11929
- Su et al., *RoFormer: Rotary Position Embedding*, 2021. arXiv:2104.09864
- Press, Smith, Lewis, *Train Short, Test Long (ALiBi)*, 2022. arXiv:2108.12409
- Ainslie et al., *GQA*, 2023. arXiv:2305.13245
- Dao et al., *FlashAttention*, 2022. arXiv:2205.14135
- Shazeer, *GLU Variants Improve Transformer*, 2020. arXiv:2002.05202
- Zhang, Sennrich, *Root Mean Square Layer Normalization*, 2019. arXiv:1910.07467
- Jay Alammar, *The Illustrated Transformer*, 2018（博客）
- Harvard NLP, *The Annotated Transformer*, 2018（博客/代码）

---

> **一句话总结**：Transformer = 「token 嵌入 + 位置编码」→ 若干层「多头注意力（QKᵀ 缩放、softmax、加权 V）+ FFN，每步残差 + LayerNorm」；Encoder 双向看源、Decoder 因果看已生成目标并通过交叉注意力看源；训练用右移目标 + 因果 mask 并行算逐词交叉熵，推理自回归（可加 KV cache）。
