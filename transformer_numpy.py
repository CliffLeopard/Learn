"""原版 encoder-decoder Transformer 的 NumPy 前向实现（配套《Transformer算法详解.md》）。

特点
----
* 只用 NumPy，不依赖深度学习框架；
* 按 Vaswani et al. (2017) 的原版结构实现：Post-LN、sinusoidal 位置编码、
  ReLU FFN、缩放点积注意力、多头注意力、共享词嵌入/输出投影；
* 只实现推理前向（不含反向传播、Dropout、训练循环）。
* 所有张量统一采用 (batch, seq_len, d_model) 的布局。

运行：
    python transformer_numpy.py
会打印一个小型算例、一个微型 Transformer 的形状追踪以及若干自检结果。

对应论文：Attention Is All You Need, https://arxiv.org/abs/1706.03762
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# 1. 基础算子
# ---------------------------------------------------------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定的 softmax：先每行减去最大值，再取指数并归一化。"""
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
               eps: float = 1e-5) -> np.ndarray:
    """Post-LN 用的 LayerNorm：在最后一个维度（特征维）上归一化。

    x: (..., d_model)。每个 token 单独计算均值/方差，与 batch、序列中其他 token 无关。
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def sinusoidal_pe(max_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """原版正弦位置编码，返回 (max_len, d_model)。

    PE[pos, 2i]   = sin(pos / base^(2i/d_model))
    PE[pos, 2i+1] = cos(pos / base^(2i/d_model))
    """
    assert d_model % 2 == 0, "d_model 需要为偶数（原版按 sin/cos 成对定义）"
    pe = np.zeros((max_len, d_model), dtype=np.float64)
    pos = np.arange(max_len, dtype=np.float64)[:, None]            # (L, 1)
    i = np.arange(d_model // 2, dtype=np.float64)[None, :]         # (1, d/2)
    angle = pos / base ** (2.0 * i / d_model)                       # (L, d/2)
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
):
    """单头缩放点积注意力，用于展示核心公式。

    q: (Tq, dk), k: (Sk, dk), v: (Sk, dv)
    mask: 可广播到 (Tq, Sk) 的布尔数组，True 表示该位置被屏蔽。
    返回: (输出 (Tq, dv), 注意力权重 (Tq, Sk))
    """
    dk = q.shape[-1]
    scores = q @ k.T / np.sqrt(dk)                       # (Tq, Sk)
    if mask is not None:
        scores = np.where(mask, -1e9, scores)           # 屏蔽位置变成极大的负数
    weights = softmax(scores, axis=-1)                   # 每一行是对 key 的分布
    return weights @ v, weights


# ---------------------------------------------------------------------------
# 2. 可学习模块
# ---------------------------------------------------------------------------

class MultiHeadAttention:
    """多头注意力（自注意力 / 交叉注意力共用）。

    self-attn:    forward(x, mask=...)              q,k,v 都来自 x
    cross-attn:   forward(y, context=memory, mask=...)  q 来自 y，k,v 来自 memory
    """

    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator,
                 init_std: float = 0.02):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.h = n_heads
        self.dk = d_model // n_heads          # 原版中 d_k = d_v = d_model / h

        def W(shape):
            return rng.normal(0.0, init_std, size=shape)

        # 把 h 个头的投影拼成一个大矩阵；与“每个头各自 W_i^Q”数学上等价。
        self.wq = W((d_model, d_model))       # X @ wq -> Q，再切成 h 个头
        self.wk = W((d_model, d_model))
        self.wv = W((d_model, d_model))
        self.wo = W((d_model, d_model))       # 多头 concat 之后的输出投影

    def __call__(self, x: np.ndarray, context: np.ndarray | None = None,
                 mask: np.ndarray | None = None):
        """x: (B, Tq, d)，context: (B, Sk, d)。

        mask 必须能广播到 (B, h, Tq, Sk)；True = 屏蔽。
        返回 (output (B, Tq, d), weights (B, h, Tq, Sk))。
        """
        ctx = x if context is None else context
        B, Tq, _ = x.shape
        Sk = ctx.shape[1]

        def split_heads(t: np.ndarray, T: int) -> np.ndarray:
            # (B, T, d) -> (B, T, h, dk) -> (B, h, T, dk)
            return t.reshape(B, T, self.h, self.dk).transpose(0, 2, 1, 3)

        q = split_heads(x @ self.wq, Tq)          # (B, h, Tq, dk)
        k = split_heads(ctx @ self.wk, Sk)        # (B, h, Sk, dk)
        v = split_heads(ctx @ self.wv, Sk)        # (B, h, Sk, dk)（原版 d_v = dk）

        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.dk)  # (B,h,Tq,Sk)
        if mask is not None:
            scores = np.where(mask, -1e9, scores)
        weights = softmax(scores, axis=-1)                        # (B,h,Tq,Sk)

        out = weights @ v                                         # (B,h,Tq,dk)
        # (B,h,Tq,dk) -> (B,Tq,h,dk) -> (B,Tq,d_model)：把各头拼接起来
        out = out.transpose(0, 2, 1, 3).reshape(B, Tq, self.d_model)
        return out @ self.wo, weights                             # 再过一个线性层


class PositionwiseFFN:
    """逐位置前馈网络：FFN(x) = ReLU(x W1 + b1) W2 + b2。"""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator,
                 init_std: float = 0.02):
        self.w1 = rng.normal(0.0, init_std, size=(d_model, d_ff))
        self.b1 = np.zeros(d_ff)
        self.w2 = rng.normal(0.0, init_std, size=(d_ff, d_model))
        self.b2 = np.zeros(d_model)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, x @ self.w1 + self.b1)     # (B, T, d_ff)
        return h @ self.w2 + self.b2                   # (B, T, d_model)


class EncoderLayer:
    """一个 encoder 层（原版 Post-LN）：
    H = LN(X + SelfAttn(X));  Z = LN(H + FFN(H))。
    """

    def __init__(self, cfg: "Config", rng: np.random.Generator):
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, rng)
        self.ffn = PositionwiseFFN(cfg.d_model, cfg.d_ff, rng)
        self.ln1_g = np.ones(cfg.d_model); self.ln1_b = np.zeros(cfg.d_model)
        self.ln2_g = np.ones(cfg.d_model); self.ln2_b = np.zeros(cfg.d_model)

    def __call__(self, x: np.ndarray, src_mask: np.ndarray):
        h = layer_norm(x + self.attn(x, mask=src_mask)[0], self.ln1_g, self.ln1_b)
        z = layer_norm(h + self.ffn(h), self.ln2_g, self.ln2_b)
        return z


class DecoderLayer:
    """一个 decoder 层（原版 Post-LN）。
    先因果自注意力，再对 encoder memory 做交叉注意力，最后 FFN。
    """

    def __init__(self, cfg: "Config", rng: np.random.Generator):
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, rng)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, rng)
        self.ffn = PositionwiseFFN(cfg.d_model, cfg.d_ff, rng)
        self.ln1_g = np.ones(cfg.d_model); self.ln1_b = np.zeros(cfg.d_model)
        self.ln2_g = np.ones(cfg.d_model); self.ln2_b = np.zeros(cfg.d_model)
        self.ln3_g = np.ones(cfg.d_model); self.ln3_b = np.zeros(cfg.d_model)

    def __call__(self, y: np.ndarray, memory: np.ndarray,
                 self_mask: np.ndarray, cross_mask: np.ndarray):
        # 1) masked self-attention：每个位置只能看自己和之前的 target token
        h = layer_norm(y + self.self_attn(y, mask=self_mask)[0],
                       self.ln1_g, self.ln1_b)
        # 2) cross-attention：Q 来自 decoder，K/V 来自 encoder 输出 memory
        h = layer_norm(h + self.cross_attn(h, context=memory, mask=cross_mask)[0],
                       self.ln2_g, self.ln2_b)
        # 3) position-wise FFN
        z = layer_norm(h + self.ffn(h), self.ln3_g, self.ln3_b)
        return z


# ---------------------------------------------------------------------------
# 3. 完整模型
# ---------------------------------------------------------------------------

@dataclass
class Config:
    vocab_size: int = 20
    d_model: int = 16
    n_heads: int = 4
    d_ff: int = 32
    num_layers: int = 2
    max_len: int = 32
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    seed: int = 0


def make_padding_mask(ids: np.ndarray, pad_id: int) -> np.ndarray:
    """ids: (B, S) -> (B, 1, 1, S) 的布尔屏蔽，True 表示 padding，不能作为 key 被注意。"""
    return (ids == pad_id)[:, None, None, :]


def make_causal_mask(length: int) -> np.ndarray:
    """(1, 1, T, T)：上三角（不含对角线）为 True，即位置 i 不能看 j > i。"""
    return np.triu(np.ones((length, length), dtype=bool), k=1)[None, None, :, :]


class Transformer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)

        # 共享的 token 嵌入矩阵；也用作输出层的权重（weight tying）。
        self.embed = rng.normal(0.0, 0.02, size=(cfg.vocab_size, cfg.d_model))
        self.pe = sinusoidal_pe(cfg.max_len, cfg.d_model)

        self.encoder_layers = [EncoderLayer(cfg, rng) for _ in range(cfg.num_layers)]
        self.decoder_layers = [DecoderLayer(cfg, rng) for _ in range(cfg.num_layers)]

    # -- 工具 ---------------------------------------------------------------
    def _embed(self, ids: np.ndarray) -> np.ndarray:
        """查表得到 token embedding，按原论文乘以 sqrt(d_model)，再加位置编码。"""
        B, T = ids.shape
        assert T <= self.cfg.max_len
        x = self.embed[ids] * np.sqrt(self.cfg.d_model)     # (B, T, d)
        return x + self.pe[:T][None, :, :]                  # 广播加位置编码

    # -- encoder ------------------------------------------------------------
    def encode(self, src_ids: np.ndarray, src_mask: np.ndarray | None = None) -> np.ndarray:
        """src_ids: (B, n) -> memory: (B, n, d)。"""
        if src_mask is None:
            src_mask = make_padding_mask(src_ids, self.cfg.pad_id)   # (B,1,1,n)
        x = self._embed(src_ids)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    # -- decoder ------------------------------------------------------------
    def decode(self, tgt_ids: np.ndarray, memory: np.ndarray,
               src_mask: np.ndarray,
               tgt_mask: np.ndarray | None = None) -> np.ndarray:
        """tgt_ids: (B, m)，memory: (B, n, d) -> logits: (B, m, vocab_size)。

        这里每次调用都重新计算整个目标前缀（便于对照公式）；实际生成会用 KV cache。
        """
        B, m = tgt_ids.shape
        if tgt_mask is None:
            pad = make_padding_mask(tgt_ids, self.cfg.pad_id)       # (B,1,1,m)
            causal = make_causal_mask(m)                            # (1,1,m,m)
            tgt_mask = pad | causal                                 # 广播成 (B,1,m,m)
        y = self._embed(tgt_ids)
        for layer in self.decoder_layers:
            y = layer(y, memory, tgt_mask, src_mask)
        return y @ self.embed.T                                    # (B, m, vocab)

    # -- 生成（贪婪解码，仅用于演示） ---------------------------------------
    def greedy_decode(self, src_ids: np.ndarray, max_new_tokens: int = 8) -> list[list[int]]:
        src_mask = make_padding_mask(src_ids, self.cfg.pad_id)
        memory = self.encode(src_ids, src_mask)
        B = src_ids.shape[0]
        ys = np.full((B, 1), self.cfg.bos_id, dtype=int)
        finished = np.zeros(B, dtype=bool)
        for _ in range(max_new_tokens):
            logits = self.decode(ys, memory, src_mask=src_mask)
            nxt = logits[:, -1, :].argmax(axis=-1)                  # 只看最后一个位置
            ys = np.concatenate([ys, nxt[:, None]], axis=1)
            finished |= (nxt == self.cfg.eos_id)
            if finished.all():
                break
        return ys.tolist()

    # -- 统计参数量 ---------------------------------------------------------
    def count_parameters(self) -> int:
        seen: set[int] = set()

        def visit(obj) -> int:
            if isinstance(obj, np.ndarray):
                if id(obj) in seen:
                    return 0
                seen.add(id(obj))
                return obj.size
            if isinstance(obj, (list, tuple)):
                return sum(visit(x) for x in obj)
            total = 0
            if hasattr(obj, "__dict__"):
                for value in vars(obj).values():
                    total += visit(value)
            return total

        return visit(self)


# ---------------------------------------------------------------------------
# 4. 演示与自检
# ---------------------------------------------------------------------------

def print_attention_example() -> None:
    """文档第 4 节的数值算例：3 个 token、dk=2。"""
    q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    k = q.copy()
    v = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.set_printoptions(precision=4, suppress=True)

    raw = q @ k.T
    weights = softmax(raw / np.sqrt(2), axis=-1)
    out = weights @ v
    print("【数值算例】Q=K=[[1,0],[0,1],[1,1]], V=[[1,2],[3,4],[5,6]], dk=2")
    print("原始分数 QK^T =\n", raw)
    print("缩放后 QK^T/sqrt(2) =\n", raw / np.sqrt(2))
    print("softmax 权重 α（每行和为 1）=\n", weights)
    print("输出 αV =\n", out)
    print("每行权重和 =", weights.sum(axis=1))

    causal = np.triu(np.ones((3, 3), dtype=bool), k=1)
    wc = np.where(causal, -1e9, raw / np.sqrt(2))
    wc = softmax(wc, axis=-1)
    print("加上因果 mask 后的权重 =\n", wc)
    print("因果注意力输出 =\n", wc @ v)


def run_self_checks(cfg: Config) -> None:
    """因果性 / padding 不变性 / softmax 归一化 三项自检。"""
    rng = np.random.default_rng(123)
    model = Transformer(cfg)

    src = np.array([[3, 4, 5, 6, 7, cfg.pad_id, cfg.pad_id],
                    [3, 8, 9, 10, cfg.pad_id, cfg.pad_id, cfg.pad_id]])
    tgt_in = np.array([[cfg.bos_id, 3, 4, 5],
                       [cfg.bos_id, 8, 9, 10]])
    src_mask = make_padding_mask(src, cfg.pad_id)

    logits = model.decode(tgt_in, model.encode(src, src_mask), src_mask=src_mask)
    assert logits.shape == (2, 4, cfg.vocab_size)

    # (a) softmax 每行归一化
    w = softmax(rng.normal(size=(5, 7)))
    assert np.allclose(w.sum(axis=-1), 1.0)

    # (b) 因果性：把目标序列最后一个 token 改掉，前 3 个位置的 logits 必须不变
    tgt_alt = tgt_in.copy()
    tgt_alt[:, -1] = 11
    memory = model.encode(src, src_mask)
    logits_alt = model.decode(tgt_alt, memory, src_mask=src_mask)
    assert np.allclose(logits[:, :-1], logits_alt[:, :-1], atol=1e-10), "mask 泄露了未来 token！"

    # (c) padding 不变性：源序列末尾再补一个 pad，合法 token 的 memory 不变
    src_pad = np.concatenate([src, np.zeros((2, 1), dtype=int)], axis=1)
    src_pad_mask = make_padding_mask(src_pad, cfg.pad_id)
    memory_pad = model.encode(src_pad, src_pad_mask)
    assert np.allclose(memory, memory_pad[:, :src.shape[1]], atol=1e-10), "padding 改变了合法 token 的表示！"

    print("自检通过：softmax 行和=1；因果 mask 无未来信息泄漏；padding 不影响合法位置。")


def main() -> None:
    np.set_printoptions(precision=4, suppress=True)
    print("=" * 78)
    print_attention_example()
    print("=" * 78)

    cfg = Config()
    print("【微型 Transformer】配置：", cfg)
    model = Transformer(cfg)
    src = np.array([[3, 4, 5, 6, 7, 0, 0],
                    [3, 8, 9, 10, 0, 0, 0]])
    tgt = np.array([[1, 3, 4, 5, 6],
                    [1, 8, 9, 10, 11]])
    src_mask = make_padding_mask(src, cfg.pad_id)
    memory = model.encode(src, src_mask)
    logits = model.decode(tgt, memory, src_mask=src_mask)
    print("src ids          :", src.shape)
    print("encoder memory   :", memory.shape)
    print("tgt ids          :", tgt.shape)
    print("decoder logits   :", logits.shape)
    print("参数量（tied）   :", f"{model.count_parameters():,}")
    print("贪婪解码示例     :", model.greedy_decode(src, max_new_tokens=5))

    # 多头注意力的形状追踪
    attn = model.encoder_layers[0].attn
    out, weights = attn(model._embed(src), mask=src_mask)
    print("MHA 输出 / 注意力权重形状:", out.shape, weights.shape)
    print("每行注意力权重和（应为 1）:", weights.sum(axis=-1)[0, 0])
    print("源序列第 0 个 padding 列作为 key 的权重（应为 0）:")
    print(weights[:, :, :, 5:].max(axis=-1))
    print("=" * 78)

    run_self_checks(cfg)


if __name__ == "__main__":
    main()
