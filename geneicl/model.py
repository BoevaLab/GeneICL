import inspect, math, torch, torch.nn as nn

MAX_K = 10        # classification head width; tasks with K<MAX_K classes leave remaining cols unused
PCA_WHITEN = 0.5  # whitening exponent on PC scores (0=rotation only, 1=full whitening)


def rank_gauss_mid(y: torch.Tensor) -> torch.Tensor:
    """(B, n) -> per-row Gaussian rank scores with midranks: tied labels (censored point masses) share one score
    instead of rank_gauss's arbitrary argsort order."""
    ref = y.float().sort(-1).values.contiguous()
    lo = torch.searchsorted(ref, y.float().contiguous(), side="left")
    hi = torch.searchsorted(ref, y.float().contiguous(), side="right")
    uniform = ((lo + hi).float() * 0.5) / y.shape[-1]            # midrank + 0.5 over n (rank_gauss for distinct values)
    return (torch.erfinv(2 * uniform - 1) * math.sqrt(2)).to(y.dtype)


def rank_gauss(y: torch.Tensor) -> torch.Tensor:
    """(B, n) continuous labels -> per-row Gaussian rank scores. Monotone; removes marginal skew/outliers."""
    ranks = y.float().argsort(-1).argsort(-1).float()
    uniform = (ranks + 0.5) / y.shape[-1]
    return (torch.erfinv(2 * uniform - 1) * math.sqrt(2)).to(y.dtype)


@torch.no_grad()
def ecdf_transform(x: torch.Tensor, n_fit: int) -> torch.Tensor:
    """(B, n, G) -> rank-Gauss encoding: probit of each row's per-gene ECDF against the first n_fit (support) rows only.
    Midranks for ties (expression has many zeros), u = (midrank + 0.5) / (n_fit + 1) lies strictly in (0, 1). A row's
    value never depends on other non-support rows, so query chunking stays exact."""
    xt = x.float().transpose(1, 2).contiguous()                          # (B, G, n)
    ref = xt[..., :n_fit].sort(-1).values.contiguous()                   # (B, G, n_fit)
    lo = torch.searchsorted(ref, xt, side="left")
    hi = torch.searchsorted(ref, xt, side="right")
    u = ((lo + hi).float() * 0.5 + 0.5) / (n_fit + 1)
    del lo, hi, ref
    return (torch.erfinv(2 * u - 1) * math.sqrt(2)).transpose(1, 2).to(x.dtype)


class FourierEmbed(nn.Module):
    """Learned Fourier features of a scalar (here: a PC score): [sin(2 pi w x), cos(2 pi w x)] with learned
    frequencies w ~ N(0, sigma) shared across features, then a linear projection to embed_dim."""
    def __init__(self, n_freq, embed_dim, sigma=1.0):
        super().__init__()
        self.freq = nn.Parameter(sigma * torch.randn(n_freq))
        self.proj = nn.Linear(2 * n_freq, embed_dim)

    def forward(self, x):                                                # (...,) -> (..., embed_dim)
        ang = 2 * math.pi * x[..., None] * self.freq.to(x.dtype)
        return self.proj(torch.cat([ang.sin(), ang.cos()], dim=-1))


def get_mlp(n_in, n_hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.GELU(), nn.Linear(n_hidden, n_out))


class TableAttnBase(nn.Module):
    # Tables are (B, rows, cols, D). row_attn folds B*rows into the attention batch, so tokens attend within
    # each row (across features). col_attn transposes first, so tokens attend within each column (across samples).
    def row_attn(self, q, kv=None, **kwargs):
        n_batch, n_rows, n_cols, embed_dim = q.shape
        q, kv = (None if t is None else t.flatten(0, 1) for t in [q, kv])
        return self(q, kv, **kwargs).reshape(n_batch, n_rows, -1, embed_dim)

    def col_attn(self, q, kv=None, **kwargs):
        return self.row_attn(q.transpose(1, 2), None if kv is None else kv.transpose(1, 2), **kwargs).transpose(1, 2)


class TransformerBlock(nn.MultiheadAttention, TableAttnBase):
    # Subclasses nn.MultiheadAttention only to reuse its parameter layout (in_proj_weight, out_proj), which the
    # checkpoints' state-dict keys depend on. Attention itself is SDPA. _in_projection_packed is a private torch API.
    def __init__(self, embed_dim, num_heads, ssmax=False, use_mlp=True):
        super().__init__(embed_dim=embed_dim, num_heads=num_heads)
        self.ssmax_layer = QASSMax(num_heads=num_heads, head_dim=embed_dim // num_heads) if ssmax else None
        self.mlp = get_mlp(embed_dim, embed_dim * 2, embed_dim) if use_mlp else None
        self.ln_attn = nn.RMSNorm(embed_dim)
        self.ln_mlp = nn.RMSNorm(embed_dim) if use_mlp else None

    def forward(self, q, kv=None, q_max_idx=None, kv_max_idx=None):
        x, q = q, self.ln_attn(q)
        kv = q if kv is None else self.ln_attn(kv)
        if kv_max_idx is not None: kv = kv[..., :kv_max_idx, :]
        if q_max_idx is not None: x, q = x[..., :q_max_idx, :], q[..., :q_max_idx, :]
        x = x + self._attn(q, kv)
        del q, kv
        if self.mlp is None:
            return x
        return x + self.mlp(self.ln_mlp(x))

    def _attn(self, q, k):
        q, k, v = nn.functional._in_projection_packed(q, k, k, self.in_proj_weight, self.in_proj_bias)
        q, k, v = (t.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2) for t in [q, k, v])
        q = q if self.ssmax_layer is None else self.ssmax_layer(q=q, n=k.size(-2))
        out = nn.functional.scaled_dot_product_attention(q, k, v)
        del q, k, v
        return self.out_proj(out.transpose(-3, -2).flatten(-2, -1))

class PostNormICLBlock(TransformerBlock):
    """Post-norm variant of TransformerBlock (which is pre-norm), used for the recurrent ICL stage. Same
    attention / QASSMax / MLP / RMSNorm modules, norms applied after each residual:

        x = RMSNorm(x + Attn(x, KV))
        x = RMSNorm(x + MLP(x))

    KV is restricted to the first kv_max_idx positions (thinking + support) exactly as the pre-norm
    block, so query positions are queries-only and never enter K/V."""
    def forward(self, q, kv=None, q_max_idx=None, kv_max_idx=None):
        kv_full = q if kv is None else kv
        if kv_max_idx is not None:
            kv_full = kv_full[..., :kv_max_idx, :]
        if q_max_idx is not None:
            q = q[..., :q_max_idx, :]
        x = self.ln_attn(q + self._attn(q, kv_full))     # post-norm attention residual (raw q, raw KV)
        x = self.ln_mlp(x + self.mlp(x))                 # post-norm MLP residual
        return x


class QASSMax(nn.Module):  # query-aware scalable softmax (TabICLv2)
    # Scales queries by a learned function of log(#keys), so attention does not flatten out as the support grows.
    # query_mlp starts at zero, i.e. training starts from a purely length-dependent temperature.
    def __init__(self, num_heads, head_dim, n_hidden=64):
        super().__init__()
        self.base_mlp = get_mlp(1, n_hidden, num_heads * head_dim)
        self.query_mlp = get_mlp(head_dim, n_hidden, head_dim)
        nn.init.zeros_(self.query_mlp[-1].weight)
        nn.init.zeros_(self.query_mlp[-1].bias)

    def forward(self, q, n):
        logn = q.new_tensor(math.log(max(1, n))).view(1, 1)
        return self.base_mlp(logn).view(1, self.num_heads, 1, self.head_dim) * (1 + torch.tanh(self.query_mlp(q))) * q

    @property
    def num_heads(self): return self.base_mlp[-1].out_features // self.head_dim
    @property
    def head_dim(self): return self.query_mlp[0].in_features


class InducedTransformerBlock(TableAttnBase): # Bottleneck attention in the column axis over a few rows instead of full attention
    def __init__(self, embed_dim, num_heads, n_inducing, ssmax=False):
        super().__init__()
        self.tfm1 = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, ssmax=ssmax, use_mlp=False)
        self.tfm2 = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, use_mlp=False)
        self.inducing_vectors = nn.Parameter(0.02 * torch.randn(1, n_inducing, embed_dim))

    def forward(self, q, kv=None, q_max_idx=None, kv_max_idx=None):
        kv = self.tfm1(self.inducing_vectors.expand(q.shape[0], -1, -1), q if kv is None else kv, kv_max_idx=kv_max_idx)
        return self.tfm2(q, kv, q_max_idx=q_max_idx)


class QueryContextBlock(TableAttnBase):
    """Query-set context in the column axis (transductive, GeneICL_clf / GeneICL_reg): n_inducing vectors summarize
    the query rows of each column (tfm1: inducing <- queries), then every query row reads that summary (tfm2,
    residual). Support rows pass unchanged, so the support encoding never depends on the query set, and query rows see
    each other only through the permutation-invariant summary."""
    def __init__(self, embed_dim, num_heads, n_inducing):
        super().__init__()
        self.tfm1 = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, ssmax=True, use_mlp=False)
        self.tfm2 = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, use_mlp=False)
        nn.init.zeros_(self.tfm2.out_proj.weight); nn.init.zeros_(self.tfm2.out_proj.bias)
        self.inducing_vectors = nn.Parameter(0.02 * torch.randn(1, n_inducing, embed_dim))

    def forward(self, q, kv=None, n_train=0):
        qry = q[:, n_train:]
        summary = self.tfm1(self.inducing_vectors.expand(q.shape[0], -1, -1), qry)
        return torch.cat([q[:, :n_train], self.tfm2(qry, summary)], 1)


class BottleneckRowBlock(nn.Module): # Same bottleneck attention but also over the row axis
    """CLS-bottleneck row attention: CLS<-[CLS+genes], then genes<-CLS.
    For full self-attention over all tokens (full_attn ablation) use a plain TransformerBlock instead."""
    def __init__(self, embed_dim, num_heads, n_cls, cls_ffn=True):
        super().__init__()
        self.n_cls = n_cls
        # cls_ffn=False drops the FFN after the CLS<-[CLS+genes] attention (the gene->CLS step)
        self.cls_attn = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, ssmax=False, use_mlp=cls_ffn)
        self.gene_attn = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, ssmax=False)

    def row_attn(self, emb):
        cls = self.cls_attn.row_attn(emb[:, :, :self.n_cls], emb)
        return torch.cat([cls, self.gene_attn.row_attn(emb[:, :, self.n_cls:], cls)], dim=2)


class GeneICL(nn.Module):
    """ICL transformer for fixed-size gene expression: regression (scalar head) and classification (MAX_K logits).

    is_cls=False -> regression preds; is_cls=True -> class logits; is_cls=(B,) tensor (training) -> per-item labels.
    enc_mode: "bottleneck" (GeneICL) or "full" (full row attention, ablation).
    pca_var: the model reads per-dataset PCs covering this fraction of the support set's variance.
    feat_transform: per-gene encoding before the PCA, "zscore" (trm_segmented8, GeneICL_clf / GeneICL_reg) or
    "rank_gauss" (ecdf_transform; C20RFbal, R20RFs20Yv).
    n_qctx > 0 adds n_qctx query-context tokens per encoder block (QueryContextBlock; GeneICL_clf / GeneICL_reg).
    `model.query_ctx = False` turns them off at inference: every query row is then predicted from the support alone.
    task ("clf" / "reg"): a task-specific checkpoint; only that task's label embeddings and output head are built.
    None (trm_segmented8, or a full 1.1.0 state dict) builds both.
    n_fourier > 0 adds learned Fourier features of the PC scores (FourierEmbed, init std fourier_sigma).
    y_enc (continuous labels): "rank" = Gaussian rank scores only (argsort ranks, as in trm_segmented8); "rank_value" =
    midrank Gaussian scores plus the support-standardized value itself (clamped to +-10) through a second linear map,
    so the model sees the spacing of the labels and tied (censored) blocks share one code.
    """
    def __init__(self, n_genes=20021, embed_dim=128, n_blocks=3, nhead=8, n_think_rows=8,
                 n_cls_cols=4, n_cls_rows=4, loop_iters=8, enc_mode="bottleneck",
                 max_k=MAX_K, pca_var=0.9, enc_cls_ffn=True, feat_transform="zscore", n_fourier=0,
                 fourier_sigma=1.0, y_enc="rank", n_qctx=0, task=None):
        super().__init__()
        self.task = task
        assert enc_mode in ("bottleneck", "full"), enc_mode
        assert n_think_rows > 0, "the recurrent ICL stage needs n_think_rows > 0 (the thinking workspace)"
        assert 0 < pca_var <= 1, pca_var
        assert feat_transform in ("zscore", "rank_gauss"), feat_transform
        self.feat_transform = feat_transform
        self.n_cls_cols = n_cls_cols
        self.pca_var = pca_var
        self.max_k = max_k
        icl_dim = embed_dim * n_cls_cols

        self.x_embed = nn.Linear(2, embed_dim)
        # Dual label pathways: classification uses an Embedding (one freely-placed vector per class);
        # regression uses a Linear on the rank-gaussified scalar. A task-specific model builds only its own.
        assert task in (None, "clf", "reg"), task
        has_cls, has_num = task != "reg", task != "clf"
        if has_cls:
            self.y_embed_in_cls  = nn.Embedding(max_k, embed_dim)
            self.y_embed_icl_cls = nn.Embedding(max_k, icl_dim)
        if has_num:
            self.y_embed_in_num  = nn.Linear(1, embed_dim)
            self.y_embed_icl_num = nn.Linear(1, icl_dim)

        def _row_block():
            if enc_mode == "full":
                return TransformerBlock(embed_dim, nhead)
            return BottleneckRowBlock(embed_dim, nhead, n_cls=n_cls_cols, cls_ffn=enc_cls_ffn)

        self.col_blocks = nn.ModuleList([
            InducedTransformerBlock(embed_dim, nhead, n_inducing=n_cls_rows, ssmax=True) for _ in range(n_blocks)])
        self.row_blocks = nn.ModuleList([_row_block() for _ in range(n_blocks)])

        self.loop_iters = loop_iters     # recurrence depth of the ICL stage

        self.cls_tokens = nn.Parameter(0.02 * torch.randn(1, 1, n_cls_cols, embed_dim))
        self.thinking_rows = nn.Parameter(0.02 * torch.randn(1, n_think_rows, icl_dim))
        self.row_ln = nn.RMSNorm(embed_dim)
        self.out_ln = nn.RMSNorm(icl_dim)
        if has_num:
            self.out_mlp     = get_mlp(icl_dim, icl_dim * 2, 1)         # regression: scalar
        if has_cls:
            self.out_mlp_cls = get_mlp(icl_dim, icl_dim * 2, max_k)    # classification: MAX_K logits

        # Recurrent ICL stage: one post-norm block applied at every recurrence step, with the encoded problem kept
        # as fixed evidence E and a separate hidden state H.
        self._n_think = n_think_rows
        self.eqr_block = PostNormICLBlock(icl_dim, nhead, ssmax=True, use_mlp=True)
        # optional learned Fourier features of the PC scores; built last so the seeded init of everything above
        # matches the trm_segmented8 checkpoints
        self.fourier = FourierEmbed(n_fourier, embed_dim, fourier_sigma) if n_fourier > 0 else None
        # optional rank + value label encoding, also built last (the seeded init of everything above is unchanged)
        assert y_enc in ("rank", "rank_value"), y_enc
        self.y_enc = y_enc
        if y_enc == "rank_value" and has_num:
            self.y_val_in, self.y_val_icl = nn.Linear(1, embed_dim), nn.Linear(1, icl_dim)
        # optional query-set context, one block per encoder block, also built last
        self.query_ctx = n_qctx > 0       # inference-time switch: False skips the query context
        if n_qctx > 0:
            self.qctx_blocks = nn.ModuleList([QueryContextBlock(embed_dim, nhead, n_qctx) for _ in range(n_blocks)])

    @staticmethod
    def _rank_gauss_genes(x, n_fit):
        """Per-gene rank-Gauss of x (B, R, G) fitted on the n_fit support rows (the `rg` input view of the z-score
        checkpoints). A row's value v is ranked among the OTHER support rows (n_o = n_fit - 1 for a support row,
        n_fit for a query row): 0-based mid-rank m = #others < v + #others == v / 2, score Phi^-1((m + 0.5) / (n_o + 1)).
        Query rows are placed by the support's empirical CDF, so no query statistics enter."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().transpose(1, 2).contiguous()                # (B, G, R)
            ref = xf[..., :n_fit].sort(-1).values.contiguous()         # (B, G, n_fit)
            lo = torch.searchsorted(ref, xf, right=False).float()      # #support < v
            hi = torch.searchsorted(ref, xf, right=True).float()       # #support <= v
            is_sup = torch.zeros(xf.shape[-1], device=xf.device)
            is_sup[:n_fit] = 1.0                                       # a support row is one of its own ties
            u = (lo + (hi - lo - is_sup) / 2.0 + 0.5) / (n_fit - is_sup + 1.0)
            z = torch.erfinv(2.0 * u - 1.0) * math.sqrt(2.0)
        return z.transpose(1, 2).to(x.dtype)

    # ── label embedding routing ───────────────────────────────────────────────────────────────────
    def _y_emb(self, y, is_cls, cls_layer, num_layer, val_layer=None):
        """Route (B, T) labels to the correct embedding layer based on is_cls (True/False/(B,) tensor)."""
        if is_cls is True:
            return cls_layer(y.long())
        if self.y_enc == "rank_value":
            value = y.float().clamp(-10.0, 10.0).to(y.dtype)
            numeric = num_layer(rank_gauss_mid(y)[..., None]) + val_layer(value[..., None])
        else:
            numeric = num_layer(rank_gauss(y)[..., None])
        if is_cls is False:
            return numeric
        # mixed batch: evaluate both, torch.where picks per element
        # regression items are also looked up as classes (then discarded by torch.where), the clamp keeps their
        # cast values inside the embedding table
        classes = cls_layer(y.long().clamp(0, cls_layer.num_embeddings - 1))
        return torch.where(is_cls[:, None, None], classes, numeric)

    def _y_in(self, y, is_cls):
        return self._y_emb(y, is_cls, getattr(self, "y_embed_in_cls", None), getattr(self, "y_embed_in_num", None),
                           getattr(self, "y_val_in", None))

    def _y_icl(self, y, is_cls):
        return self._y_emb(y, is_cls, getattr(self, "y_embed_icl_cls", None), getattr(self, "y_embed_icl_num", None),
                           getattr(self, "y_val_icl", None))

    def _head(self, emb, n_skip, is_cls):
        feat = self.out_ln(emb[:, n_skip:])
        return self.out_mlp_cls(feat) if is_cls else self.out_mlp(feat)

    def reg_point(self, out):
        """Scalar point prediction from the regression head output (..., 1)."""
        return out[..., 0]

    def reg_elem_loss(self, pred, target):
        """Per-item squared error, shape of target."""
        return (pred[..., 0] - target) ** 2

    # ── recurrent ICL stage (segmented / TRM) ─────────────────────────────────────────────────
    #   encode_evidence -> E (fixed) ;  trm_init_state -> H0 ;  trm_recur -> N post-norm steps ;
    #   trm_predict -> query logits/preds. In segmented training E is re-encoded after every optimizer step while
    #   H is carried over (detached).
    def _evidence(self, rows_emb, n_think):
        """Fixed evidence E = [0_think, rows_emb]. rows_emb (B, n_rows, icl_dim) already carries the ICL
        y embedding on the support rows; thinking positions hold zero evidence."""
        B, _, D = rows_emb.shape
        return torch.cat([rows_emb.new_zeros(B, n_think, D), rows_emb], dim=1)   # (B, n_think+n_rows, D)

    def encode_evidence(self, x, y, is_cls, pca_fit_n=None):
        """Run the GeneICL encoder to the ICL evidence rows, build E=[0_think, rows_emb]. Returns (E, meta)."""
        rows_emb = self.forward(x, y, is_cls=is_cls, return_enc=True, pca_fit_n=pca_fit_n)  # (B, n_rows, icl_dim)
        n_train, n_think = y.shape[1], self._n_think
        E = self._evidence(rows_emb, n_think)                        # [0_think, rows_emb]
        return E, dict(n_train=n_train, kv_max=n_think + n_train, n_skip=n_think + n_train, n_think=n_think)

    def trm_init_state(self, E):
        """H0 = [ learned thinking_rows , 0 support , 0 query ]."""
        H = torch.zeros_like(E)
        H[:, :self._n_think] = self.thinking_rows.to(E.dtype).expand(E.shape[0], -1, -1)
        return H

    def trm_recur(self, H, E, kv_max, n_steps):
        """n_steps of post-norm recurrence with repeated evidence injection: H = eqr_block(H + E). Query rows
        never enter K/V (kv_max = thinking + support)."""
        for _ in range(int(n_steps)):
            H = self.eqr_block(H + E, kv_max_idx=kv_max)
        return H

    def trm_predict(self, H, meta, is_cls):
        """Query-row logits (is_cls=True) / scalar preds (is_cls=False) from state H (query never in K/V)."""
        return self._head(H, meta["n_skip"], is_cls)

    def _recurrent_icl(self, rows_emb, n_train, is_cls):
        """forward()'s ICL stage: loop_iters recurrence steps from H0, decode the query rows of the final H."""
        E = self._evidence(rows_emb, self._n_think)
        kv_max = self._n_think + n_train                                         # K/V = thinking + support
        return self._head(self.trm_recur(self.trm_init_state(E), E, kv_max, self.loop_iters), kv_max, is_cls)

    def forward(self, x: torch.Tensor, y: torch.Tensor, is_cls=False,
                return_enc: bool = False, pca_fit_n: int = None) -> torch.Tensor:
        """is_cls=False -> regression preds (B, n_query, 1); True -> class logits (B, n_query, MAX_K).
        return_enc=True returns the encoded ICL evidence rows (used by encode_evidence; is_cls may be a (B,) tensor)."""
        if self.task is not None and isinstance(is_cls, bool) and is_cls != (self.task == "clf"):
            raise ValueError(f"this is a {self.task} checkpoint, called with is_cls={is_cls}")
        n_batch, n_rows, n_cols = x.shape
        n_train = y.shape[1]
        n_fit = n_train if pca_fit_n is None else int(pca_fit_n)   # PCA/standardization FIT rows (default = support)

        # --- embed: mean-impute NaNs with train stats, standardize, then per-dataset PCA
        mask = ~torch.isfinite(x)
        x = x.masked_fill(mask, float('nan'))
        mean = torch.nan_to_num(torch.nanmean(x[:, :n_fit], dim=1, keepdim=True))
        x = torch.where(mask, mean.expand_as(x), x)
        if self.feat_transform == "zscore":
            if getattr(self, "rank_gauss_x", False):   # inference-time rank-Gauss input view (geneicl.Runner), then z-score
                x = self._rank_gauss_genes(x, n_fit)
                mean = x[:, :n_fit].mean(dim=1, keepdim=True)
            std = x[:, :n_fit].std(dim=1, unbiased=False, keepdim=True) + 1e-8
            x = ((x - mean) / std).clamp(-10.0, 10.0)
            gp = getattr(self, "gene_w_pow", None)
            if gp:  # inference-time gene weights (geneicl.Runner): gene support sd / the mean sd over genes, cap 5
                sd = std - 1e-8
                pos = sd > 0
                w = (sd / ((sd * pos).sum(-1, keepdim=True) / pos.sum(-1, keepdim=True).clamp_min(1))).clamp(max=5.0)
                x = (x.float() * w ** float(gp)).to(x.dtype)
        else:   # per-gene ECDF against the support rows (no re-standardization: tie-heavy genes keep low variance)
            gp = getattr(self, "gene_w_pow", None)
            if gp:  # inference-time gene weights (geneicl.Runner): support sd of the ECDF input / its mean
                sd = x[:, :n_fit].float().std(1, unbiased=False, keepdim=True)        # over genes with sd > 0, cap 5
                pos = sd > 0
                w = (sd / ((sd * pos).sum(-1, keepdim=True) / pos.sum(-1, keepdim=True).clamp_min(1))).clamp(max=5.0)
            x = ecdf_transform(x, n_fit)
            if gp:
                x = (x.float() * w ** float(gp)).to(x.dtype)

        # Per-dataset PCA on already-standardized x. Gram trick: decompose (T×T) not (G×G).
        # Fit on n_fit rows only; project all rows. fp32 required: eigh rejects bf16.
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            tr_mean = x32[:, :n_fit].mean(1, keepdim=True)
            centered = x32[:, :n_fit] - tr_mean
            gram = centered @ centered.transpose(-1, -2)          # (B, n_fit, n_fit)
            try:
                eigenvalues, eigenvectors = torch.linalg.eigh(gram)
            except torch.linalg.LinAlgError:   # ill-conditioned (e.g. rank-Gauss ties): fp64
                eigenvalues, eigenvectors = (t.float() for t in torch.linalg.eigh(gram.double()))
            eigenvalues = eigenvalues.flip(-1).clamp_min(0); eigenvectors = eigenvectors.flip(-1)
            cumvar = eigenvalues.cumsum(-1) / eigenvalues.sum(-1, keepdim=True).clamp_min(1e-12)
            # one PC count for the whole batch (the max over tasks): tensors stay rectangular, but the task with
            # the flattest spectrum sets the width for all
            n_pcs = int(((cumvar < self.pca_var).sum(-1) + 1).max().clamp(1, n_fit).item())
            sing_vals = eigenvalues[..., :n_pcs].clamp_min(1e-12).sqrt()
            loadings = centered.transpose(-1, -2) @ eigenvectors[..., :n_pcs] / sing_vals[:, None, :]  # (B, G, k)
            score_std = (sing_vals / math.sqrt(n_fit)).clamp_min(1e-8)
            # geometric interpolation between no whitening (every PC keeps PC1's scale) and full whitening
            # (unit variance): with PCA_WHITEN=0.5 each PC is divided by sqrt(own_std * pc1_std)
            scale = score_std ** PCA_WHITEN * score_std[:, :1] ** (1.0 - PCA_WHITEN)
            pc_scores = ((x32 - tr_mean) @ (loadings / scale[:, None, :])).clamp(-10.0, 10.0)
        pc_scores = pc_scores.to(x.dtype)
        pca_inp = torch.stack([pc_scores, torch.zeros_like(pc_scores)], dim=-1)  # mask=0: PCs are dense
        emb = self.x_embed(pca_inp)
        if self.fourier is not None:
            emb = emb + self.fourier(pc_scores)

        # support labels enter twice: here into every feature token (so the encoder can relate features to y),
        # and again below into the row token that the recurrent ICL stage reads
        emb[:, :n_train] += self._y_in(y, is_cls)[:, :, None, :]  # broadcast over gene/PC axis

        # --- alternating col / row encoder blocks (CLS-bottleneck attention)
        cls = self.cls_tokens.expand(n_batch, n_rows, -1, -1)
        emb = torch.cat([cls, emb], dim=2)                          # emb^0 (B, R, C, D)
        for i, (col_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks)):
            # only support rows are written into the inducing summary, so query rows can read it but never
            # influence each other or the support (no leakage across query rows)
            genes = col_block.col_attn(emb[:, :, self.n_cls_cols:], kv_max_idx=n_train)
            if self.query_ctx and n_rows > n_train:   # query rows read a summary of the query set
                genes = self.qctx_blocks[i].col_attn(genes, n_train=n_train)
            emb = torch.cat([emb[:, :, :self.n_cls_cols], genes], dim=2)
            emb = row_block.row_attn(emb)

        # --- fold CLS tokens into one ICL token per row
        emb = self.row_ln(emb[:, :, :self.n_cls_cols]).flatten(-2, -1)  # (B, R, icl_dim)

        # --- ICL stage: attach the ICL label embedding to the support rows
        emb[:, :n_train] += self._y_icl(y, is_cls)                  # (B, n_train, icl_dim)
        if return_enc:                                             # ICL evidence rows (used by encode_evidence)
            return emb
        return self._recurrent_icl(emb, n_train, is_cls)


# State-dict entries that inference never runs: the looped ICL block and continue head (kept in the training
# checkpoints only for the seeded initialization) and, in a task-specific checkpoint, the other task's label / output layers.
DEAD = ("loop_layers.", "trm_continue_head.")
DEAD_TASK = {"clf": ("y_embed_in_num.", "y_embed_icl_num.", "y_val_in.", "y_val_icl.", "out_mlp."),
             "reg": ("y_embed_in_cls.", "y_embed_icl_cls.", "out_mlp_cls.")}


def load_ckpt(path, device="cpu"):
    """Rebuild the model from a checkpoint's saved `arch` (keys the constructor does not take, e.g. training
    metadata, are ignored) and load its weights strictly. Resolves the class via the module global, so a
    subclass patched in as geneicl.model.GeneICL is used instead."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cls = globals()["GeneICL"]
    accepted = inspect.signature(cls.__init__).parameters
    arch = {k: v for k, v in ckpt["arch"].items() if k in accepted}
    if not any(k.startswith("qctx_blocks.") for k in ckpt["model"]):
        arch["n_qctx"] = 0                 # C20RFbal / R20RFs20Yv record n_qctx but were trained without query context
    model = cls(**arch)
    dead = DEAD + DEAD_TASK.get(arch.get("task"), ())      # full training state dicts load too: drop what never runs
    model.load_state_dict({k: v for k, v in ckpt["model"].items() if not k.startswith(dead)})
    return model.to(device).eval()
