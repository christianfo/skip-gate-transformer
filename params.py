def calculate_model_params(cfg) -> int:
    """
    Calculates the number of parameters for a GPT model given its config.
    Matches the Triton Operator in model.py.
    """
    # Embeddings
    params = cfg.vocab_size * cfg.n_embd  # tok_emb (tied with lm_head)
    params += cfg.n_context * cfg.n_embd  # pos_emb
    params += 2 * cfg.n_embd  # ln_f (LayerNorm final)

    # Blocks (Attention + MLP + LayerNorms)
    for i in range(cfg.n_layer):
        # Attention LayerNorm (ln1) + MLP LayerNorm (ln2)
        params += 2 * cfg.n_embd  # ln1: weight, bias
        params += 2 * cfg.n_embd  # ln2: weight, bias
        
        # CausalSelfAttention: qkv_proj (3*C*C + 3*C), out_proj (C*C + C)
        params += cfg.n_embd * (3 * cfg.n_embd) + (3 * cfg.n_embd)
        params += cfg.n_embd * cfg.n_embd + cfg.n_embd

        # MLP: fc1 (C * 4C + 4C), fc2 (4C * C + C)
        params += cfg.n_embd * (4 * cfg.n_embd) + (4 * cfg.n_embd)
        params += (4 * cfg.n_embd) * cfg.n_embd + cfg.n_embd

    # Skip Gates and Advanced Features
    if hasattr(cfg, 'max_router_skip') and cfg.max_router_skip > 0:
        # Cross-layer attention routing (content-dependent)
        if getattr(cfg, 'gate_type', None) == "cross_attn":
            D = getattr(cfg, 'cross_attn_dim', 32)
            # Shared projections: query, key, value, out + skip_ln
            params += cfg.n_embd * D  # skip_query
            params += cfg.n_embd * D  # skip_key
            params += cfg.n_embd * D  # skip_value
            params += D * cfg.n_embd  # skip_out
            params += 2 * cfg.n_embd  # skip_ln
        else:
            gate_type = getattr(cfg, 'gate_type', "mlp")
            
            # Minimum skip distance: 2 with a residual (distance 1 would double-count
            # innovation_{i-1}, which the residual already carries), 1 under
            # no_residual, where every inter-layer edge must be gated explicitly.
            # model._get_skip_sources applies the same rule.
            min_d = 1 if getattr(cfg, 'no_residual', False) else 2
            # Under no_residual the output head is one more gate target
            # (model._n_gate_targets): it reads the final window through gates.
            n_targets = cfg.n_layer + (1 if min_d == 1 else 0)

            for i in range(n_targets):
                # We need to know how many sources this layer has
                # Standard Contiguous Pattern
                end = i if min_d == 1 else i - 1
                num_sources = len(list(range(max(0, i - cfg.max_router_skip), end)))
                
                if num_sources > 0:
                    # One contiguous gate tensor per layer: a number per edge for
                    # scalar gates, a vector of n_embd for vector gates.
                    params += num_sources if gate_type == "scalar" else num_sources * cfg.n_embd

    # Optional Features
    if getattr(cfg, 'learnable_residual', False):
        params += cfg.n_layer  # Per-layer residual scalar
        
    if getattr(cfg, 'max_router_skip', 0) > 0 and not getattr(cfg, 'no_embedding_source', False):
        # Under no_embedding_source neither the LayerNorm nor the rows exist.
        # skip_emb_ln LayerNorm: weight (n_embd) + bias (n_embd)
        params += 2 * cfg.n_embd
        # The embedding source (-1) adds one row to each receiving layer's
        # layer_gate_weights, at distance i + 1, subject to the same minimum
        # distance as any other source (model._get_skip_sources). With a residual
        # that excludes layer 0, whose stream is the raw embedding already; under
        # no_residual nothing else carries the embedding in, so layer 0 keeps its
        # gate. The num_sources loop above counts only layer-to-layer sources.
        # Under no_residual the output head is one more gate target
        # (model._n_gate_targets); it owns an embedding row like any other target.
        n_targets = cfg.n_layer + (1 if min_d == 1 else 0)
        if getattr(cfg, 'reach_limited_embedding', False):
            emb_rows = sum(1 for i in range(n_targets)
                           if min_d <= i + 1 <= cfg.max_router_skip)
        else:
            emb_rows = max(0, n_targets - (min_d - 1))
        params += emb_rows if getattr(cfg, 'gate_type', 'scalar') == 'scalar'             else emb_rows * cfg.n_embd

    return params


if __name__ == "__main__":
    import argparse
    from dataclasses import dataclass

    @dataclass
    class SimpleConfig:
        vocab_size: int = 50257
        n_context: int = 256
        n_layer: int = 12
        n_head: int = 12
        n_embd: int = 768
        max_router_skip: int = 0

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-embd", type=int, default=768)
    parser.add_argument("--max-skip", dest="max_router_skip", type=int, default=0)
    parser.add_argument("--gate-rank", type=int, default=0)
    args = parser.parse_args()

    cfg = SimpleConfig(
        n_layer=args.n_layer, 
        n_embd=args.n_embd, 
        max_router_skip=args.max_router_skip,
    )
    total = calculate_model_params(cfg)
    print(f"Model Parameters: {total:,}")
