import torch
from transformers import GPT2LMHeadModel

from gpt2 import GPTModel, SimpleTokenizer, generate_text


def load_pretrained_gpt2_weights(model, hf_model):
    sd = model.state_dict()
    hf_sd = hf_model.state_dict()

    with torch.no_grad():
        # 1. Copy token and position embeddings
        model.embedding.token_embedding.weight.copy_(hf_sd["transformer.wte.weight"])
        model.embedding.position_embedding.weight.copy_(hf_sd["transformer.wpe.weight"])

        # 2. Copy every Transformer block (12 blocks in GPT-2 small)
        for i, block in enumerate(model.blocks):
            prefix = f"transformer.h.{i}"

            # LayerNorm 1
            block.norm1.scale.copy_(hf_sd[f"{prefix}.ln_1.weight"])
            block.norm1.shift.copy_(hf_sd[f"{prefix}.ln_1.bias"])

            # Attention Q, K, V (HF packs all 3 into one tensor, transposed)
            qkv_w = hf_sd[f"{prefix}.attn.c_attn.weight"].T
            qkv_b = hf_sd[f"{prefix}.attn.c_attn.bias"]
            q_w, k_w, v_w = qkv_w.chunk(3, dim=0)
            q_b, k_b, v_b = qkv_b.chunk(3, dim=0)

            num_heads = len(block.attention.heads)
            q_w_heads = q_w.chunk(num_heads, dim=0)
            k_w_heads = k_w.chunk(num_heads, dim=0)
            v_w_heads = v_w.chunk(num_heads, dim=0)
            q_b_heads = q_b.chunk(num_heads, dim=0)
            k_b_heads = k_b.chunk(num_heads, dim=0)
            v_b_heads = v_b.chunk(num_heads, dim=0)

            for h, head in enumerate(block.attention.heads):
                head.query.weight.copy_(q_w_heads[h])
                head.key.weight.copy_(k_w_heads[h])
                head.value.weight.copy_(v_w_heads[h])
                head.query.bias.copy_(q_b_heads[h])
                head.key.bias.copy_(k_b_heads[h])
                head.value.bias.copy_(v_b_heads[h])

            # Attention output projection
            block.attention.out_proj.weight.copy_(hf_sd[f"{prefix}.attn.c_proj.weight"].T)
            block.attention.out_proj.bias.copy_(hf_sd[f"{prefix}.attn.c_proj.bias"])

            # LayerNorm 2
            block.norm2.scale.copy_(hf_sd[f"{prefix}.ln_2.weight"])
            block.norm2.shift.copy_(hf_sd[f"{prefix}.ln_2.bias"])

            # FeedForward (MLP) layers
            block.ff.net[0].weight.copy_(hf_sd[f"{prefix}.mlp.c_fc.weight"].T)
            block.ff.net[0].bias.copy_(hf_sd[f"{prefix}.mlp.c_fc.bias"])
            block.ff.net[2].weight.copy_(hf_sd[f"{prefix}.mlp.c_proj.weight"].T)
            block.ff.net[2].bias.copy_(hf_sd[f"{prefix}.mlp.c_proj.bias"])

        # 3. Copy final LayerNorm and output head (weight-tied with token embeddings)
        model.final_norm.scale.copy_(hf_sd["transformer.ln_f.weight"])
        model.final_norm.shift.copy_(hf_sd["transformer.ln_f.bias"])
        model.out_head.weight.copy_(hf_sd["transformer.wte.weight"])

    return model


if __name__ == "__main__":
    print("Loading pretrained GPT-2 (124M) weights...")
    hf_model = GPT2LMHeadModel.from_pretrained("gpt2")
    hf_model.eval()

    # Build OUR own GPTModel with GPT-2 small settings
    max_length = 1024
    model = GPTModel(
        vocab_size=50257,
        emb_dim=768,
        max_length=max_length,
        num_heads=12,
        num_layers=12,
        dropout=0.0,
        qkv_bias=True,
    )

    load_pretrained_gpt2_weights(model, hf_model)
    model.eval()

    # Interactive prompt loop
    tokenizer = SimpleTokenizer()
    print("\nType a prompt and press Enter (type 'quit' to exit).\n")

    while True:
        prompt = input("Prompt: ").strip()
        if prompt.lower() in ("quit", "exit", ""):
            break

        input_ids = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)
        output_ids = generate_text(
            model,
            input_ids,
            max_new_tokens=40,
            max_length=max_length,
            temperature=0.8,
            top_k=40,
        )
        print("\n" + tokenizer.decode(output_ids[0].tolist()) + "\n")
