import torch
from torch import nn

from gpt2 import GPTModel, SimpleTokenizer
from finetune_spam import classify_text


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = SimpleTokenizer()
    max_length = 139  # same length used during training

    # Build the exact same GPT-2 architecture with the 2-class spam head
    model = GPTModel(
        vocab_size=50257,
        emb_dim=768,
        max_length=1024,
        num_heads=12,
        num_layers=12,
        dropout=0.0,
        qkv_bias=True,
    )
    model.out_head = nn.Linear(768, 2)

    # Load your fine-tuned weights
    model.load_state_dict(torch.load("gpt2_spam.pth", map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    print("Spam classifier ready! Type a message (or 'quit' to exit).\n")
    while True:
        msg = input("Message: ").strip()
        if msg.lower() in ("quit", "exit", ""):
            break

        result = classify_text(msg, model, tokenizer, max_length, device)
        print(f"Prediction: {result}\n")
