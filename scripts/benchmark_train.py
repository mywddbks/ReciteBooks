import time, torch
from backend.model import TinyGPT, GPTConfig
from backend.tokenizer import Tokenizer

tok = Tokenizer.load("models/tokenizer.json")

def bench(n_layer, n_embd, n_head, batch, block, threads, bf16, steps=4):
    torch.set_num_threads(threads)
    model = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=block, n_layer=n_layer, n_head=n_head, n_embd=n_embd))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, tok.vocab_size, (batch, block)); y = torch.randint(0, tok.vocab_size, (batch, block))
    t0 = None
    for i in range(steps + 1):
        if i == 1:
            t0 = time.time()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    dt = (time.time() - t0) / steps
    return f"{dt:.2f}s/step {batch*block/dt:,.0f} tok/s params={model.num_parameters():,}"

print("cpu", torch.get_num_threads())
for cfg in [
    (6, 256, 8, 32, 128, 24, False),
    (6, 256, 8, 32, 128, 32, False),
    (6, 256, 8, 32, 128, 32, True),
    (6, 192, 6, 32, 128, 32, False),
    (4, 192, 6, 32, 128, 32, False),
    (4, 192, 6, 64, 128, 32, False),
    (6, 192, 6, 64, 128, 32, False),
    (6, 256, 8, 64, 128, 32, False),
]:
    try:
        print(cfg, bench(*cfg))
    except Exception as e:
        print(cfg, "FAILED", repr(e)[:200])
