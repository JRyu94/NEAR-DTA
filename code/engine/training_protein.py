import torch

REV = "08e4846e537177426273712802403f7ba8261b6c"

WEIGHT_SHA = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"

PROTOCOL = "full_esm2_t33_eval_1000res_128overlap_fp32_v1"

def windows(sequence):
    start = 0
    while True:
        end = min(start + 1000, len(sequence))
        yield start, end
        if end == len(sequence):
            break
        start += 872

@torch.inference_mode()
def encode(sequence, tokenizer, model, device):
    total = torch.zeros(len(sequence), 1280)
    counts = torch.zeros(len(sequence), 1)
    for start, end in windows(sequence):
        piece = sequence[start:end]
        batch = tokenizer(piece, return_tensors="pt", add_special_tokens=True).to(device)
        if batch.input_ids.shape != (1, len(piece) + 2):
            raise ValueError("Tokenizer lost residue alignment")
        ids = batch.input_ids[0, 1:-1].cpu().tolist()
        if tokenizer.convert_ids_to_tokens(ids) != list(piece):
            raise ValueError("Tokenizer changed the input sequence")
        vals = model(**batch).last_hidden_state[0, 1:-1].cpu().float()
        total[start:end].add_(vals)
        counts[start:end].add_(1)
    result = total / counts
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite ESM input")
    return result
