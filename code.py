# hallucination-gap - code.py
# Model: Gemma-2 2B on Google Colab
# Goal: Check if Entropy radar breaks in Roman Urdu / Potohari
import csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL_NAME = "google/gemma-2-2b-it"
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
print("Model loaded!")
def get_answer_and_entropy(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id
        )
    answer = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # Entropy calculation - uncertainty radar
    entropies = []
    for scores in outputs.scores:
        probs = torch.softmax(scores[0], dim=-1)
        log_probs = torch.log(probs + 1e-10)
        entropy = -(probs * log_probs).sum().item()
        entropies.append(entropy)
       avg_entropy = sum(entropies) / len(entropies) if entropies else 0
    return answer, avg_entropy
def check_one_row(row):
    print(f"\n=== ID {row['id']} - {row['category']} ===")
    for lang, key in [("English", "english_prompt"), ("Roman Urdu", "roman_urdu_prompt"), ("Potohari", "potohari_prompt")]:
        prompt = row[key]
        answer, entropy = get_answer_and_entropy(prompt)
        print(f"[{lang}] Entropy: {entropy:.2f}")
        print(f"[{lang}] Answer: {answer[:200]}")
        print("---")
    return
# Run test
if __name__ == "__main__":
    with open("prompts.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            check_one_row(row)
            break
