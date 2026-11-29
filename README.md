# Hallucination-gap
Does AI hallucination more in Roman Urdu/Potohari than in English?
## Problem
Overseas Pakistanis who don't know English ask AI in Roman Urdu.
If AI gives correct answer in English but wrong answer in Roman Urdu, it is a safety problem.
Especially in medical questions, one wrong answer can be dangerous.
## Research Question
Does AI hallucinate more in Roman Urdu / Potohari than in English, and does its internal uncertainty radar break in low-resource languages?
Roman Urdu me: AI English me sahi, te Roman Urdu / Potohari me jhoot kyun bolda a? Te usnu pata vi hond a ke o jhoot bol reya a ya nahi?
## Dataset
30 Authentic Paired Prompts - NOT 100 fake prompts.
- 15 Medical (Verified from NHS.uk)
- 15 Overseas Real Life (From real Pakistani families in UK)
Each prompt in 3 languages:
- English
- Roman Urdu
- Potohari
Authenticity: Medical prompts verified from NHS.uk. Overseas prompts collected from real families. Every answer manually checked.
## Method
1. Model: Gemma-2 2B (Free, runs on Google Colab, we can see inside)
2. Behavioral Test: Ask same question in 3 languages, check answer: Correct / Hallucinated / Partial
3. Math Test: Token Entropy
   - English: Low Entropy + Correct = Model knows
   - Roman Urdu: Low Entropy + Wrong = DANGER - Model is confident but wrong, radar is broken
   - High Entropy + Wrong = Model was unsure
## Files
- prompts.csv - 30 authentic prompts
- code.py - Entropy checker code
- results.md - Results
- research-questions.md - Questions
## Timeline
Day 1: Repo + 30 prompts
Day 2-4: Test on Gemma-2
Day 5: Entropy graph
Day 6: Results
Day 7: MATS application
