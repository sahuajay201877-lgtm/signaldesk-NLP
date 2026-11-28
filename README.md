# 🛰️ The Signal Desk: Real-World Text Classification & Domain-Shift Stress Test
**Epoch Zero 2026 — NLP Bootcamp Capstone Project (Advanced Track)**  
**Author:** Ajay Sahu (Roll No: 25B3005)  
**Live Demo (Hugging Face Space):** [https://huggingface.co/spaces/ajay-sahu-06092006/signal-desk-demo](https://huggingface.co/spaces/ajay-sahu-06092006/signal-desk-demo)  
**Fine-Tuned Model Hub:** [https://huggingface.co/ajay-sahu-06092006/signal-desk-distilbert](https://huggingface.co/ajay-sahu-06092006/signal-desk-distilbert)

---

## 1. What Was Built
**The Signal Desk** is an end-to-end NLP triage system that ingests raw scientific abstracts, classifies them into four domain channels (`cs.CL`, `q-fin`, `physics.soc-ph`, `stat.ML`), evaluates model robustness under a **6-year temporal distribution shift**, and uses **confidence-based abstention ("I don't know")** to protect precision when uncertain.

Three model families from the bootcamp were trained and evaluated on the exact same stratified split (`seed=42`):
1. **Model A — Classical Baseline:** NLTK tokenization + stopword removal + WordNet lemmatization + TF-IDF (unigrams & bigrams, 15k features) + Logistic Regression.
2. **Model B — Deep Sequential Model:** 2-layer Bidirectional LSTM in PyTorch (`nn.Embedding` → `BiLSTM` → masked mean pooling → `Linear`).
3. **Model C — Fine-Tuned Transformer:** `distilbert-base-uncased` fine-tuned for 3 epochs (`lr=3e-5`, `max_length=256`) via Hugging Face `Trainer`.

---

## 2. Data Sources & Splits (Zero Personal Data)
All texts were collected programmatically via the official **arXiv API (`arxiv` Python package)** using primary subject category tags and submission date filters. No usernames, emails, or personal identifiers were collected.
* **Source Citation:** Cornell University arXiv API (`https://info.arxiv.org/help/api/index.html`) accessed via `arxiv` Python client.
* **Main Dataset (`arxiv_main_2025_2026.csv`):** 2,380 deduplicated abstracts submitted in **2025–2026** across 4 balanced classes (`cs.CL`, `q-fin`, `physics.soc-ph`, `stat.ML`), split stratified 70% Train / 15% Validation / 15% Test (`357` test samples).
* **Shifted Stress-Test Dataset (`arxiv_shifted_2018_2020.csv`):** 320 unseen abstracts (80 per class) from **2018–2020** across the exact same 4 categories to simulate multi-year topic and vocabulary drift.

---

## 3. Benchmark Results: Original Test Set vs. Shifted Stress Test

| Model | Original Test Macro-F1 (2025–2026) | Shifted Test Macro-F1 (2018–2020) | Shift Delta (Δ) |
| :--- | :---: | :---: | :---: |
| **A. Classical (TF-IDF + Logistic Regression)** | 0.8988 | **0.9233** | +0.0245 |
| **B. Deep Sequential (PyTorch BiLSTM)** | 0.8343 | 0.8051 | **-0.0292** |
| **C. Fine-Tuned Transformer (`DistilBERT`)** | 0.8738 | 0.9076 | +0.0338 |

**Why Which Model Dropped the Most:**  
The **PyTorch BiLSTM** suffered the largest drop (**-0.0292 Macro-F1**, falling from `0.8343` to `0.8051`) because its embedding vocabulary was learned from scratch exclusively on 2025–2026 papers, causing older 2018–2020 terminology to map to `<unk>` tokens. Conversely, both **TF-IDF + Logistic Regression** and **DistilBERT** actually scored higher on 2018–2020 abstracts because pre-LLM papers had sharper disciplinary keyword boundaries (whereas 2025–2026 papers across `stat.ML`, `q-fin`, and `cs.CL` heavily overlap around LLM agents and transformers).

---

## 4. Bonus: Confidence Abstention ("I Don't Know" Option)
To prevent unreliable routing on ambiguous inputs, an abstention threshold of 0.70 was added to DistilBERT's softmax confidence: if max probability < 0.70, the system outputs **"I don't know / Uncertain"**.

| Evaluation Setting on Shifted Test Set (2018–2020) | Coverage | Macro Precision |
| :--- | :---: | :---: |
| **Without Abstention** (threshold = 0.00) | 100.0% (all answered) | 0.9134 |
| **With "I Don't Know" Abstention** (threshold = 0.70) | 92.0% answered (8.0% abstained) | **0.9459 (+3.25% pts)** |

---

## 5. Error Analysis (10 Misclassified Examples by DistilBERT)
1. **Loop-Count Schedules in Looped Transformers** (`True: cs.CL` → `Pred: q-fin`, Conf: `0.87`): Words like *"trading parameters"* and *"schedules"* triggered financial vocabulary associations.
2. **Project financing in vanishing forests** (`True: q-fin` → `Pred: physics.soc-ph`, Conf: `0.69`): Environmental/ecological terms (*"vanishing forests"*, *"biodiversity"*) overlapped with complex socio-environmental systems in `physics.soc-ph`.
3. **Precision-Aware Learning Rate Transfer in LLM Post-Training** (`True: cs.CL` → `Pred: stat.ML`, Conf: `0.62`): Optimization dynamics (*"learning rate transfer"*, *"RLHF/DPO"*) sit squarely on the `cs.CL` / `stat.ML` boundary.
4. **PINNs vs. Mechanistic Models for Epidemic Modeling** (`True: physics.soc-ph` → `Pred: stat.ML`, Conf: `0.67`): Heavy focus on neural network benchmarking (*"Physics-Informed Neural Networks"*) pulled the prediction toward `stat.ML`.
5. **Recursive State-Augmented Language Models** (`True: stat.ML` → `Pred: cs.CL`, Conf: `0.97`): Cross-listed style LLM architecture paper whose language-modeling terminology strongly mimics `cs.CL`.
6. **Transformers with Signatures in Path Space** (`True: stat.ML` → `Pred: q-fin`, Conf: `0.85`): *"Path signatures"* are heavily used in quantitative finance rough-path theory, misleading the classifier.
7. **Predictive Surprise as Self-Grounding Concept Bottleneck for Time Series** (`True: stat.ML` → `Pred: physics.soc-ph`, Conf: `0.45`): Low-confidence boundary error on general risk-sensitive time-series terminology (caught by our `< 0.70` abstention filter).
8. **Know When to Abstain: Conformal Confidence for Text-to-SQL** (`True: q-fin` → `Pred: cs.CL`, Conf: `0.94`): Applied to enterprise/financial workflows, but *"Text-to-SQL"* is overwhelmingly a `cs.CL` semantic parsing topic.
9. **Where Is the Truth When AI Agents Disagree?** (`True: stat.ML` → `Pred: cs.CL`, Conf: `0.73`): *"LLM agents"* terminology dominates recent `cs.CL` abstracts, causing cross-category confusion.
10. **Fresh Keys, Stale Secrets: Numeric Leakage in LLM Prompts** (`True: cs.CL` → `Pred: q-fin`, Conf: `0.68`): Business pricing words (*"confidential prices, unit costs and margins"*) pulled a prompt-security paper into `q-fin`.

---

## 6. How to Run
1. **Run Live App:** Visit the [Hugging Face Space](https://huggingface.co/spaces/ajay-sahu-06092006/signal-desk-demo) and enter any abstract.
2. **Reproduce Training & Evaluation:** Open `The_Signal_Desk_NLP_25B3005.ipynb` in Google Colab (T4 GPU) and run Cells 1–9 sequentially.
