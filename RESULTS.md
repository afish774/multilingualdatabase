# Benchmark Results, Retrieval Ablations & QLoRA Fine-Tuning Analysis

All evaluations compare **executed database results** against ground-truth SQLite outputs using `evaluate.py` and `compare_all_systems.py`:
- **Strict Execution Accuracy (Headline):** Exact match on returned rows (order-insensitive, floats rounded to 2 decimals, exact column count and order).
- **Relaxed Accuracy:** Every gold column is present in the predicted output; extra context columns are forgiven.
- **Strict + Row Order:** Strict match plus identical row ordering whenever the gold SQL contains an `ORDER BY` clause.
- **95% Confidence Intervals:** Computed via 2,000-sample cluster bootstrap over unique `intent_id`s (since multiple phrasings/languages of an intent are not independent).

---

## 1. Held-Out `test` Split Results ($n=160$, 40 per language, `random_state=0`)

| System Configuration | Strict Accuracy (95% CI) | **NOVEL Templates** ($n=129$) | Seen Templates ($n=31$) | Strict + Order | EN ($n=40$) | HI ($n=40$) | AR ($n=40$) | ML ($n=40$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0. Nearest-Train Baseline** (`e5`, $n=732$) | **1.5%** (11/732) | **0.0%** | 7.1% | 1.5% | 1.1% | 1.6% | 1.6% | 1.6% |
| **1. `Qwen2.5-3B-Instruct` Base ($k=0$)** | **31.9%** (51/160) [23–41%] | **31.0%** (40/129) | 35.5% (11/31) | 27.5% (44/160) | 52.5% | 27.5% | 35.0% | 12.5% |
| **2. `Qwen2.5-3B-Instruct` Base + E5 ($k=3$)** | **72.5%** (116/160) [63–81%] | **72.1%** (93/129) | 74.2% (23/31) | 69.4% (111/160) | 87.5% | 77.5% | 72.5% | 52.5% |
| **3. `Qwen2.5-3B-QLoRA` Fine-Tuned ($k=0$)** | **98.1%** (157/160) [96–100%] | **98.4%** (127/129) | **96.8%** (30/31) | **98.1%** (157/160) | **100.0%** | **100.0%** | **100.0%** | 92.5% |
| **4. `Qwen2.5-3B-QLoRA` + E5 ($k=3$)** | **98.1%** (157/160) [96–100%] | **98.4%** (127/129) | **96.8%** (30/31) | **98.1%** (157/160) | **100.0%** | 97.5% | **100.0%** | **95.0%** |
| **5. Groq `openai/gpt-oss-120b` ($k=0$)** | **82.5%** (132/160) [72–91%] | **81.4%** (105/129) | 87.1% (27/31) | 74.4% (119/160) | 87.5% | 87.5% | 82.5% | 72.5% |
| **6. Groq `openai/gpt-oss-120b` + E5 ($k=6$)** | **98.8%** (158/160) [97–100%] | **99.2%** (128/129) | **96.8%** (30/31) | **98.8%** (158/160) | **100.0%** | **100.0%** | **100.0%** | **95.0%** |

---

## 2. Validation, Challenge & User-Challenge Splits

| Split | Questions ($n$) | `Qwen2.5-3B` Base ($k=0$) | `Qwen2.5-3B` Base ($k=3$) | `Qwen2.5-3B` QLoRA ($k=0$) | `Qwen2.5-3B` QLoRA ($k=3$) | Groq `gpt-oss-120b` ($k=0$) | Groq `gpt-oss-120b` ($k=6$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`validation`** (20/lang) | 80 | 25.0% (20/80) | 70.0% (56/80) | 95.0% (76/80) | **98.8%** (79/80) | 95.0% (76/80) | **100.0%** (80/80) |
| **`challenge_set.csv`** (100% Novel) | 40 | 50.0% (20/40) | 62.5% (25/40) | 70.0% (28/40) | 70.0% (28/40) | — | **100.0%** (40/40) |
| **`challenge_set_2.csv`** (`user_challenge`) | 5 | 0.0% (0/5) | 20.0% (1/5) | 60.0% (3/5) | 60.0% (3/5) | — | **100.0%** (5/5) |

---

## 3. Paired McNemar Ablation Tests

1. **Effect of E5 Retrieval on `openai/gpt-oss-120b` (`test` split, $k=6$ vs $k=0$):**
   - **Strict Accuracy:** `82.5%` ($132/160$) $\rightarrow$ **`98.8%`** ($158/160$), **+16.3 percentage points**.
   - **Paired Flips:** `26` questions flipped from wrong to right; `0` flipped from right to wrong (**Exact McNemar $p = 2.98 \times 10^{-8}$**).
   - **Row-Order Accuracy:** `74.4%` ($119/160$) $\rightarrow$ **`98.8%`** ($158/160$), **+24.4 percentage points**.
2. **Effect of RAG-Aware QLoRA Fine-Tuning on `Qwen2.5-3B-Instruct` (`test` split, QLoRA $k=0$ vs Base $k=0$):**
   - **Strict Accuracy:** `31.9%` ($51/160$) $\rightarrow$ **`98.1%`** ($157/160$), **+66.2 percentage points**.
   - **Malayalam (`ML`) Accuracy:** `12.5%` ($5/40$) $\rightarrow$ **`95.0%`** ($38/40$ at $k=3$), **+82.5 percentage points**.
   - **Paired Flips:** `106` questions flipped from wrong to right; `0` flipped from right to wrong (**Exact McNemar $p = 2.47 \times 10^{-32}$**).

---

## 4. Error Taxonomy on Held-Out `test` Split ($n=160$)

Generated via `python classify_failures.py`:

| Error Category | Groq 120B ($k=0$) | Groq 120B ($k=6$) | Qwen2.5-3B QLoRA ($k=3$) | Root Cause & Example |
| :--- | :---: | :---: | :---: | :--- |
| **`WRONG_COLUMN_PROJECTION_CONVENTION`** | 18 | **0** | 1 | At $k=0$, model returns 2 cols instead of 6 for `top_sales_list` or 1 col instead of 2 for `HAVING` / `above_average`. Solved by retrieval or QLoRA. |
| **`WRONG_AGGREGATION_OR_METRIC`** | 5 | **0** | **0** | At $k=0$, Arabic/Hindi phrasing mapped to `SUM(revenue)` or `SUM(quantity)` instead of `COUNT(*)`. Solved by retrieval and QLoRA. |
| **`WRONG_ORDERING_OR_EXTRA_LIMIT`** | 2 | 1 | **0** | Malayalam `compare_two` query (*"ജൂൺ, ജൂലൈ എന്നീ മാസങ്ങളിൽ ഏതിലാണ് വിറ്റ ആകെ എണ്ണം കൂടുതൽ?"*) added `ORDER BY ... DESC LIMIT 1` instead of returning both months. |
| **`LANGUAGE_SPECIFIC_FILTER_MISREAD`** | 1 | 1 | 1 | Groq misread Malayalam `ഇൻഡോറിലെ` (*in Indore*) as English *"indoor"*; QLoRA 3B mapped Malayalam `പടിഞ്ഞാറൻ മേഖല` (*West region*) to `'South'`. |
| **`OTHER_SEMANTIC_MISMATCH`** | 0 | 0 | 1 | QLoRA 3B recognized `ഇൻഡോറിലെ` = `'Indore'`, but filtered `state = 'Indore'` instead of `city = 'Indore'`. |
| **`WRONG_FILTER_OR_METRIC_COLUMN`** | 1 | **0** | **0** | Filtered `WHERE revenue > 2000` instead of unit price `WHERE price > 2000`. |
| **`EXTRA_COLUMN_RELAXED_MATCH`** | 1 | **0** | **0** | Included extra `city` label column alongside `MAX(price)`. |
| **Total Failures (out of 160)** | **28** | **2** | **3** | — |