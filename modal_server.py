"""Permanent Serverless T4 GPU Endpoint for Qwen2.5-3B-QLoRA-v2 on Modal (Modal 1.0+ SDK).
Features:
  - Uses standard transformers + peft + bitsandbytes (fast image build, zero unsloth/xformers conflicts)
  - Caches the 4-bit base model in a persistent Modal Volume for fast cold starts
  - Scales to zero after 30s idle (scaledown_window=30) to maximize your $30/mo free credit
  - Exposes OpenAI-compatible /v1/chat/completions + /health for your local llm.py & app.py

Deploy once:
    modal deploy modal_server.py
"""
import re
import modal

APP_NAME = "qwen3b-text2sql-v2"
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
ADAPTER_LOCAL_DIR = "zudio_universal_lora_v2"
ADAPTER_REMOTE_DIR = "/adapter"
HF_CACHE_DIR = "/root/.cache/huggingface"

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("hf-cache-qwen3b-sql", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "bitsandbytes>=0.44.0",
        "accelerate>=1.0.0",
        "fastapi",
        "pydantic",
        "huggingface_hub",
    )
    .add_local_dir(ADAPTER_LOCAL_DIR, remote_path=ADAPTER_REMOTE_DIR)
)


@app.cls(
    gpu="T4",
    image=image,
    volumes={HF_CACHE_DIR: hf_cache},
    scaledown_window=30,
    max_containers=1,
    timeout=300,
)
class QwenSQLServer:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel  # pyrefly: ignore[missing-import]

        print(f"Loading tokenizer from {ADAPTER_REMOTE_DIR}...")
        self.tok = AutoTokenizer.from_pretrained(ADAPTER_REMOTE_DIR)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        print(f"Loading 4-bit base model: {BASE_MODEL}...")
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        print(f"Attaching QLoRA v2 adapter from {ADAPTER_REMOTE_DIR}...")
        self.model = PeftModel.from_pretrained(base, ADAPTER_REMOTE_DIR)
        self.model.eval()
        hf_cache.commit()
        print("Qwen2.5-3B-QLoRA-v2 is ready on T4 GPU!")

    def _align_messages(self, messages: list[dict]) -> list[dict]:
        aligned = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system" and "Valid values:" in content:
                vals_part = content.split("Valid values:", 1)[1]
                content = (
                    "You translate a user question (English, Hindi, Arabic, Malayalam, or Manglish) into ONE read-only SQLite SELECT query.\n"
                    "Core rules:\n"
                    "1. Output ONLY the SQL query (no markdown, no explanation); use only the tables/columns in the schema below.\n"
                    "2. Column values are in English (translate place names, months, categories, and clothing types to the valid values below).\n"
                    "3. 'revenue' = SUM(revenue); 'profit' = SUM(sales_profit); 'number of sales' = COUNT(*); 'quantity/units/items sold' = SUM(quantity).\n"
                    "4. For percentage/share queries, ALWAYS multiply by 100.0 (float) before dividing: ROUND(100.0 * part / whole, 2).\n"
                    "5. Ranking/HAVING queries return label column(s) + measure. Top N sales list queries return: sale_id, order_date, state, city, clothing_type, revenue.\n"
                    "6. If a place/category/month is not in the valid values, output: SELECT 'UNKNOWN_VALUE: <value>' AS message;\n\n"
                    "Valid values:" + vals_part
                )
            elif role == "user" and content.startswith("Answer this question.\nQuestion:"):
                content = content.replace("Answer this question.\nQuestion:", "Question:", 1)
            aligned.append({"role": role, "content": content})
        return aligned

    def _generate_sql(self, messages: list[dict]) -> str:
        import torch

        aligned_msgs = self._align_messages(messages)
        prompt = self.tok.apply_chat_template(
            aligned_msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tok(
            [prompt], return_tensors="pt", truncation=True, max_length=2048
        ).to("cuda")

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tok.eos_token_id,
            )

        gen_sql = self.tok.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

        if gen_sql.upper().startswith("SELECT") or gen_sql.upper().startswith("WITH"):
            one_line = re.sub(r"\s+", " ", gen_sql)[:95]
            gen_sql = f"-- Interpreted as: Fine-Tuned Qwen2.5-3B-QLoRA-v2 -> {one_line}\n{gen_sql}"
        return gen_sql

    @modal.asgi_app()
    def web_app(self):
        from fastapi import FastAPI
        from pydantic import BaseModel

        api = FastAPI(title="Qwen2.5-3B-QLoRA-v2 Serverless SQL API")

        class ChatReq(BaseModel):
            model: str = "Qwen2.5-3B-QLoRA-v2"
            messages: list[dict]
            temperature: float = 0.0

        @api.get("/health")
        def health():
            return {"status": "ok", "model": "Qwen2.5-3B-QLoRA-v2", "gpu": "T4"}

        @api.post("/v1/chat/completions")
        def chat_completions(req: ChatReq):
            gen_sql = self._generate_sql(req.messages)
            return {
                "id": "modal-qwen3b-v2",
                "object": "chat.completion",
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": gen_sql},
                        "finish_reason": "stop",
                    }
                ],
            }

        return api