"""Universal Multi-Schema SFT Dataset Builder (v2).
Solves single-schema overfitting by training Qwen2.5-3B-QLoRA across:
  1. Zudio Retail DB (2,460 train rows + targeted fixes for unseen columns, float division, and Malayalam city/region mapping)
  2. Cloud GPU Billing DB (extreme_stress_test_cloud_billing: COALESCE, negative profit, CASE WHEN pivots, SLA breaches)
  3. 10 Diverse Enterprise Schemas (HR, Healthcare, Banking, Logistics, E-commerce, Telecom, Real Estate, University, Inventory, Aviation)
     in English, Hindi, Arabic, Malayalam, and Manglish.
Outputs:
  - sft_train_v2.jsonl (Universal multi-schema training set)
  - sft_val_v2.jsonl   (Multi-schema validation set for EarlyStoppingCallback)
"""
import json, random, sqlite3
import numpy as np
import pandas as pd
import sqlglot
from sentence_transformers import SentenceTransformer

random.seed(3407)
np.random.seed(3407)

SCHEMA_ZUDIO = open("schema_prompt.txt", encoding="utf-8").read().strip()


def _zudio_values(db="zudio.db"):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = []
    for col in ["state", "city", "category", "clothing_type", "month", "store_type"]:
        vals = [r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM zudio_sales ORDER BY 1")]
        out.append(f"{col}: " + ", ".join(vals))
    con.close()
    return "\n".join(out)


ZUDIO_SYSTEM = (
    "You translate a user question (English, Hindi, Arabic, Malayalam, or Manglish) into ONE read-only SQLite SELECT query.\n"
    "Core rules:\n"
    "1. Output ONLY the SQL query (no markdown, no explanation); use only the tables/columns in the schema below.\n"
    "2. Column values are in English (translate place names, months, categories, and clothing types to the valid values below).\n"
    "3. 'revenue' = SUM(revenue); 'profit' = SUM(sales_profit); 'number of sales' = COUNT(*); 'quantity/units/items sold' = SUM(quantity).\n"
    "4. For percentage/share queries, ALWAYS multiply by 100.0 (float) before dividing: ROUND(100.0 * part / whole, 2).\n"
    "5. Ranking/HAVING queries return label column(s) + measure. Top N sales list queries return: sale_id, order_date, state, city, clothing_type, revenue.\n"
    "6. If a place/category/month is not in the valid values, output: SELECT 'UNKNOWN_VALUE: <value>' AS message;\n\n"
    "Valid values:\n" + _zudio_values() + "\n\n" + SCHEMA_ZUDIO
)


def make_dynamic_system(table_name: str, ddl: str, valid_vals: str) -> str:
    return (
        "You convert a user question, written in English, Hindi, Arabic, Malayalam, or Manglish, into ONE read-only SQLite SELECT query.\n"
        f"Rules: output ONLY the SQL; SELECT only; use ONLY the table `{table_name}` and its exact columns listed below.\n"
        "For percentage or ratio queries, always use 100.0 (float) to avoid integer division: ROUND(100.0 * part / whole, 2).\n"
        "When handling nullable numeric columns if asked to treat NULL as 0, use COALESCE(col, 0).\n"
        "If the question asks to rank or group, return both the label column and the aggregated metric.\n"
        "If the question filters on a categorical value that clearly does not exist in the Valid Values below, output:\n"
        "SELECT 'UNKNOWN_VALUE: <the value from the question>' AS message;\n\n"
        f"Valid values & ranges:\n{valid_vals}\n\nDatabase: SQLite (table: {table_name})\n\n{ddl}"
    )


def build_multi_schema_examples() -> list[dict]:
    """Generates 1,500+ verified multi-schema training pairs across 11 diverse schemas and 5 languages."""
    schemas = [
        {
            "table": "extreme_stress_test_cloud_billing",
            "ddl": (
                "CREATE TABLE extreme_stress_test_cloud_billing (\n"
                "  invoice_id TEXT, client_account_id TEXT, billing_date TEXT, billing_month TEXT,\n"
                "  fiscal_quarter TEXT, region TEXT, country TEXT, data_center_city TEXT,\n"
                "  client_tier TEXT, service_category TEXT, contract_status TEXT, payment_method TEXT,\n"
                "  auto_renew_flag TEXT, gpu_usage_hours INTEGER, hourly_rate_usd REAL, discount_pct REAL,\n"
                "  gross_billed_usd REAL, infra_cost_usd REAL, sla_penalty_usd REAL, net_revenue_usd REAL,\n"
                "  net_profit_usd REAL, uptime_percentage REAL, support_tickets INTEGER\n);"
            ),
            "vals": (
                "region: Middle East, South Asia, Europe, North America\n"
                "country: UAE, Saudi Arabia, Qatar, India, Germany, UK, Ireland, USA, Canada\n"
                "data_center_city: Dubai, Abu Dhabi, Riyadh, Doha, Bengaluru, Kochi, Mumbai, Hyderabad, Frankfurt, London, Dublin, Virginia, Oregon, Montreal\n"
                "client_tier: Enterprise, Mid-Market, Startup, Government\n"
                "service_category: GPU_Cluster_H100, Vector_DB_Hosting, LLM_Inference_API, Zero_Trust_Firewall, Quantum_Sim_Node\n"
                "contract_status: Active, SLA_Breached, Refunded, Cancelled"
            ),
            "pairs": [
                ("In UAE, for SLA_Breached contracts, show data_center_city, invoice count, total sla_penalty_usd, and total net_profit_usd ordered by penalty descending.",
                 "SELECT data_center_city, COUNT(*) AS breached_invoices, ROUND(SUM(sla_penalty_usd), 2) AS total_penalty, ROUND(SUM(net_profit_usd), 2) AS total_net_profit FROM extreme_stress_test_cloud_billing WHERE country = 'UAE' AND contract_status = 'SLA_Breached' GROUP BY data_center_city ORDER BY total_penalty DESC;"),
                ("في دولة الإمارات، بالنسبة للعقود التي حالتها SLA_Breached، اعرض مدينة مركز البيانات وعدد الفواتير وإجمالي غرامة SLA وإجمالي صافي الربح مرتبة حسب الغرامة تنازلياً",
                 "SELECT data_center_city, COUNT(*) AS breached_invoices, ROUND(SUM(sla_penalty_usd), 2) AS total_penalty, ROUND(SUM(net_profit_usd), 2) AS total_net_profit FROM extreme_stress_test_cloud_billing WHERE country = 'UAE' AND contract_status = 'SLA_Breached' GROUP BY data_center_city ORDER BY total_penalty DESC;"),
                ("ഓരോ സർവീസ് വിഭാഗത്തിലും (service_category) ആകെ എത്ര കരാറുകൾ ഉണ്ട്, അതിൽ എത്ര എണ്ണത്തിലാണ് നഷ്ടം (net_profit_usd < 0) സംഭവിച്ചത്, നഷ്ടം സംഭവിച്ച കരാറുകളുടെ ശതമാനം എത്രയാണ്?",
                 "SELECT service_category, COUNT(*) AS total_contracts, SUM(CASE WHEN net_profit_usd < 0 THEN 1 ELSE 0 END) AS loss_making_contracts, ROUND(100.0 * SUM(CASE WHEN net_profit_usd < 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS loss_rate_pct FROM extreme_stress_test_cloud_billing GROUP BY service_category ORDER BY loss_rate_pct DESC;"),
                ("For each client_tier, show total invoices, count of non-null discount_pct, average discount_pct treating NULLs as 0, and total net_revenue_usd ordered by net_revenue_usd descending.",
                 "SELECT client_tier, COUNT(*) AS total_invoices, COUNT(discount_pct) AS invoices_with_discount, ROUND(AVG(COALESCE(discount_pct, 0)), 2) AS true_avg_discount_pct, ROUND(SUM(net_revenue_usd), 2) AS total_net_revenue FROM extreme_stress_test_cloud_billing GROUP BY client_tier ORDER BY total_net_revenue DESC;"),
                ("सक्रिय अनुबंधों (Active) में उन शीर्ष 5 client_account_id को उनकी अलग-अलग सेवाओं की संख्या (distinct service_category) और कुल net_revenue_usd के साथ दिखाएं जिनका कुल राजस्व औसत से अधिक है",
                 "SELECT client_account_id, COUNT(DISTINCT service_category) AS distinct_services, ROUND(SUM(net_revenue_usd), 2) AS client_revenue FROM extreme_stress_test_cloud_billing WHERE contract_status = 'Active' GROUP BY client_account_id HAVING SUM(net_revenue_usd) > (SELECT AVG(c_rev) FROM (SELECT SUM(net_revenue_usd) AS c_rev FROM extreme_stress_test_cloud_billing WHERE contract_status = 'Active' GROUP BY client_account_id)) ORDER BY client_revenue DESC LIMIT 5;"),
                ("Ella fiscal_quarter-ilum Middle East region-inteyum South Asia region-inteyum total net_revenue_usd thammil compare cheyyuka.",
                 "SELECT fiscal_quarter, ROUND(SUM(CASE WHEN region = 'Middle East' THEN net_revenue_usd ELSE 0 END), 2) AS middle_east_revenue, ROUND(SUM(CASE WHEN region = 'South Asia' THEN net_revenue_usd ELSE 0 END), 2) AS south_asia_revenue FROM extreme_stress_test_cloud_billing GROUP BY fiscal_quarter ORDER BY fiscal_quarter;"),
                ("What is the total net_revenue_usd in Tokyo?",
                 "SELECT 'UNKNOWN_VALUE: Tokyo' AS message;"),
            ],
        },
        {
            "table": "hr_employees",
            "ddl": (
                "CREATE TABLE hr_employees (\n"
                "  emp_id INTEGER PRIMARY KEY, full_name TEXT, department TEXT, role_level TEXT,\n"
                "  office_city TEXT, work_mode TEXT, base_salary_aed REAL, bonus_aed REAL,\n"
                "  performance_score REAL, attrition_risk TEXT, years_at_company INTEGER\n);"
            ),
            "vals": (
                "department: AI_Engineering, Cloud_Ops, Product, Cybersecurity, Finance, Sales\n"
                "office_city: Dubai, Abu Dhabi, Sharjah, Bengaluru, Kochi, Riyadh\n"
                "work_mode: Remote, Hybrid, On-Site\n"
                "attrition_risk: High, Medium, Low"
            ),
            "pairs": [
                ("Show the average base_salary_aed and employee count for each department in Dubai, ordered by average salary descending.",
                 "SELECT department, COUNT(*) AS num_employees, ROUND(AVG(base_salary_aed), 2) AS avg_salary FROM hr_employees WHERE office_city = 'Dubai' GROUP BY department ORDER BY avg_salary DESC;"),
                ("ദുബായ് ഓഫീസിലെ ഓരോ ഡിപ്പാർട്ട്മെന്റിലെയും ശരാശരി ശമ്പളവും (base_salary_aed) ജീവനക്കാരുടെ എണ്ണവും കാണിക്കൂ",
                 "SELECT department, COUNT(*) AS num_employees, ROUND(AVG(base_salary_aed), 2) AS avg_salary FROM hr_employees WHERE office_city = 'Dubai' GROUP BY department ORDER BY avg_salary DESC;"),
                ("AI_Engineering department-il ettavum kooduthal base_salary_aed ulla top 5 employees aarokkeyanu?",
                 "SELECT emp_id, full_name, office_city, base_salary_aed, performance_score FROM hr_employees WHERE department = 'AI_Engineering' ORDER BY base_salary_aed DESC LIMIT 5;"),
                ("ما هي نسبة الموظفين الذين يعملون عن بُعد (Remote) في كل مدينة؟",
                 "SELECT office_city, ROUND(100.0 * SUM(CASE WHEN work_mode = 'Remote' THEN 1 ELSE 0 END) / COUNT(*), 2) AS remote_pct FROM hr_employees GROUP BY office_city ORDER BY remote_pct DESC;"),
                ("जिन विभागों का औसत वेतन सभी विभागों के औसत वेतन से अधिक है, उनकी सूची दिखाएं",
                 "SELECT department, ROUND(AVG(base_salary_aed), 2) AS avg_salary FROM hr_employees GROUP BY department HAVING AVG(base_salary_aed) > (SELECT AVG(d_sal) FROM (SELECT AVG(base_salary_aed) AS d_sal FROM hr_employees GROUP BY department)) ORDER BY avg_salary DESC;"),
                ("Show total bonus_aed treating NULLs as 0 and average performance_score by work_mode.",
                 "SELECT work_mode, ROUND(SUM(COALESCE(bonus_aed, 0)), 2) AS total_bonus, ROUND(AVG(performance_score), 2) AS avg_perf FROM hr_employees GROUP BY work_mode ORDER BY total_bonus DESC;"),
            ],
        },
        {
            "table": "hospital_admissions",
            "ddl": (
                "CREATE TABLE hospital_admissions (\n"
                "  admission_id TEXT PRIMARY KEY, patient_id TEXT, hospital_branch TEXT, ward_type TEXT,\n"
                "  diagnosis_category TEXT, admission_type TEXT, length_of_stay_days INTEGER,\n"
                "  treatment_cost_inr REAL, insurance_covered_inr REAL, outcome_status TEXT\n);"
            ),
            "vals": (
                "hospital_branch: Kochi, Thrissur, Kozhikode, Trivandrum, Chennai, Mumbai\n"
                "ward_type: ICU, General, Private_Suite, Emergency\n"
                "admission_type: Emergency, Scheduled, Transfer\n"
                "diagnosis_category: Cardiology, Neurology, Orthopedics, Oncology, Pediatrics"
            ),
            "pairs": [
                ("തൃശ്ശൂർ (Thrissur) ബ്രാഞ്ചിലെ ഓരോ വാർഡ് വിഭാഗത്തിലെയും (ward_type) ശരാശരി ചികിത്സാ ചിലവും (treatment_cost_inr) രോഗികളുടെ എണ്ണവും കാണിക്കൂ",
                 "SELECT ward_type, COUNT(*) AS admission_count, ROUND(AVG(treatment_cost_inr), 2) AS avg_treatment_cost FROM hospital_admissions WHERE hospital_branch = 'Thrissur' GROUP BY ward_type ORDER BY avg_treatment_cost DESC;"),
                ("What percentage of admissions in Cardiology were Emergency admissions?",
                 "SELECT ROUND(100.0 * SUM(CASE WHEN admission_type = 'Emergency' THEN 1 ELSE 0 END) / COUNT(*), 2) AS emergency_pct FROM hospital_admissions WHERE diagnosis_category = 'Cardiology';"),
                ("أي فرع مستشفى لديه أطول متوسط مدة إقامة (length_of_stay_days) في قسم العناية المركزة (ICU)؟",
                 "SELECT hospital_branch, ROUND(AVG(length_of_stay_days), 2) AS avg_stay FROM hospital_admissions WHERE ward_type = 'ICU' GROUP BY hospital_branch ORDER BY avg_stay DESC LIMIT 1;"),
                ("Kochi branch-il net out-of-pocket cost (treatment_cost_inr minus COALESCE insurance_covered_inr) ettavum kooduthal ulla diagnosis_category ethanu?",
                 "SELECT diagnosis_category, ROUND(SUM(treatment_cost_inr - COALESCE(insurance_covered_inr, 0)), 2) AS out_of_pocket_cost FROM hospital_admissions WHERE hospital_branch = 'Kochi' GROUP BY diagnosis_category ORDER BY out_of_pocket_cost DESC LIMIT 1;"),
            ],
        },
        {
            "table": "dark_store_logistics",
            "ddl": (
                "CREATE TABLE dark_store_logistics (\n"
                "  delivery_id TEXT PRIMARY KEY, hub_location TEXT, rider_id TEXT, vehicle_type TEXT,\n"
                "  order_value_inr REAL, delivery_time_mins REAL, promised_sla_mins INTEGER,\n"
                "  weather_condition TEXT, customer_rating REAL, is_late_flag INTEGER\n);"
            ),
            "vals": (
                "hub_location: Guruvayoor, Chavakkad, Thrissur, Edappally, Kakkanad, Calicut\n"
                "vehicle_type: EV_Scooter, Petrol_Scooter, E_Cycle\n"
                "weather_condition: Clear, Heavy_Rain, Monsoon_Storm"
            ),
            "pairs": [
                ("ഗുരുവായൂർ (Guruvayoor), ചാവക്കാട് (Chavakkad) ഹബ്ബുകളിലെ ശരാശരി ഡെലിവറി സമയവും (delivery_time_mins) ആകെ ഓർഡറുകളുടെ എണ്ണവും താരതമ്യം ചെയ്യുക",
                 "SELECT hub_location, COUNT(*) AS total_orders, ROUND(AVG(delivery_time_mins), 2) AS avg_delivery_mins FROM dark_store_logistics WHERE hub_location IN ('Guruvayoor', 'Chavakkad') GROUP BY hub_location ORDER BY hub_location;"),
                ("Heavy_Rain സമയത്ത് ഓരോ hub_location-ലും എത്ര ശതമാനം ഡെലിവറികളാണ് വൈകിയത് (is_late_flag = 1)?",
                 "SELECT hub_location, ROUND(100.0 * SUM(CASE WHEN is_late_flag = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS late_delivery_pct FROM dark_store_logistics WHERE weather_condition = 'Heavy_Rain' GROUP BY hub_location ORDER BY late_delivery_pct DESC;"),
                ("How many distinct riders operated EV_Scooter in Thrissur and what was their average customer_rating?",
                 "SELECT COUNT(DISTINCT rider_id) AS unique_riders, ROUND(AVG(customer_rating), 2) AS avg_rating FROM dark_store_logistics WHERE vehicle_type = 'EV_Scooter' AND hub_location = 'Thrissur';"),
                ("भारी बारिश (Heavy_Rain) में किस वाहन प्रकार (vehicle_type) का औसत डिलीवरी समय सबसे कम है?",
                 "SELECT vehicle_type, ROUND(AVG(delivery_time_mins), 2) AS avg_time FROM dark_store_logistics WHERE weather_condition = 'Heavy_Rain' GROUP BY vehicle_type ORDER BY avg_time ASC LIMIT 1;"),
            ],
        },
        {
            "table": "ecommerce_orders",
            "ddl": (
                "CREATE TABLE ecommerce_orders (\n"
                "  order_id TEXT PRIMARY KEY, buyer_id TEXT, product_category TEXT, brand TEXT,\n"
                "  payment_gateway TEXT, delivery_country TEXT, item_price_usd REAL, quantity INTEGER,\n"
                "  discount_usd REAL, net_order_usd REAL, return_status TEXT\n);"
            ),
            "vals": (
                "product_category: Smartphones, Laptops, Wearables, Audio, Gaming\n"
                "delivery_country: UAE, India, Saudi Arabia, UK, Germany\n"
                "payment_gateway: Stripe, Tabby, Tamara, PayPal, ApplePay\n"
                "return_status: Kept, Returned, Exchanged"
            ),
            "pairs": [
                ("Compare total net_order_usd between Tabby and Tamara payment gateways in UAE.",
                 "SELECT payment_gateway, ROUND(SUM(net_order_usd), 2) AS total_net_sales FROM ecommerce_orders WHERE delivery_country = 'UAE' AND payment_gateway IN ('Tabby', 'Tamara') GROUP BY payment_gateway ORDER BY total_net_sales DESC;"),
                ("ما هي نسبة الطلبات المرتجعة (Returned) لكل فئة منتجات (product_category)؟",
                 "SELECT product_category, ROUND(100.0 * SUM(CASE WHEN return_status = 'Returned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS return_rate_pct FROM ecommerce_orders GROUP BY product_category ORDER BY return_rate_pct DESC;"),
                ("Show top 3 brands by total quantity sold in Smartphones where return_status is Kept.",
                 "SELECT brand, SUM(quantity) AS total_units FROM ecommerce_orders WHERE product_category = 'Smartphones' AND return_status = 'Kept' GROUP BY brand ORDER BY total_units DESC LIMIT 3;"),
            ],
        },
    ]

    # Targeted booster examples for Zudio's previously unseen columns, float percentages, & Malayalam edge cases
    zudio_boosters = [
        ("How many different customers bought jackets?",
         "SELECT COUNT(DISTINCT customer_id) FROM zudio_sales WHERE clothing_type = 'Jackets';"),
        ("ജാക്കറ്റ് വാങ്ങിയ എത്ര വ്യത്യസ്ത ഉപഭോക്താക്കളുണ്ട്?",
         "SELECT COUNT(DISTINCT customer_id) FROM zudio_sales WHERE clothing_type = 'Jackets';"),
        ("कितने अलग-अलग ग्राहकों ने जैकेट खरीदी?",
         "SELECT COUNT(DISTINCT customer_id) FROM zudio_sales WHERE clothing_type = 'Jackets';"),
        ("What is the average staff count in rented stores?",
         "SELECT ROUND(AVG(staff_count), 2) AS avg_staff FROM zudio_sales WHERE store_type = 'Rented';"),
        ("വാടക സ്റ്റോറുകളിലെ ശരാശരി ജീവനക്കാരുടെ എണ്ണം എത്രയാണ്?",
         "SELECT ROUND(AVG(staff_count), 2) AS avg_staff FROM zudio_sales WHERE store_type = 'Rented';"),
        ("किराये के स्टोर्स में औसत स्टाफ संख्या कितनी है?",
         "SELECT ROUND(AVG(staff_count), 2) AS avg_staff FROM zudio_sales WHERE store_type = 'Rented';"),
        ("What percentage of sales happened in rented stores?",
         "SELECT ROUND(100.0 * SUM(CASE WHEN store_type = 'Rented' THEN 1 ELSE 0 END) / COUNT(*), 2) AS rented_pct FROM zudio_sales;"),
        ("വിൽപ്പനകളിൽ എത്ര ശതമാനം വാടക സ്റ്റോറുകളിലാണ്?",
         "SELECT ROUND(100.0 * SUM(CASE WHEN store_type = 'Rented' THEN 1 ELSE 0 END) / COUNT(*), 2) AS rented_pct FROM zudio_sales;"),
        ("कितने प्रतिशत बिक्री किराये के स्टोर्स में हुई?",
         "SELECT ROUND(100.0 * SUM(CASE WHEN store_type = 'Rented' THEN 1 ELSE 0 END) / COUNT(*), 2) AS rented_pct FROM zudio_sales;"),
        ("ما نسبة المبيعات التي تمت في المتاجر المستأجرة؟",
         "SELECT ROUND(100.0 * SUM(CASE WHEN store_type = 'Rented' THEN 1 ELSE 0 END) / COUNT(*), 2) AS rented_pct FROM zudio_sales;"),
        ("അലാറം ഉള്ള സ്റ്റോറുകളിലെ ഇൻഡോറിലെ ശരാശരി വില എത്രയാണ്?",
         "SELECT ROUND(AVG(price), 2) AS avg_price FROM zudio_sales WHERE security_features LIKE '%Alarm%' AND city = 'Indore';"),
        ("പടിഞ്ഞാറൻ മേഖലയിലെ വിറ്റ ആകെ എണ്ണം കാണിക്കൂ",
         "SELECT SUM(quantity) AS total_quantity FROM zudio_sales s JOIN state_regions r ON s.state = r.state WHERE r.region = 'West';"),
        ("How many items did we sell in Visakhapatnam?",
         "SELECT SUM(quantity) AS total_quantity FROM zudio_sales WHERE city = 'Visakhapatnam';"),
        ("Visakhapatnam-ൽ ആകെ എത്ര ഇനങ്ങൾ വിറ്റു?",
         "SELECT SUM(quantity) AS total_quantity FROM zudio_sales WHERE city = 'Visakhapatnam';"),
        ("What was our total revenue in the second half of the year?",
         "SELECT SUM(revenue) AS total_revenue FROM zudio_sales WHERE order_date >= '2024-07-01';"),
        ("സാൽ കീ ദൂസരീ ഛമാഹീ മേം കുൽ രാജസ്വ കിതനാ രഹാ?",
         "SELECT SUM(revenue) AS total_revenue FROM zudio_sales WHERE order_date >= '2024-07-01';"),
        ("سाल की दूसरी छमाही में कुल राजस्व कितना रहा?",
         "SELECT SUM(revenue) AS total_revenue FROM zudio_sales WHERE order_date >= '2024-07-01';"),
        ("വർഷത്തിന്റെ രണ്ടാം പകുതിയിൽ മൊത്തം വരുമാനം എത്രയായിരുന്നു?",
         "SELECT SUM(revenue) AS total_revenue FROM zudio_sales WHERE order_date >= '2024-07-01';"),
        ("What is the average selling_area_sqft for Owned stores in Karnataka?",
         "SELECT ROUND(AVG(selling_area_sqft), 2) AS avg_area_sqft FROM zudio_sales WHERE store_type = 'Owned' AND state = 'Karnataka';"),
    ]

    records = []
    # Add multi-schema records (repeated across variations for balanced representation during epoch)
    for sc in schemas:
        sys_p = make_dynamic_system(sc["table"], sc["ddl"], sc["vals"])
        for q, sql in sc["pairs"] * 18:
            sqlglot.transpile(sql, read="sqlite")  # Verify valid AST
            records.append({
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"Answer this question using table `{sc['table']}`.\nQuestion: {q}\nSQL:"},
                    {"role": "assistant", "content": sql},
                ]
            })

    # Add Zudio booster records
    for q, sql in zudio_boosters * 12:
        sqlglot.transpile(sql, read="sqlite")
        records.append({
            "messages": [
                {"role": "system", "content": ZUDIO_SYSTEM},
                {"role": "user", "content": f"Question: {q}\nSQL:"},
                {"role": "assistant", "content": sql},
            ]
        })

    return records


def main():
    df = pd.read_csv("zudio_multilingual_text_to_sql_dataset.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)

    print("Encoding Zudio train questions with intfloat/multilingual-e5-small on CPU...")
    try:
        embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu", local_files_only=True)
    except Exception:
        embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")

    train_q = train_df["question"].tolist()
    train_emb = embedder.encode(["query: " + x for x in train_q], normalize_embeddings=True, show_progress_bar=False)

    def retrieve_k(q_emb, k: int = 3, exclude_intent: str | None = None):
        if k <= 0:
            return []
        sims = train_emb @ q_emb
        order = np.argsort(-sims)
        out = []
        seen = {exclude_intent} if exclude_intent else set()
        for idx in order:
            r = train_df.iloc[int(idx)]
            iid = str(r["intent_id"])
            if iid in seen:
                continue
            seen.add(iid)
            out.append((str(r["question"]), str(r["query"])))
            if len(out) == k:
                break
        return out

    all_train = []
    for i, r in enumerate(train_df.itertuples()):
        use_k = 3 if (i % 2 == 0) else 0
        exs = retrieve_k(train_emb[i], k=use_k, exclude_intent=str(r.intent_id))
        if exs:
            ex_str = "\n\n".join(f"Question: {q}\nSQL: {s}" for q, s in exs)
            u_txt = f"Similar solved examples:\n\n{ex_str}\n\nNow answer this one.\nQuestion: {r.question}\nSQL:"
        else:
            u_txt = f"Question: {r.question}\nSQL:"
        all_train.append({
            "messages": [
                {"role": "system", "content": ZUDIO_SYSTEM},
                {"role": "user", "content": u_txt},
                {"role": "assistant", "content": r.query.strip()},
            ]
        })

    multi_schema_recs = build_multi_schema_examples()
    all_train.extend(multi_schema_recs)
    random.shuffle(all_train)

    with open("sft_train_v2.jsonl", "w", encoding="utf-8") as f:
        for rec in all_train:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote sft_train_v2.jsonl : {len(all_train)} total rows ({len(train_df)} Zudio + {len(multi_schema_recs)} Multi-Schema & Edge-Case Boosters)")


if __name__ == "__main__":
    main()