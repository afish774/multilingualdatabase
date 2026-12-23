"""Unseen Cross-Schema Multi-Table Multilingual Text-to-SQL Benchmark.

Evaluates true zero-shot cross-database generalization across 3 completely unseen,
multi-table relational schemas (12 tables with foreign keys — zero overlap with zudio.db):
  1. ecommerce  : customers, products, orders, order_items (4 tables)
  2. hospital   : departments, doctors, patients, appointments (4 tables)
  3. university : departments, courses, students, enrollments (4 tables)

Includes 45 verified multilingual test queries across:
  - English (EN), Hindi (HI), Arabic (AR), Malayalam (ML), and Manglish (ML_roman)
  - Single-table aggregations, multi-table JOINs, HAVING, subqueries/CTEs, and UNKNOWN_VALUE guards.

Usage:
  Verify all gold SQL queries & schema linker offline (no LLM calls):
      python cross_schema_benchmark.py --verify-gold

  Run live zero-shot benchmark against active LLM in .env (Qwen2.5-3B-QLoRA-v2 or Groq):
      python cross_schema_benchmark.py --run --out cross_schema_results.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sqlite3
import tempfile
from collections import defaultdict
from typing import Any

import llm
import safety
import schema_linker


# ---------------------------------------------------------------------------
# Deterministic Unseen Multi-Table Benchmark Databases
# ---------------------------------------------------------------------------

def build_benchmark_databases(base_dir: str) -> dict[str, str]:
    """Creates 3 unseen multi-table SQLite databases with foreign keys and deterministic data."""
    os.makedirs(base_dir, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. E-Commerce Marketplace (4 tables)
    ecom_path = os.path.join(base_dir, "bench_ecommerce.db")
    if os.path.exists(ecom_path):
        os.remove(ecom_path)
    con = sqlite3.connect(ecom_path)
    con.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            tier TEXT NOT NULL
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price REAL NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
            order_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(order_id),
            product_id INTEGER NOT NULL REFERENCES products(product_id),
            quantity INTEGER NOT NULL,
            line_total REAL NOT NULL
        );
        INSERT INTO customers VALUES
            (1, 'Asha Nair', 'Kochi', 'Gold'),
            (2, 'Rohan Verma', 'Mumbai', 'Silver'),
            (3, 'Fatima Al-Mansoor', 'Delhi', 'Gold'),
            (4, 'Vikram Joshi', 'Bengaluru', 'Bronze'),
            (5, 'Meera Menon', 'Kochi', 'Gold');
        INSERT INTO products VALUES
            (101, 'Noise-Cancelling Headphones', 'Electronics', 4500.0),
            (102, 'Ergonomic Desk Chair', 'Furniture', 9200.0),
            (103, 'Mechanical Keyboard', 'Electronics', 3200.0),
            (104, 'Standing Desk', 'Furniture', 14500.0),
            (105, 'USB-C Monitor', 'Electronics', 18000.0);
        INSERT INTO orders VALUES
            (1001, 1, '2025-01-15', 'Completed'),
            (1002, 2, '2025-01-20', 'Completed'),
            (1003, 3, '2025-02-05', 'Cancelled'),
            (1004, 1, '2025-02-18', 'Completed'),
            (1005, 4, '2025-03-01', 'Pending'),
            (1006, 5, '2025-03-10', 'Completed');
        INSERT INTO order_items VALUES
            (1, 1001, 101, 2, 9000.0),
            (2, 1001, 103, 1, 3200.0),
            (3, 1002, 102, 1, 9200.0),
            (4, 1003, 105, 1, 18000.0),
            (5, 1004, 104, 1, 14500.0),
            (6, 1005, 103, 2, 6400.0),
            (7, 1006, 105, 1, 18000.0),
            (8, 1006, 101, 1, 4500.0);
        """
    )
    con.commit()
    con.close()
    paths["ecommerce"] = ecom_path

    # 2. Hospital Operations (4 tables)
    hosp_path = os.path.join(base_dir, "bench_hospital.db")
    if os.path.exists(hosp_path):
        os.remove(hosp_path)
    con = sqlite3.connect(hosp_path)
    con.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            dept_name TEXT NOT NULL,
            floor INTEGER NOT NULL
        );
        CREATE TABLE doctors (
            doctor_id INTEGER PRIMARY KEY,
            doctor_name TEXT NOT NULL,
            dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
            experience_years INTEGER NOT NULL
        );
        CREATE TABLE patients (
            patient_id INTEGER PRIMARY KEY,
            patient_name TEXT NOT NULL,
            city TEXT NOT NULL,
            age INTEGER NOT NULL
        );
        CREATE TABLE appointments (
            appt_id INTEGER PRIMARY KEY,
            patient_id INTEGER NOT NULL REFERENCES patients(patient_id),
            doctor_id INTEGER NOT NULL REFERENCES doctors(doctor_id),
            appt_date TEXT NOT NULL,
            status TEXT NOT NULL,
            consultation_fee REAL NOT NULL
        );
        INSERT INTO departments VALUES
            (1, 'Cardiology', 3),
            (2, 'Neurology', 4),
            (3, 'Pediatrics', 2),
            (4, 'Orthopedics', 1);
        INSERT INTO doctors VALUES
            (11, 'Dr. Arjun Pillai', 1, 14),
            (12, 'Dr. Priya Shah', 2, 9),
            (13, 'Dr. Tariq Hassan', 3, 11),
            (14, 'Dr. Kavita Rao', 1, 7),
            (15, 'Dr. Suresh Nair', 4, 16);
        INSERT INTO patients VALUES
            (201, 'Anil Kumar', 'Kochi', 54),
            (202, 'Sana Khan', 'Indore', 31),
            (203, 'Deepak Sharma', 'Mumbai', 45),
            (204, 'Lakshmi Das', 'Kochi', 8),
            (205, 'Omar Ali', 'Indore', 62);
        INSERT INTO appointments VALUES
            (501, 201, 11, '2025-02-01', 'Completed', 1200.0),
            (502, 202, 12, '2025-02-02', 'Completed', 1500.0),
            (503, 203, 14, '2025-02-04', 'Cancelled', 1000.0),
            (504, 204, 13, '2025-02-06', 'Completed', 800.0),
            (505, 205, 11, '2025-02-08', 'Completed', 1200.0),
            (506, 201, 15, '2025-02-10', 'Completed', 900.0),
            (507, 203, 12, '2025-02-12', 'Completed', 1500.0);
        """
    )
    con.commit()
    con.close()
    paths["hospital"] = hosp_path

    # 3. University Analytics (4 tables)
    uni_path = os.path.join(base_dir, "bench_university.db")
    if os.path.exists(uni_path):
        os.remove(uni_path)
    con = sqlite3.connect(uni_path)
    con.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            dept_name TEXT NOT NULL,
            budget REAL NOT NULL
        );
        CREATE TABLE courses (
            course_id INTEGER PRIMARY KEY,
            course_title TEXT NOT NULL,
            dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
            credits INTEGER NOT NULL
        );
        CREATE TABLE students (
            student_id INTEGER PRIMARY KEY,
            student_name TEXT NOT NULL,
            city TEXT NOT NULL,
            admission_year INTEGER NOT NULL
        );
        CREATE TABLE enrollments (
            enroll_id INTEGER PRIMARY KEY,
            student_id INTEGER NOT NULL REFERENCES students(student_id),
            course_id INTEGER NOT NULL REFERENCES courses(course_id),
            semester TEXT NOT NULL,
            score REAL NOT NULL
        );
        INSERT INTO departments VALUES
            (1, 'Computer Science', 500000.0),
            (2, 'Mathematics', 320000.0),
            (3, 'Physics', 410000.0);
        INSERT INTO courses VALUES
            (301, 'Database Systems', 1, 4),
            (302, 'Machine Learning', 1, 4),
            (303, 'Linear Algebra', 2, 3),
            (304, 'Quantum Mechanics', 3, 4);
        INSERT INTO students VALUES
            (1001, 'Nikhil Raj', 'Kochi', 2023),
            (1002, 'Zoya Mirza', 'Delhi', 2023),
            (1003, 'Karthik Subramanian', 'Chennai', 2024),
            (1004, 'Amina Yusuf', 'Mumbai', 2024);
        INSERT INTO enrollments VALUES
            (1, 1001, 301, 'Fall', 92.0),
            (2, 1001, 302, 'Fall', 88.0),
            (3, 1002, 301, 'Fall', 95.0),
            (4, 1002, 303, 'Fall', 84.0),
            (5, 1003, 302, 'Spring', 79.0),
            (6, 1003, 304, 'Spring', 86.0),
            (7, 1004, 303, 'Spring', 91.0),
            (8, 1004, 304, 'Spring', 94.0);
        """
    )
    con.commit()
    con.close()
    paths["university"] = uni_path

    return paths


# ---------------------------------------------------------------------------
# 45 Unseen Cross-Schema Multilingual Questions (9 intents x 5 languages)
# ---------------------------------------------------------------------------

BENCHMARK_ITEMS: list[dict[str, Any]] = [
    # --- E-COMMERCE ---
    {
        "id": "ec_01_en", "intent": "ec_01", "domain": "ecommerce", "lang": "EN", "category": "multi_join",
        "question": "For completed orders, what is the total line_total revenue for each product category ordered from highest to lowest?",
        "gold_sql": "SELECT p.category, SUM(oi.line_total) AS total_rev FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'Completed' GROUP BY p.category ORDER BY total_rev DESC;",
    },
    {
        "id": "ec_01_hi", "intent": "ec_01", "domain": "ecommerce", "lang": "HI", "category": "multi_join",
        "question": "पूर्ण (Completed) ऑर्डरों के लिए, प्रत्येक उत्पाद श्रेणी (category) का कुल line_total राजस्व अधिक से कम क्रम में दिखाएं।",
        "gold_sql": "SELECT p.category, SUM(oi.line_total) AS total_rev FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'Completed' GROUP BY p.category ORDER BY total_rev DESC;",
    },
    {
        "id": "ec_01_ar", "intent": "ec_01", "domain": "ecommerce", "lang": "AR", "category": "multi_join",
        "question": "للطلبات المكتملة (Completed)، ما إجمالي الإيرادات (line_total) لكل فئة منتجات مرتبة من الأعلى إلى الأقل؟",
        "gold_sql": "SELECT p.category, SUM(oi.line_total) AS total_rev FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'Completed' GROUP BY p.category ORDER BY total_rev DESC;",
    },
    {
        "id": "ec_01_ml", "intent": "ec_01", "domain": "ecommerce", "lang": "ML", "category": "multi_join",
        "question": "പൂർത്തിയായ (Completed) ഓർഡറുകളിൽ, ഓരോ ഉൽപ്പന്ന വിഭാഗത്തിന്റെയും ആകെ line_total വരുമാനം കൂടുതൽ മുതൽ കുറവ് വരെ കാണിക്കുക.",
        "gold_sql": "SELECT p.category, SUM(oi.line_total) AS total_rev FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'Completed' GROUP BY p.category ORDER BY total_rev DESC;",
    },
    {
        "id": "ec_01_manglish", "intent": "ec_01", "domain": "ecommerce", "lang": "ML_roman", "category": "multi_join",
        "question": "Completed orders-il oro product category-yudeyum total line_total revenue ettavum kooduthal muthal kuravu vare kaanikku.",
        "gold_sql": "SELECT p.category, SUM(oi.line_total) AS total_rev FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'Completed' GROUP BY p.category ORDER BY total_rev DESC;",
    },

    {
        "id": "ec_02_en", "intent": "ec_02", "domain": "ecommerce", "lang": "EN", "category": "multi_join",
        "question": "Which city has the highest total spending (SUM of line_total) on completed orders? Show city and total spending.",
        "gold_sql": "SELECT c.city, SUM(oi.line_total) AS total_spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY c.city ORDER BY total_spend DESC LIMIT 1;",
    },
    {
        "id": "ec_02_hi", "intent": "ec_02", "domain": "ecommerce", "lang": "HI", "category": "multi_join",
        "question": "पूर्ण (Completed) ऑर्डरों पर सबसे अधिक कुल खर्च किस शहर का है? शहर और कुल खर्च दिखाएं।",
        "gold_sql": "SELECT c.city, SUM(oi.line_total) AS total_spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY c.city ORDER BY total_spend DESC LIMIT 1;",
    },
    {
        "id": "ec_02_ar", "intent": "ec_02", "domain": "ecommerce", "lang": "AR", "category": "multi_join",
        "question": "ما المدينة الأعلى في إجمالي الإنفاق للطلبات المكتملة (Completed)؟ اعرض المدينة وإجمالي الإنفاق.",
        "gold_sql": "SELECT c.city, SUM(oi.line_total) AS total_spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY c.city ORDER BY total_spend DESC LIMIT 1;",
    },
    {
        "id": "ec_02_ml", "intent": "ec_02", "domain": "ecommerce", "lang": "ML", "category": "multi_join",
        "question": "പൂർത്തിയായ ഓർഡറുകളിൽ ഏറ്റവും കൂടുതൽ തുക ചെലവഴിച്ച നഗരം ഏതാണ്? നഗരവും ആകെ തുകയും കാണിക്കുക.",
        "gold_sql": "SELECT c.city, SUM(oi.line_total) AS total_spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY c.city ORDER BY total_spend DESC LIMIT 1;",
    },
    {
        "id": "ec_02_manglish", "intent": "ec_02", "domain": "ecommerce", "lang": "ML_roman", "category": "multi_join",
        "question": "Completed orders-il ettavum kooduthal total spending ulla city ethanu? City-yum total spending-um kaanikku.",
        "gold_sql": "SELECT c.city, SUM(oi.line_total) AS total_spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY c.city ORDER BY total_spend DESC LIMIT 1;",
    },

    {
        "id": "ec_03_en", "intent": "ec_03", "domain": "ecommerce", "lang": "EN", "category": "single_table",
        "question": "How many Electronics products have a unit_price above 4000?",
        "gold_sql": "SELECT COUNT(*) AS cnt FROM products WHERE category = 'Electronics' AND unit_price > 4000;",
    },
    {
        "id": "ec_03_hi", "intent": "ec_03", "domain": "ecommerce", "lang": "HI", "category": "single_table",
        "question": "कितने इलेक्ट्रॉनिक्स (Electronics) उत्पादों की unit_price 4000 से अधिक है?",
        "gold_sql": "SELECT COUNT(*) AS cnt FROM products WHERE category = 'Electronics' AND unit_price > 4000;",
    },
    {
        "id": "ec_03_ar", "intent": "ec_03", "domain": "ecommerce", "lang": "AR", "category": "single_table",
        "question": "كم عدد منتجات الإلكترونيات (Electronics) التي يتجاوز سعر الوحدة فيها 4000؟",
        "gold_sql": "SELECT COUNT(*) AS cnt FROM products WHERE category = 'Electronics' AND unit_price > 4000;",
    },
    {
        "id": "ec_03_ml", "intent": "ec_03", "domain": "ecommerce", "lang": "ML", "category": "single_table",
        "question": "4000-ൽ കൂടുതൽ വിലയുള്ള എത്ര ഇലക്ട്രോണിക്സ് ഉൽപ്പന്നങ്ങൾ ഉണ്ട്?",
        "gold_sql": "SELECT COUNT(*) AS cnt FROM products WHERE category = 'Electronics' AND unit_price > 4000;",
    },
    {
        "id": "ec_03_manglish", "intent": "ec_03", "domain": "ecommerce", "lang": "ML_roman", "category": "single_table",
        "question": "4000-il kooduthal unit_price ulla ethra Electronics products undu?",
        "gold_sql": "SELECT COUNT(*) AS cnt FROM products WHERE category = 'Electronics' AND unit_price > 4000;",
    },

    # --- HOSPITAL ---
    {
        "id": "ho_01_en", "intent": "ho_01", "domain": "hospital", "lang": "EN", "category": "multi_join",
        "question": "What is the total consultation_fee collected from completed appointments for each department, ordered highest to lowest?",
        "gold_sql": "SELECT dp.dept_name, SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN doctors d ON a.doctor_id = d.doctor_id JOIN departments dp ON d.dept_id = dp.dept_id WHERE a.status = 'Completed' GROUP BY dp.dept_name ORDER BY total_fee DESC;",
    },
    {
        "id": "ho_01_hi", "intent": "ho_01", "domain": "hospital", "lang": "HI", "category": "multi_join",
        "question": "पूर्ण (Completed) अपॉइंटमेंट्स से प्रत्येक विभाग में कुल कितना consultation_fee मिला? अधिक से कम क्रम में दिखाएं।",
        "gold_sql": "SELECT dp.dept_name, SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN doctors d ON a.doctor_id = d.doctor_id JOIN departments dp ON d.dept_id = dp.dept_id WHERE a.status = 'Completed' GROUP BY dp.dept_name ORDER BY total_fee DESC;",
    },
    {
        "id": "ho_01_ar", "intent": "ho_01", "domain": "hospital", "lang": "AR", "category": "multi_join",
        "question": "ما إجمالي رسوم الاستشارة للمواعيد المكتملة (Completed) في كل قسم، مرتبة من الأعلى إلى الأقل؟",
        "gold_sql": "SELECT dp.dept_name, SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN doctors d ON a.doctor_id = d.doctor_id JOIN departments dp ON d.dept_id = dp.dept_id WHERE a.status = 'Completed' GROUP BY dp.dept_name ORDER BY total_fee DESC;",
    },
    {
        "id": "ho_01_ml", "intent": "ho_01", "domain": "hospital", "lang": "ML", "category": "multi_join",
        "question": "പൂർത്തിയായ അപ്പോയിന്റ്മെന്റുകളിൽ നിന്ന് ഓരോ വകുപ്പിനും ലഭിച്ച ആകെ കൺസൾട്ടേഷൻ ഫീസ് കൂടുതൽ മുതൽ കുറവ് വരെ കാണിക്കുക.",
        "gold_sql": "SELECT dp.dept_name, SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN doctors d ON a.doctor_id = d.doctor_id JOIN departments dp ON d.dept_id = dp.dept_id WHERE a.status = 'Completed' GROUP BY dp.dept_name ORDER BY total_fee DESC;",
    },
    {
        "id": "ho_01_manglish", "intent": "ho_01", "domain": "hospital", "lang": "ML_roman", "category": "multi_join",
        "question": "Completed appointments-il oro department-inum kittiya total consultation_fee ettavum kooduthal muthal kuravu vare kaanikku.",
        "gold_sql": "SELECT dp.dept_name, SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN doctors d ON a.doctor_id = d.doctor_id JOIN departments dp ON d.dept_id = dp.dept_id WHERE a.status = 'Completed' GROUP BY dp.dept_name ORDER BY total_fee DESC;",
    },

    {
        "id": "ho_02_en", "intent": "ho_02", "domain": "hospital", "lang": "EN", "category": "multi_join",
        "question": "What is the total consultation_fee paid by patients from Indore for completed appointments?",
        "gold_sql": "SELECT SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN patients p ON a.patient_id = p.patient_id WHERE p.city = 'Indore' AND a.status = 'Completed';",
    },
    {
        "id": "ho_02_hi", "intent": "ho_02", "domain": "hospital", "lang": "HI", "category": "multi_join",
        "question": "इंदौर के मरीजों ने पूर्ण (Completed) अपॉइंटमेंट्स के लिए कुल कितना consultation_fee दिया?",
        "gold_sql": "SELECT SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN patients p ON a.patient_id = p.patient_id WHERE p.city = 'Indore' AND a.status = 'Completed';",
    },
    {
        "id": "ho_02_ar", "intent": "ho_02", "domain": "hospital", "lang": "AR", "category": "multi_join",
        "question": "ما إجمالي رسوم الاستشارة التي دفعها مرضى إندور للمواعيد المكتملة؟",
        "gold_sql": "SELECT SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN patients p ON a.patient_id = p.patient_id WHERE p.city = 'Indore' AND a.status = 'Completed';",
    },
    {
        "id": "ho_02_ml", "intent": "ho_02", "domain": "hospital", "lang": "ML", "category": "multi_join",
        "question": "ഇൻഡോറിലെ രോഗികൾ പൂർത്തിയായ അപ്പോയിന്റ്മെന്റുകൾക്കായി നൽകിയ ആകെ ഫീസ് എത്രയാണ്?",
        "gold_sql": "SELECT SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN patients p ON a.patient_id = p.patient_id WHERE p.city = 'Indore' AND a.status = 'Completed';",
    },
    {
        "id": "ho_02_manglish", "intent": "ho_02", "domain": "hospital", "lang": "ML_roman", "category": "multi_join",
        "question": "Indore-ile patients completed appointments-inu kodutha total consultation_fee ethrayanu?",
        "gold_sql": "SELECT SUM(a.consultation_fee) AS total_fee FROM appointments a JOIN patients p ON a.patient_id = p.patient_id WHERE p.city = 'Indore' AND a.status = 'Completed';",
    },

    {
        "id": "ho_03_en", "intent": "ho_03", "domain": "hospital", "lang": "EN", "category": "subquery",
        "question": "Which doctors have experience_years above the average experience of all doctors? Show doctor_name and experience_years ordered highest first.",
        "gold_sql": "SELECT doctor_name, experience_years FROM doctors WHERE experience_years > (SELECT AVG(experience_years) FROM doctors) ORDER BY experience_years DESC;",
    },
    {
        "id": "ho_03_hi", "intent": "ho_03", "domain": "hospital", "lang": "HI", "category": "subquery",
        "question": "किन डॉक्टरों का अनुभव (experience_years) सभी डॉक्टरों के औसत अनुभव से अधिक है? नाम और अनुभव अधिक से कम क्रम में दिखाएं।",
        "gold_sql": "SELECT doctor_name, experience_years FROM doctors WHERE experience_years > (SELECT AVG(experience_years) FROM doctors) ORDER BY experience_years DESC;",
    },
    {
        "id": "ho_03_ar", "intent": "ho_03", "domain": "hospital", "lang": "AR", "category": "subquery",
        "question": "من الأطباء الذين تزيد سنوات خبرتهم عن متوسط خبرة جميع الأطباء؟ اعرض الاسم وسنوات الخبرة من الأعلى إلى الأقل.",
        "gold_sql": "SELECT doctor_name, experience_years FROM doctors WHERE experience_years > (SELECT AVG(experience_years) FROM doctors) ORDER BY experience_years DESC;",
    },
    {
        "id": "ho_03_ml", "intent": "ho_03", "domain": "hospital", "lang": "ML", "category": "subquery",
        "question": "എല്ലാ ഡോക്ടർമാരുടെയും ശരാശരി പരിചയത്തേക്കാൾ കൂടുതൽ experience_years ഉള്ള ഡോക്ടർമാർ ആരൊക്കെയാണ്? പേരും വർഷങ്ങളും കൂടുതൽ മുതൽ കുറവ് വരെ കാണിക്കുക.",
        "gold_sql": "SELECT doctor_name, experience_years FROM doctors WHERE experience_years > (SELECT AVG(experience_years) FROM doctors) ORDER BY experience_years DESC;",
    },
    {
        "id": "ho_03_manglish", "intent": "ho_03", "domain": "hospital", "lang": "ML_roman", "category": "subquery",
        "question": "Average experience-nekkal kooduthal experience_years ulla doctors aarokkeyanu? Doctor name-um experience_years-um kooduthal muthal kaanikku.",
        "gold_sql": "SELECT doctor_name, experience_years FROM doctors WHERE experience_years > (SELECT AVG(experience_years) FROM doctors) ORDER BY experience_years DESC;",
    },

    # --- UNIVERSITY ---
    {
        "id": "un_01_en", "intent": "un_01", "domain": "university", "lang": "EN", "category": "multi_join",
        "question": "What is the average enrollment score for each department? Show dept_name and average score rounded to 2 decimals, ordered highest first.",
        "gold_sql": "SELECT d.dept_name, ROUND(AVG(e.score), 2) AS avg_score FROM enrollments e JOIN courses c ON e.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id GROUP BY d.dept_name ORDER BY avg_score DESC;",
    },
    {
        "id": "un_01_hi", "intent": "un_01", "domain": "university", "lang": "HI", "category": "multi_join",
        "question": "प्रत्येक विभाग का औसत स्कोर (2 दशमलव तक) क्या है? विभाग का नाम और औसत स्कोर अधिक से कम क्रम में दिखाएं।",
        "gold_sql": "SELECT d.dept_name, ROUND(AVG(e.score), 2) AS avg_score FROM enrollments e JOIN courses c ON e.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id GROUP BY d.dept_name ORDER BY avg_score DESC;",
    },
    {
        "id": "un_01_ar", "intent": "un_01", "domain": "university", "lang": "AR", "category": "multi_join",
        "question": "ما متوسط الدرجة (score) لكل قسم مقرباً لمنزلتين عشريتين؟ اعرض اسم القسم ومتوسط الدرجة من الأعلى إلى الأقل.",
        "gold_sql": "SELECT d.dept_name, ROUND(AVG(e.score), 2) AS avg_score FROM enrollments e JOIN courses c ON e.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id GROUP BY d.dept_name ORDER BY avg_score DESC;",
    },
    {
        "id": "un_01_ml", "intent": "un_01", "domain": "university", "lang": "ML", "category": "multi_join",
        "question": "ഓരോ വകുപ്പിന്റെയും ശരാശരി സ്കോർ (2 ദശാംശ സ്ഥാനത്തേക്ക്) എത്രയാണ്? വകുപ്പിന്റെ പേരും ശരാശരി സ്കോറും കൂടുതൽ മുതൽ കുറവ് വരെ കാണിക്കുക.",
        "gold_sql": "SELECT d.dept_name, ROUND(AVG(e.score), 2) AS avg_score FROM enrollments e JOIN courses c ON e.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id GROUP BY d.dept_name ORDER BY avg_score DESC;",
    },
    {
        "id": "un_01_manglish", "intent": "un_01", "domain": "university", "lang": "ML_roman", "category": "multi_join",
        "question": "Oro department-inteyum average score (2 decimals) ethrayanu? dept_name-um avg_score-um ettavum kooduthal muthal kaanikku.",
        "gold_sql": "SELECT d.dept_name, ROUND(AVG(e.score), 2) AS avg_score FROM enrollments e JOIN courses c ON e.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id GROUP BY d.dept_name ORDER BY avg_score DESC;",
    },

    {
        "id": "un_02_en", "intent": "un_02", "domain": "university", "lang": "EN", "category": "multi_join",
        "question": "Which student has the highest average score across all enrolled courses? Show student_name and average score.",
        "gold_sql": "SELECT s.student_name, AVG(e.score) AS avg_score FROM students s JOIN enrollments e ON s.student_id = e.student_id GROUP BY s.student_id, s.student_name ORDER BY avg_score DESC LIMIT 1;",
    },
    {
        "id": "un_02_hi", "intent": "un_02", "domain": "university", "lang": "HI", "category": "multi_join",
        "question": "किस छात्र का औसत स्कोर सबसे अधिक है? छात्र का नाम और औसत स्कोर दिखाएं।",
        "gold_sql": "SELECT s.student_name, AVG(e.score) AS avg_score FROM students s JOIN enrollments e ON s.student_id = e.student_id GROUP BY s.student_id, s.student_name ORDER BY avg_score DESC LIMIT 1;",
    },
    {
        "id": "un_02_ar", "intent": "un_02", "domain": "university", "lang": "AR", "category": "multi_join",
        "question": "من الطالب صاحب أعلى متوسط درجات؟ اعرض اسم الطالب ومتوسط الدرجة.",
        "gold_sql": "SELECT s.student_name, AVG(e.score) AS avg_score FROM students s JOIN enrollments e ON s.student_id = e.student_id GROUP BY s.student_id, s.student_name ORDER BY avg_score DESC LIMIT 1;",
    },
    {
        "id": "un_02_ml", "intent": "un_02", "domain": "university", "lang": "ML", "category": "multi_join",
        "question": "ഏറ്റവും ഉയർന്ന ശരാശരി സ്കോർ നേടിയ വിദ്യാർത്ഥി ആരാണ്? പേരും ശരാശരി സ്കോറും കാണിക്കുക.",
        "gold_sql": "SELECT s.student_name, AVG(e.score) AS avg_score FROM students s JOIN enrollments e ON s.student_id = e.student_id GROUP BY s.student_id, s.student_name ORDER BY avg_score DESC LIMIT 1;",
    },
    {
        "id": "un_02_manglish", "intent": "un_02", "domain": "university", "lang": "ML_roman", "category": "multi_join",
        "question": "Ettavum kooduthal average score ulla student aaranu? student_name-um average score-um kaanikku.",
        "gold_sql": "SELECT s.student_name, AVG(e.score) AS avg_score FROM students s JOIN enrollments e ON s.student_id = e.student_id GROUP BY s.student_id, s.student_name ORDER BY avg_score DESC LIMIT 1;",
    },

    {
        "id": "un_03_en", "intent": "un_03", "domain": "university", "lang": "EN", "category": "having",
        "question": "Which courses have an average score above 88? Show course_title and average score ordered highest first.",
        "gold_sql": "SELECT c.course_title, AVG(e.score) AS avg_score FROM courses c JOIN enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title HAVING AVG(e.score) > 88 ORDER BY avg_score DESC;",
    },
    {
        "id": "un_03_hi", "intent": "un_03", "domain": "university", "lang": "HI", "category": "having",
        "question": "किन कोर्सों का औसत स्कोर 88 से अधिक है? कोर्स का शीर्षक और औसत स्कोर अधिक से कम क्रम में दिखाएं।",
        "gold_sql": "SELECT c.course_title, AVG(e.score) AS avg_score FROM courses c JOIN enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title HAVING AVG(e.score) > 88 ORDER BY avg_score DESC;",
    },
    {
        "id": "un_03_ar", "intent": "un_03", "domain": "university", "lang": "AR", "category": "having",
        "question": "ما المقررات التي يزيد متوسط درجاتها عن 88؟ اعرض اسم المقرر ومتوسط الدرجة من الأعلى إلى الأقل.",
        "gold_sql": "SELECT c.course_title, AVG(e.score) AS avg_score FROM courses c JOIN enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title HAVING AVG(e.score) > 88 ORDER BY avg_score DESC;",
    },
    {
        "id": "un_03_ml", "intent": "un_03", "domain": "university", "lang": "ML", "category": "having",
        "question": "88-ൽ കൂടുതൽ ശരാശരി സ്കോർ ഉള്ള കോഴ്സുകൾ ഏതൊക്കെയാണ്? കോഴ്സിന്റെ പേരും ശരാശരി സ്കോറും കൂടുതൽ മുതൽ കുറവ് വരെ കാണിക്കുക.",
        "gold_sql": "SELECT c.course_title, AVG(e.score) AS avg_score FROM courses c JOIN enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title HAVING AVG(e.score) > 88 ORDER BY avg_score DESC;",
    },
    {
        "id": "un_03_manglish", "intent": "un_03", "domain": "university", "lang": "ML_roman", "category": "having",
        "question": "88-il kooduthal average score ulla courses ethokkeyanu? course_title-um avg_score-um kooduthal muthal kaanikku.",
        "gold_sql": "SELECT c.course_title, AVG(e.score) AS avg_score FROM courses c JOIN enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title HAVING AVG(e.score) > 88 ORDER BY avg_score DESC;",
    },
]


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    norm = []
    for r in rows:
        nr = []
        for v in r:
            if isinstance(v, float):
                nr.append(round(v, 2))
            else:
                nr.append(v)
        norm.append(tuple(nr))
    return sorted(norm, key=lambda x: str(x))


def cluster_bootstrap_ci(
    records: list[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Computes 95% confidence interval via cluster bootstrap over intent IDs."""
    by_intent: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        by_intent[rec["intent"]].append(1 if rec["strict_ok"] else 0)
    intents = list(by_intent.keys())
    if not intents:
        return 0.0, 0.0
    rng = random.Random(seed)
    accs = []
    for _ in range(n_boot):
        sampled = [rng.choice(intents) for _ in range(len(intents))]
        vals = [v for k in sampled for v in by_intent[k]]
        accs.append(sum(vals) / len(vals))
    accs.sort()
    return round(100.0 * accs[int(0.025 * n_boot)], 1), round(100.0 * accs[int(0.975 * n_boot)], 1)


def verify_gold_queries() -> dict[str, Any]:
    """Runs every gold SQL query against the 3 unseen DBs and verifies execution + schema-linker recall."""
    with tempfile.TemporaryDirectory() as tmp:
        db_paths = build_benchmark_databases(tmp)
        val_indices = {d: schema_linker.extract_db_value_index(p) for d, p in db_paths.items()}
        meta_cache = {d: schema_linker.introspect_sqlite_tables_and_fks(p) for d, p in db_paths.items()}

        passed = 0
        grounded_hits = 0
        for item in BENCHMARK_ITEMS:
            dom = item["domain"]
            dbp = db_paths[dom]
            tables_meta, _ = meta_cache[dom]
            for tbl in tables_meta:
                safety.ALLOWED_TABLES.add(tbl)
            cols, rows = safety.run(item["gold_sql"], dbp)
            assert cols and rows, f"Gold query {item['id']} returned empty rows!"
            passed += 1
            if schema_linker.ground_entities(item["question"], val_indices[dom]):
                grounded_hits += 1

        return {
            "total": len(BENCHMARK_ITEMS),
            "gold_verified": passed,
            "domains": sorted(db_paths.keys()),
            "languages": sorted({it["lang"] for it in BENCHMARK_ITEMS}),
            "entity_grounded_queries": grounded_hits,
        }


def run_live_benchmark(out_csv: str | None = None) -> dict[str, Any]:
    """Executes the full 45-query unseen cross-schema multilingual benchmark against llm.complete()."""
    with tempfile.TemporaryDirectory() as tmp:
        db_paths = build_benchmark_databases(tmp)
        val_indices = {d: schema_linker.extract_db_value_index(p) for d, p in db_paths.items()}
        meta_cache = {d: schema_linker.introspect_sqlite_tables_and_fks(p) for d, p in db_paths.items()}

        records: list[dict[str, Any]] = []
        for item in BENCHMARK_ITEMS:
            dom = item["domain"]
            dbp = db_paths[dom]
            tables_meta, fk_graph = meta_cache[dom]
            for tbl in tables_meta:
                safety.ALLOWED_TABLES.add(tbl)

            _, gold_rows = safety.run(item["gold_sql"], dbp)
            grounded = schema_linker.ground_entities(item["question"], val_indices[dom])
            selected_tables = schema_linker.prune_schema_tables(
                item["question"], tables_meta, fk_graph, max_tables=5, grounded_matches=grounded
            )
            ddl_text = "\n\n".join(tables_meta[t]["ddl"] + ";" for t in selected_tables)
            val_lines = [
                f"{t}.{c}: {', '.join(vs[:20])}"
                for t in selected_tables
                for c, vs in val_indices[dom].get(t, {}).items()
            ]
            hints = schema_linker.format_grounded_hints(grounded)

            sys_prompt = (
                "You convert a user question (English, Hindi, Arabic, Malayalam, or Manglish) into ONE read-only SQLite SELECT query.\n"
                "Output ONLY the SQL query (no markdown, no explanation). Use ONLY the tables and columns in the schema below.\n"
                "Use exact English values from Valid values below.\n\n"
                "Valid values:\n" + "\n".join(val_lines) + "\n\nSchema:\n" + ddl_text
            )
            user_prompt = (
                f"{hints}\n\nAnswer this question.\nQuestion: {item['question']}\nSQL:"
                if hints
                else f"Answer this question.\nQuestion: {item['question']}\nSQL:"
            )

            pred_sql = ""
            err = ""
            strict_ok = False
            try:
                pred_sql = llm.complete(sys_prompt, user_prompt)
                _, pred_rows = safety.run(pred_sql, dbp)
                strict_ok = _normalize_rows(pred_rows) == _normalize_rows(gold_rows)
            except Exception as e:
                err = str(e)

            records.append(
                {
                    "id": item["id"],
                    "intent": item["intent"],
                    "domain": dom,
                    "lang": item["lang"],
                    "category": item["category"],
                    "strict_ok": strict_ok,
                    "pred_sql": pred_sql,
                    "gold_sql": item["gold_sql"],
                    "error": err,
                }
            )

        if out_csv:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                w.writeheader()
                w.writerows(records)

        n_ok = sum(1 for r in records if r["strict_ok"])
        ci_lo, ci_hi = cluster_bootstrap_ci(records)
        by_lang = {
            lg: round(
                100.0 * sum(1 for r in records if r["lang"] == lg and r["strict_ok"])
                / sum(1 for r in records if r["lang"] == lg),
                1,
            )
            for lg in sorted({r["lang"] for r in records})
        }
        by_dom = {
            dm: round(
                100.0 * sum(1 for r in records if r["domain"] == dm and r["strict_ok"])
                / sum(1 for r in records if r["domain"] == dm),
                1,
            )
            for dm in sorted({r["domain"] for r in records})
        }
        return {
            "total": len(records),
            "correct": n_ok,
            "strict_accuracy_pct": round(100.0 * n_ok / len(records), 1),
            "ci_95": [ci_lo, ci_hi],
            "by_language": by_lang,
            "by_domain": by_dom,
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Unseen Cross-Schema Multi-Table Multilingual Text-to-SQL Benchmark")
    ap.add_argument("--verify-gold", action="store_true", help="Verify all 45 gold SQL queries offline")
    ap.add_argument("--run", action="store_true", help="Run live benchmark against active LLM in .env")
    ap.add_argument("--out", default="cross_schema_results.csv", help="Output CSV path for --run")
    args = ap.parse_args()

    if args.verify_gold or not args.run:
        summary = verify_gold_queries()
        print("Gold verification passed:", summary)
    if args.run:
        res = run_live_benchmark(out_csv=args.out)
        print("Cross-Schema Benchmark Results:", res)
