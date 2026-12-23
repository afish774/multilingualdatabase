# Help test a multilingual "ask your data" tool (about 20 minutes)

I'm building a tool that lets people ask questions about a sales table in their own language (Hindi, Arabic, Malayalam) and answers them from the data. I need real questions written by native speakers so I can test it honestly.

## The data
Sales of a clothing retail chain in India. Each row is one order with: state, city, month, category (Women / Men / Kids), clothing type (for example Hoodies, Jeans), quantity, price, revenue, profit, store type (for example rented or owned) and staff count. Only Indian states and cities appear.

## What to do
Write **15 questions** in your language, the way you would naturally ask a colleague. Please:

- **Do not translate from English.** Write what comes to mind in your own words and dialect.
- Mix question types: totals, averages, "which is the highest / lowest", top 5, percentages, comparisons between two states or months, filters by city or month.
- Include a few casual or short questions, and 1-2 questions that use an English word the way you normally would in daily speech.
- It is fine if some questions feel slightly vague. Real users ask vague questions.
- Malayalam speakers: if you also type Malayalam in English letters (Manglish), please add 3-4 questions that way.

## How to send
A simple spreadsheet or text list is fine, one question per line, with your language at the top. Nothing about you needs to be included. If you would like to be credited in the project, tell me how you want your name written.

Thank you!

---
*For the project owner: add `gold_sql` for each question yourself, using `native_questions.csv` with columns `language, question, gold_sql, notes`, then run `python import_native.py`.*
