import { useEffect, useRef, useState, type PointerEvent } from "react";
import { Link } from "react-router-dom";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import {
  ArrowRight,
  Check,
  Database,
  FileJson,
  Globe2,
  Lock,
  ShieldCheck,
  Terminal,
  Zap,
} from "lucide-react";
import { Navbar, BrandMark } from "@/components/Navbar";
import { useAuth } from "@/context/AuthContext";

gsap.registerPlugin(ScrollTrigger);

interface PreviewSample {
  code: string;
  label: string;
  dir?: "rtl" | "ltr";
  question: string;
  interpretation: string;
  sql: string;
  mql: string;
  columns: string[];
  rows: (string | number)[][];
  latency: string;
}

const PREVIEW_SAMPLES: PreviewSample[] = [
  {
    code: "EN",
    label: "English",
    question: "For each region, show its percentage share of total revenue ordered highest to lowest.",
    interpretation: "Revenue percentage share across all regions via state_regions join",
    sql: `SELECT r.region,
       ROUND(100.0 * SUM(s.revenue) / (SELECT SUM(revenue) FROM zudio_sales), 2) AS share_pct
FROM zudio_sales s
JOIN state_regions r ON s.state = r.state
GROUP BY r.region
ORDER BY share_pct DESC;`,
    mql: `db.zudio_sales.aggregate([
  { "$group": { "_id": "$region", "rev": { "$sum": "$revenue" } } },
  { "$sort": { "rev": -1 } }
])`,
    columns: ["region", "share_pct"],
    rows: [
      ["West", "34.18%"],
      ["North", "28.92%"],
      ["South", "22.41%"],
      ["East", "14.49%"],
    ],
    latency: "412 ms",
  },
  {
    code: "ML",
    label: "മലയാളം",
    question: "ഏറ്റവും കൂടുതൽ മൊത്തം ലാഭം നേടിയ 3 സംസ്ഥാനങ്ങളും അവയുടെ ലാഭവും കാണിക്കൂ.",
    interpretation: "Top 3 states ranked by total sales_profit descending",
    sql: `SELECT state, SUM(sales_profit) AS total_profit
FROM zudio_sales
GROUP BY state
ORDER BY total_profit DESC
LIMIT 3;`,
    mql: `db.zudio_sales.aggregate([
  { "$group": { "_id": "$state", "total_profit": { "$sum": "$sales_profit" } } },
  { "$sort": { "total_profit": -1 } },
  { "$limit": 3 }
])`,
    columns: ["state", "total_profit"],
    rows: [
      ["Maharashtra", "₹4,821,640"],
      ["Gujarat", "₹3,948,120"],
      ["Karnataka", "₹3,412,890"],
    ],
    latency: "386 ms",
  },
  {
    code: "HI",
    label: "हिन्दी",
    question: "अक्टूबर में बच्चों के कपड़ों से कुल कितना राजस्व और कितने ऑर्डर मिले?",
    interpretation: "Total revenue and order count for Kids category in October",
    sql: `SELECT COUNT(*) AS total_orders,
       SUM(revenue) AS total_revenue
FROM zudio_sales
WHERE month = 'October' AND category = 'Kids';`,
    mql: `db.zudio_sales.aggregate([
  { "$match": { "month": "October", "category": "Kids" } },
  { "$group": { "_id": null, "total_orders": { "$sum": 1 }, "total_revenue": { "$sum": "$revenue" } } }
])`,
    columns: ["total_orders", "total_revenue"],
    rows: [[241, "₹1,482,910"]],
    latency: "354 ms",
  },
  {
    code: "AR",
    label: "العربية",
    dir: "rtl",
    question: "ما هي الولايات الثلاث الأكثر ربحاً مع عدد المبيعات في كل ولاية؟",
    interpretation: "Top 3 most profitable states with total sales count",
    sql: `SELECT state, COUNT(*) AS sales_count, SUM(sales_profit) AS total_profit
FROM zudio_sales
GROUP BY state
ORDER BY total_profit DESC
LIMIT 3;`,
    mql: `db.zudio_sales.aggregate([
  { "$group": { "_id": "$state", "sales_count": { "$sum": 1 }, "total_profit": { "$sum": "$sales_profit" } } },
  { "$sort": { "total_profit": -1 } },
  { "$limit": 3 }
])`,
    columns: ["state", "sales_count", "total_profit"],
    rows: [
      ["Maharashtra", 1412, "₹4,821,640"],
      ["Gujarat", 1188, "₹3,948,120"],
      ["Karnataka", 1044, "₹3,412,890"],
    ],
    latency: "398 ms",
  },
  {
    code: "MN",
    label: "Manglish",
    question: "Women category-il ettavum kuravu total profit ulla store number ethanu?",
    interpretation: "Store with the lowest total sales_profit in Women category",
    sql: `SELECT store_number, SUM(sales_profit) AS total_profit
FROM zudio_sales
WHERE category = 'Women'
GROUP BY store_number
ORDER BY total_profit ASC
LIMIT 1;`,
    mql: `db.zudio_sales.aggregate([
  { "$match": { "category": "Women" } },
  { "$group": { "_id": "$store_number", "total_profit": { "$sum": "$sales_profit" } } },
  { "$sort": { "total_profit": 1 } },
  { "$limit": 1 }
])`,
    columns: ["store_number", "total_profit"],
    rows: [[47, "₹68,420"]],
    latency: "341 ms",
  },
];

const DIALECT_EXAMPLES: Record<string, string> = {
  SQLite: `SELECT state, ROUND(100.0 * SUM(sales_profit) / SUM(revenue), 2) AS margin_pct
FROM zudio_sales
GROUP BY state
ORDER BY margin_pct DESC
LIMIT 5;`,
  PostgreSQL: `SELECT state, ROUND(CAST(100.0 * SUM(sales_profit) / SUM(revenue) AS NUMERIC), 2) AS margin_pct
FROM zudio_sales
GROUP BY state
ORDER BY margin_pct DESC
LIMIT 5;`,
  Snowflake: `SELECT state, ROUND(100.0 * SUM(sales_profit) / NULLIF(SUM(revenue), 0), 2) AS margin_pct
FROM zudio_sales
GROUP BY state
ORDER BY margin_pct DESC
LIMIT 5;`,
  "T-SQL": `SELECT TOP 5 state, ROUND(100.0 * SUM(sales_profit) / SUM(revenue), 2) AS margin_pct
FROM zudio_sales
GROUP BY state
ORDER BY margin_pct DESC;`,
  "MongoDB MQL": `db.zudio_sales.aggregate([
  { "$group": { "_id": "$state", "p": { "$sum": "$sales_profit" }, "r": { "$sum": "$revenue" } } },
  { "$project": { "_id": 0, "state": "$_id", "margin_pct": { "$round": [{ "$multiply": [100.0, { "$divide": ["$p", "$r"] }] }, 2] } } },
  { "$sort": { "margin_pct": -1 } },
  { "$limit": 5 }
])`,
};

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Schema Introspection",
    desc: "Samples SQLite, CSV/Excel, MongoDB Extended JSON/JSONL, or live Atlas M0 collections to extract DDL, date ranges, and capped valid values.",
  },
  {
    step: "02",
    title: "E5 Grounded Synthesis",
    desc: "Fine-tuned Qwen2.5-3B-QLoRA-v2 maps English, Hindi, Arabic, Malayalam, and code-mixed Manglish into exact schema identifiers.",
  },
  {
    step: "03",
    title: "Fail-Fast AST Guard",
    desc: "SQLGlot parses every statement before execution—blocking DROP, DELETE, UPDATE, ATTACH, and multi-statement injections with zero retries.",
  },
  {
    step: "04",
    title: "Execute & Transpile",
    desc: "Runs over read-only connections with row and timeout caps, then transpiles on demand to 7 dialects including live MongoDB MQL.",
  },
];

export function LandingPage() {
  const rootRef = useRef<HTMLDivElement>(null);
  const dockRef = useRef<HTMLDivElement>(null);
  const { user } = useAuth();
  const [sampleIdx, setSampleIdx] = useState(0);
  const [showMql, setShowMql] = useState(false);
  const [dialectTab, setDialectTab] = useState<string>("SQLite");
  const [shieldStep, setShieldStep] = useState(0);

  const activeSample = PREVIEW_SAMPLES[sampleIdx];

  useEffect(() => {
    const id = window.setInterval(() => {
      setShieldStep((prev) => (prev + 1) % 3);
    }, 1400);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;

    const ctx = gsap.context(() => {
      // Hero entrance choreography
      gsap.from(".hero-reveal", {
        y: 26,
        opacity: 0,
        duration: 0.85,
        stagger: 0.09,
        ease: "power3.out",
        clearProps: "transform",
      });

      // Ambient drifting silver-ice light field
      gsap.to(".ambient-orb-1", {
        x: 38,
        y: -24,
        scale: 1.06,
        duration: 9,
        repeat: -1,
        yoyo: true,
        ease: "sine.inOut",
      });
      gsap.to(".ambient-orb-2", {
        x: -32,
        y: 28,
        scale: 0.95,
        duration: 11,
        repeat: -1,
        yoyo: true,
        ease: "sine.inOut",
      });

      // Subtle floating levitation on the hero preview dock
      gsap.to(".hero-dock-float", {
        y: -7,
        duration: 3.6,
        repeat: -1,
        yoyo: true,
        ease: "sine.inOut",
      });

      // Benchmarks strip reveal
      gsap.from(".metric-item", {
        y: 20,
        opacity: 0,
        duration: 0.65,
        stagger: 0.08,
        ease: "power2.out",
        scrollTrigger: {
          trigger: "#benchmarks",
          start: "top 85%",
          once: true,
        },
      });

      // Bento grid staggered reveal
      gsap.from(".bento-reveal", {
        y: 28,
        opacity: 0,
        duration: 0.75,
        stagger: 0.1,
        ease: "power3.out",
        scrollTrigger: {
          trigger: "#capabilities",
          start: "top 80%",
          once: true,
        },
      });

      // Pipeline steps reveal
      gsap.from(".pipe-step", {
        y: 24,
        opacity: 0,
        duration: 0.7,
        stagger: 0.1,
        ease: "power3.out",
        scrollTrigger: {
          trigger: "#architecture",
          start: "top 82%",
          once: true,
        },
      });
    }, root);

    return () => ctx.revert();
  }, []);

  const handleDockPointer = (e: PointerEvent<HTMLDivElement>) => {
    const el = dockRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${(((e.clientX - rect.left) / rect.width) * 100).toFixed(1)}%`);
    el.style.setProperty("--my", `${(((e.clientY - rect.top) / rect.height) * 100).toFixed(1)}%`);
  };

  return (
    <div ref={rootRef} className="relative min-h-screen bg-[#f5f5f7] dark:bg-[#050507] text-[#1d1d1f] dark:text-[#f5f5f7] overflow-x-hidden">
      <Navbar />

      {/* Atmospheric Background Field */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden" aria-hidden="true">
        <div
          className="ambient-orb-1 absolute -top-48 left-1/2 -translate-x-1/2 h-[540px] w-[860px] rounded-full opacity-35 blur-[140px]"
          style={{
            background: "radial-gradient(circle, rgba(90,200,250,0.34) 0%, rgba(10,132,255,0.12) 45%, transparent 72%)",
          }}
        />
        <div
          className="ambient-orb-2 absolute top-[32%] -right-40 h-[420px] w-[420px] rounded-full opacity-25 blur-[130px]"
          style={{
            background: "radial-gradient(circle, rgba(255,255,255,0.22) 0%, rgba(148,163,184,0.08) 55%, transparent 75%)",
          }}
        />
        <div className="architectural-grid absolute inset-0" />
      </div>

      {/* HERO SECTION */}
      <section className="relative pt-32 pb-20 sm:pt-40 sm:pb-28 px-5">
        <div className="max-w-5xl mx-auto text-center">
          <div className="hero-reveal inline-flex items-center gap-2 rounded-full border border-black/10 dark:border-white/10 bg-white/80 dark:bg-white/[0.04] px-3.5 py-1.5 text-[12px] font-medium tracking-wide text-zinc-700 dark:text-zinc-300 backdrop-blur-md">
            <span className="h-1.5 w-1.5 rounded-full bg-[#30d158]" />
            <span>Qwen2.5-3B-QLoRA-v2 · E5 Retrieval · SQLGlot Read-Only Guard</span>
          </div>

          <h1 className="hero-reveal mt-7 text-[clamp(2.5rem,6.2vw,4.75rem)] font-semibold tracking-[-0.04em] leading-[1.03] text-zinc-950 dark:text-white">
            Ask in your language.
            <br />
            <span className="bg-gradient-to-b from-zinc-900 via-zinc-700 to-zinc-500 dark:from-white dark:via-zinc-200 dark:to-zinc-500 bg-clip-text text-transparent">
              Execute verified SQL.
            </span>
          </h1>

          <p className="hero-reveal mt-6 max-w-2xl mx-auto text-[16px] sm:text-[18px] leading-relaxed text-zinc-600 dark:text-zinc-400 font-normal">
            Production multilingual analytics across English, Hindi, Arabic, Malayalam, and Manglish.
            Query SQLite, MongoDB JSON exports, Kaggle datasets, or live Atlas clusters with deterministic AST safety.
          </p>

          <div className="hero-reveal mt-9 flex flex-wrap items-center justify-center gap-3.5">
            <Link
              to={user ? "/workspace" : "/login?mode=register"}
              className="group inline-flex items-center gap-2 rounded-full bg-zinc-900 dark:bg-white text-white dark:text-black px-7 py-3 text-[14px] font-medium tracking-tight hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-all shadow-[0_12px_36px_-10px_rgba(0,0,0,0.28)] dark:shadow-[0_12px_36px_-10px_rgba(255,255,255,0.45)]"
            >
              <span>{user ? "Open Studio" : "Launch Studio"}</span>
              <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-0.5" />
            </Link>
            <Link
              to="/login"
              className="inline-flex items-center gap-2 rounded-full border border-black/12 dark:border-white/12 bg-white/75 dark:bg-white/[0.04] px-7 py-3 text-[14px] font-medium text-zinc-800 dark:text-zinc-200 hover:bg-white dark:hover:bg-white/[0.08] transition-all backdrop-blur-md"
            >
              <span>Sign in to workspace</span>
            </Link>
          </div>
        </div>

        {/* FLOATING INTERACTIVE PREVIEW DOCK */}
        <div className="hero-reveal hero-dock-float relative max-w-5xl mx-auto mt-16 sm:mt-20">
          <div
            ref={dockRef}
            onPointerMove={handleDockPointer}
            className="liquid-panel p-5 sm:p-7"
          >
            <span className="liquid-panel__rim" aria-hidden="true" />

            {/* Window Chrome */}
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-black/[0.08] dark:border-white/[0.08]">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-black/15 dark:bg-white/15" />
                <span className="h-2.5 w-2.5 rounded-full bg-black/15 dark:bg-white/15" />
                <span className="h-2.5 w-2.5 rounded-full bg-black/15 dark:bg-white/15" />
                <span className="ml-2 font-mono text-[12px] text-zinc-500">studio://zudio_sales · read-only</span>
              </div>

              {/* Language Switcher Pills */}
              <div className="flex items-center gap-1 rounded-full bg-black/[0.05] dark:bg-white/[0.04] p-1 border border-black/[0.07] dark:border-white/[0.07]">
                {PREVIEW_SAMPLES.map((s, i) => (
                  <button
                    key={s.code}
                    type="button"
                    onClick={() => setSampleIdx(i)}
                    className={`rounded-full px-3 py-1 text-[12px] font-medium transition-all cursor-pointer ${
                      i === sampleIdx
                        ? "bg-zinc-900 dark:bg-white text-white dark:text-black shadow-sm"
                        : "text-zinc-600 dark:text-zinc-400 hover:text-black dark:hover:text-white"
                    }`}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Prompt Line */}
            <div className="mt-5 rounded-2xl border border-black/[0.07] dark:border-white/[0.07] bg-white/80 dark:bg-black/40 px-4 py-3.5">
              <div className="flex items-center justify-between gap-2 text-[11px] uppercase tracking-[0.12em] text-zinc-500 mb-1.5">
                <span>Natural Language Query ({activeSample.label})</span>
                <span className="inline-flex items-center gap-1.5 text-emerald-600 dark:text-[#30d158] font-mono tabular-nums normal-case tracking-normal">
                  <ShieldCheck className="w-3.5 h-3.5" />
                  AST Verified · {activeSample.latency}
                </span>
              </div>
              <p
                dir={activeSample.dir || "ltr"}
                className="text-[15px] sm:text-[16px] text-zinc-900 dark:text-zinc-100 font-medium leading-relaxed"
              >
                {activeSample.question}
              </p>
              <p className="mt-1.5 text-[12px] text-zinc-500">
                Interpreted as: <span className="text-zinc-700 dark:text-zinc-300">{activeSample.interpretation}</span>
              </p>
            </div>

            {/* Split Code + Result Output */}
            <div className="mt-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 rounded-2xl border border-white/[0.07] bg-[#07080c]/90 p-4 flex flex-col">
                <div className="flex items-center justify-between mb-2.5">
                  <span className="text-[11px] font-mono uppercase tracking-[0.12em] text-zinc-500">
                    {showMql ? "MongoDB Aggregation Pipeline" : "Generated SQLite Query"}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowMql((v) => !v)}
                    className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 text-[11px] text-zinc-300 hover:text-white hover:border-white/20 transition-colors cursor-pointer"
                  >
                    {showMql ? "View SQL" : "Preview MQL"}
                  </button>
                </div>
                <pre className="text-[12.5px] leading-relaxed text-[#93c5fd] overflow-x-auto flex-1">
                  <code>{showMql ? activeSample.mql : activeSample.sql}</code>
                </pre>
              </div>

              <div className="lg:col-span-5 rounded-2xl border border-white/[0.07] bg-[#07080c]/90 p-4">
                <div className="flex items-center justify-between mb-2.5">
                  <span className="text-[11px] font-mono uppercase tracking-[0.12em] text-zinc-500">
                    Verified Result Set
                  </span>
                  <span className="text-[11px] font-mono text-zinc-400 tabular-nums">
                    {activeSample.rows.length} rows
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[12.5px]">
                    <thead>
                      <tr className="border-b border-white/[0.08] text-zinc-500">
                        {activeSample.columns.map((c) => (
                          <th key={c} className="pb-2 pr-3 font-medium font-mono">
                            {c}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.05] tabular-nums">
                      {activeSample.rows.map((r, rIdx) => (
                        <tr key={rIdx} className="text-zinc-200">
                          {r.map((cell, cIdx) => (
                            <td key={cIdx} className="py-2 pr-3">
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* BENCHMARKS STRIP */}
      <section id="benchmarks" className="relative py-16 px-5 border-y border-black/[0.07] dark:border-white/[0.07] bg-black/[0.02] dark:bg-white/[0.015]">
        <div className="max-w-5xl mx-auto grid grid-cols-2 lg:grid-cols-4 gap-8">
          {[
            { value: "98.8%", label: "Execution accuracy on held-out test set" },
            { value: "98.1%", label: "Fine-tuned Qwen2.5-3B-QLoRA-v2 score" },
            { value: "5", label: "Languages + Romanized Manglish native" },
            { value: "0", label: "Write / DDL leaks past SQLGlot AST guard" },
          ].map((m) => (
            <div key={m.label} className="metric-item">
              <div className="text-3xl sm:text-4xl font-semibold tracking-[-0.03em] text-zinc-950 dark:text-white tabular-nums">
                {m.value}
              </div>
              <div className="mt-2 text-[13px] leading-snug text-zinc-600 dark:text-zinc-400">{m.label}</div>
            </div>
          ))}
        </div>
      </section>

      {/* ARCHITECTURAL BENTO GRID */}
      <section id="capabilities" className="relative py-24 sm:py-32 px-5">
        <div className="max-w-5xl mx-auto">
          <div className="max-w-2xl">
            <p className="text-[12px] font-mono uppercase tracking-[0.18em] text-[#0071e3] dark:text-[#5ac8fa]">
              Engineered for Precision
            </p>
            <h2 className="mt-3 text-3xl sm:text-5xl font-semibold tracking-[-0.035em] leading-[1.08] text-zinc-950 dark:text-white">
              Every layer built for real data teams.
            </h2>
            <p className="mt-4 text-[16px] text-zinc-600 dark:text-zinc-400 leading-relaxed">
              No brittle regex hacks. Retrieval grounding, schema-aware synthesis, AST validation, and multi-dialect execution work as one system.
            </p>
          </div>

          <div className="mt-14 grid grid-cols-1 md:grid-cols-6 gap-4">
            {/* Bento 1: Multilingual Native Script Grounding */}
            <div className="bento-reveal bento-card md:col-span-4 p-7 flex flex-col justify-between min-h-[290px]">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 mb-8">
                {[
                  { tag: "Malayalam", src: "ഏറ്റവും കുറവ്", dst: "ORDER BY ... ASC LIMIT 1" },
                  { tag: "Hindi", src: "उत्तर प्रदेश", dst: "WHERE state = 'UP'" },
                  { tag: "Arabic", src: "الأكثر ربحاً", dst: "SUM(sales_profit) DESC" },
                ].map((item) => (
                  <div
                    key={item.tag}
                    className="rounded-xl border border-black/[0.07] dark:border-white/[0.07] bg-black/[0.025] dark:bg-white/[0.025] p-3.5"
                  >
                    <div className="text-[11px] font-mono uppercase tracking-wider text-zinc-500">
                      {item.tag}
                    </div>
                    <div className="mt-1.5 text-[15px] font-medium text-zinc-900 dark:text-white">{item.src}</div>
                    <div className="mt-2 font-mono text-[11px] text-[#0071e3] dark:text-[#5ac8fa] truncate">{item.dst}</div>
                  </div>
                ))}
              </div>
              <div>
                <div className="inline-flex items-center gap-2 text-zinc-900 dark:text-zinc-200 font-medium text-[17px]">
                  <Globe2 className="w-4.5 h-4.5 text-[#0071e3] dark:text-[#5ac8fa]" />
                  <span>Native 5-Language &amp; Manglish Grounding</span>
                </div>
                <p className="mt-2 text-[14px] text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  Multilingual-E5 retrieval pairs with schema value normalization so Devanagari, Arabic, Malayalam, and code-mixed Manglish resolve to exact database values.
                </p>
              </div>
            </div>

            {/* Bento 2: Fail-Fast AST Guard */}
            <div className="bento-reveal bento-card md:col-span-2 p-7 flex flex-col justify-between min-h-[290px]">
              <div className="flex items-center justify-center gap-3 py-6">
                {["Parse", "AST", "Guard"].map((stage, idx) => {
                  const active = idx <= shieldStep;
                  return (
                    <div
                      key={stage}
                      className={`flex flex-col items-center gap-2 transition-all duration-300 ${
                        active ? "opacity-100 scale-105" : "opacity-35 scale-95"
                      }`}
                    >
                      <div
                        className={`w-12 h-12 rounded-2xl flex items-center justify-center border ${
                          active
                            ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-[#30d158]"
                            : "border-black/10 dark:border-white/10 bg-black/[0.03] dark:bg-white/[0.03] text-zinc-500"
                        }`}
                      >
                        <Lock className="w-5 h-5" />
                      </div>
                      <span className="text-[11px] font-mono text-zinc-500 dark:text-zinc-400">{stage}</span>
                    </div>
                  );
                })}
              </div>
              <div>
                <div className="inline-flex items-center gap-2 text-zinc-900 dark:text-zinc-200 font-medium text-[17px]">
                  <ShieldCheck className="w-4.5 h-4.5 text-emerald-600 dark:text-[#30d158]" />
                  <span>Fail-Fast AST Guard</span>
                </div>
                <p className="mt-2 text-[14px] text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  Blocks DROP, DELETE, UPDATE, ATTACH, and stacked statements instantaneously—never retried, never executed.
                </p>
              </div>
            </div>

            {/* Bento 3: Universal Document & Table Ingestion */}
            <div className="bento-reveal bento-card md:col-span-2 p-7 flex flex-col justify-between min-h-[290px]">
              <div className="space-y-2.5 py-2">
                {[
                  { name: "MongoDB JSON / JSONL", note: "Unwraps $oid · $date · $numberDecimal" },
                  { name: "Kaggle CSV & Excel", note: "Auto-DDL · date & numeric ranges" },
                  { name: "Live MongoDB Atlas M0", note: "pymongo + pymongosql MQL bridge" },
                ].map((src) => (
                  <div
                    key={src.name}
                    className="flex items-center justify-between rounded-xl border border-black/[0.07] dark:border-white/[0.07] bg-black/[0.025] dark:bg-white/[0.025] px-3.5 py-2.5"
                  >
                    <div>
                      <div className="text-[13px] font-medium text-zinc-900 dark:text-zinc-100">{src.name}</div>
                      <div className="text-[11px] text-zinc-500">{src.note}</div>
                    </div>
                    <Check className="w-4 h-4 text-emerald-600 dark:text-[#30d158] shrink-0" />
                  </div>
                ))}
              </div>
              <div className="mt-6">
                <div className="inline-flex items-center gap-2 text-zinc-900 dark:text-zinc-200 font-medium text-[17px]">
                  <FileJson className="w-4.5 h-4.5 text-[#0071e3] dark:text-[#5ac8fa]" />
                  <span>Zero-Retraining Universal Data</span>
                </div>
                <p className="mt-2 text-[14px] text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  Drop any downloaded MongoDB export, Kaggle JSONL, CSV, or spreadsheet and start querying in seconds.
                </p>
              </div>
            </div>

            {/* Bento 4: Interactive 7-Dialect Transpiler */}
            <div className="bento-reveal bento-card md:col-span-4 p-7 flex flex-col justify-between min-h-[290px]">
              <div>
                <div className="flex flex-wrap items-center gap-1.5 mb-3">
                  {Object.keys(DIALECT_EXAMPLES).map((d) => (
                    <button
                      key={d}
                      type="button"
                      onClick={() => setDialectTab(d)}
                      className={`rounded-full px-3 py-1 text-[11.5px] font-mono transition-all cursor-pointer ${
                        dialectTab === d
                          ? "bg-zinc-900 dark:bg-white text-white dark:text-black font-medium"
                          : "border border-black/10 dark:border-white/10 bg-black/[0.03] dark:bg-white/[0.03] text-zinc-600 dark:text-zinc-400 hover:text-black dark:hover:text-white"
                      }`}
                    >
                      {d}
                    </button>
                  ))}
                </div>
                <pre className="rounded-xl border border-black/10 dark:border-white/[0.07] bg-[#0e1017] p-4 text-[12px] leading-relaxed text-[#93c5fd] overflow-x-auto">
                  <code>{DIALECT_EXAMPLES[dialectTab]}</code>
                </pre>
              </div>
              <div className="mt-6">
                <div className="inline-flex items-center gap-2 text-zinc-900 dark:text-zinc-200 font-medium text-[17px]">
                  <Terminal className="w-4.5 h-4.5 text-[#0071e3] dark:text-[#5ac8fa]" />
                  <span>Instant 7-Dialect &amp; MQL Transpilation</span>
                </div>
                <p className="mt-2 text-[14px] text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  Write once in natural language and export verified SQLite, PostgreSQL, MySQL, Snowflake, T-SQL, DuckDB, or MongoDB Aggregation Pipelines.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ARCHITECTURE PIPELINE */}
      <section id="architecture" className="relative py-24 px-5 border-t border-black/[0.07] dark:border-white/[0.07]">
        <div className="max-w-5xl mx-auto">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
            <div>
              <p className="text-[12px] font-mono uppercase tracking-[0.18em] text-zinc-500">
                Execution Architecture
              </p>
              <h2 className="mt-3 text-3xl sm:text-4xl font-semibold tracking-[-0.035em] text-zinc-950 dark:text-white">
                Four deterministic stages. Zero guesswork.
              </h2>
            </div>
            <div className="inline-flex items-center gap-2 text-[13px] text-zinc-600 dark:text-zinc-400">
              <Zap className="w-4 h-4 text-[#0071e3] dark:text-[#5ac8fa]" />
              <span>1-retry self-correction on syntax errors</span>
            </div>
          </div>

          <div className="mt-12 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {PIPELINE_STEPS.map((item) => (
              <div key={item.step} className="pipe-step bento-card p-6">
                <span className="font-mono text-[12px] text-[#0071e3] dark:text-[#5ac8fa]">{item.step}</span>
                <h3 className="mt-3 text-[16px] font-semibold tracking-tight text-zinc-950 dark:text-white">
                  {item.title}
                </h3>
                <p className="mt-2 text-[13.5px] leading-relaxed text-zinc-600 dark:text-zinc-400">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* FINAL EDITORIAL CTA */}
      <section className="relative py-24 sm:py-32 px-5">
        <div className="max-w-4xl mx-auto">
          <div className="glass-surface rounded-[28px] p-10 sm:p-14 text-center relative overflow-hidden">
            <div
              className="pointer-events-none absolute -top-24 left-1/2 -translate-x-1/2 w-[500px] h-[220px] opacity-30 blur-[90px]"
              style={{
                background: "radial-gradient(circle, rgba(90,200,250,0.45), transparent 70%)",
              }}
              aria-hidden="true"
            />
            <Database className="w-8 h-8 text-zinc-500 dark:text-zinc-300 mx-auto mb-5" />
            <h2 className="text-3xl sm:text-5xl font-semibold tracking-[-0.035em] text-zinc-950 dark:text-white">
              Ready to talk to your data?
            </h2>
            <p className="mt-4 max-w-xl mx-auto text-[15px] sm:text-[16px] text-zinc-600 dark:text-zinc-400">
              Sign in for persistent sessions or jump directly into the studio as a guest to query Zudio DB, upload JSON/CSV datasets, or connect MongoDB.
            </p>
            <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
              <Link
                to={user ? "/workspace" : "/login"}
                className="inline-flex items-center gap-2 rounded-full bg-zinc-900 dark:bg-white text-white dark:text-black px-7 py-3 text-[14px] font-medium hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-colors"
              >
                <span>{user ? "Enter Studio" : "Sign in & Launch"}</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* MINIMAL FOOTER */}
      <footer className="border-t border-black/[0.07] dark:border-white/[0.07] py-10 px-5">
        <div className="max-w-5xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4 text-[13px] text-zinc-500">
          <div className="flex items-center gap-2.5 text-zinc-800 dark:text-zinc-300 font-medium">
            <BrandMark className="w-5 h-5" />
            <span>LexiconSQL</span>
          </div>
          <p>Multilingual Text-to-SQL &amp; MQL Engine · Read-Only SQLGlot Verified</p>
        </div>
      </footer>
    </div>
  );
}
