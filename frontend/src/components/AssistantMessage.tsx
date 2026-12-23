import { memo, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  Download,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { BrandMark } from "@/components/Navbar";
import type { AskResponse } from "@/lib/api";

interface AssistantMessageProps {
  result?: AskResponse | null;
  fallbackText?: string;
  pending?: boolean;
  onRegenerate?: () => void;
  onFeedback?: (rating: 1 | -1) => void;
}

function fmtCell(val: string | number | boolean | null | undefined): string {
  if (val === null || val === undefined) return "NULL";
  if (typeof val === "number" && !Number.isInteger(val)) {
    return Number(val.toFixed(2)).toLocaleString();
  }
  if (typeof val === "number") {
    return val.toLocaleString();
  }
  return String(val);
}

function exportCsv(columns: string[], rows: (string | number | boolean | null)[][], name: string) {
  const esc = (v: unknown) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csv = [columns.map(esc).join(","), ...rows.map((r) => r.map(esc).join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${name}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

export const AssistantMessage = memo(function AssistantMessage({
  result,
  fallbackText,
  pending,
  onRegenerate,
  onFeedback,
}: AssistantMessageProps) {
  const [showCode, setShowCode] = useState(true);
  const [codeTab, setCodeTab] = useState<"sql" | "mql">("sql");
  const [expandedRows, setExpandedRows] = useState(false);
  const [copied, setCopied] = useState<"code" | "answer" | null>(null);
  const [fb, setFb] = useState<1 | -1 | null>(null);

  if (pending) {
    return (
      <div className="flex items-start gap-3.5 py-2">
        <div className="mt-0.5 shrink-0">
          <BrandMark className="w-7 h-7" />
        </div>
        <div className="flex-1 min-w-0 pt-1">
          <div className="inline-flex items-center gap-2.5 text-sm text-zinc-400">
            <span className="flex items-center gap-1">
              <span className="h-1.5 w-1.5 rounded-full bg-[#5ac8fa] animate-pulse" />
              <span className="h-1.5 w-1.5 rounded-full bg-[#5ac8fa] animate-pulse [animation-delay:180ms]" />
              <span className="h-1.5 w-1.5 rounded-full bg-[#5ac8fa] animate-pulse [animation-delay:360ms]" />
            </span>
            <span>Analyzing schema &amp; generating verified read-only SQL…</span>
          </div>
        </div>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="flex items-start gap-3.5 py-2">
        <div className="mt-0.5 shrink-0">
          <BrandMark className="w-7 h-7" />
        </div>
        <div className="flex-1 min-w-0 text-[15px] leading-relaxed text-zinc-800 dark:text-zinc-200 pt-0.5">
          {fallbackText || "No response recorded."}
        </div>
      </div>
    );
  }

  const isBlocked = Boolean(result.blocked || result.error?.startsWith("BLOCKED_BY_GUARD"));
  const hasMql = Boolean(result.mql_pipeline && result.mql_pipeline.length > 0);
  const totalRows = result.rows?.length || 0;
  const isSingleScalar =
    !result.error &&
    !result.message &&
    result.columns?.length === 1 &&
    totalRows === 1 &&
    result.rows[0][0] !== null;

  const visibleRows = expandedRows ? result.rows : (result.rows || []).slice(0, 10);

  const handleCopy = (text: string, which: "code" | "answer") => {
    navigator.clipboard.writeText(text).then(() => {
      setCopied(which);
      window.setTimeout(() => setCopied(null), 1500);
    });
  };

  const handleVote = (rating: 1 | -1) => {
    setFb(rating);
    onFeedback?.(rating);
  };

  const codeContent =
    codeTab === "mql" && hasMql ? JSON.stringify(result.mql_pipeline, null, 2) : result.sql || "";

  const plainSummary = isBlocked
    ? `Blocked by Read-Only AST Guard: ${result.error}`
    : result.error
      ? `Error: ${result.error}`
      : result.message
        ? result.message
        : isSingleScalar
          ? `${result.interpretation ? `${result.interpretation}: ` : ""}${fmtCell(result.rows[0][0])}`
          : `${result.interpretation || "Query completed"} (${totalRows} row${totalRows === 1 ? "" : "s"}).`;

  return (
    <div className="group flex items-start gap-3.5 py-2">
      <div className="mt-0.5 shrink-0">
        <BrandMark className="w-7 h-7" />
      </div>

      <div className="flex-1 min-w-0 space-y-3.5">
        {/* Natural-language lead response */}
        {isBlocked ? (
          <div
            role="alert"
            className="flex items-start gap-3 rounded-2xl border border-red-500/35 bg-red-500/10 px-4 py-3 text-sm text-red-700 dark:text-[#fca5a5]"
          >
            <ShieldAlert className="w-5 h-5 shrink-0 mt-0.5 text-red-600 dark:text-[#ff453a]" />
            <div>
              <p className="font-semibold text-red-900 dark:text-white">Blocked by Read-Only AST Guard</p>
              <p className="mt-1 text-red-800/80 dark:text-zinc-300 leading-relaxed">
                This query attempted a write, DDL, or stacked statement and was stopped before reaching your database.
              </p>
              <p className="mt-1.5 font-mono text-xs text-red-700 dark:text-[#fca5a5]">{result.error}</p>
            </div>
          </div>
        ) : result.error ? (
          <div
            role="alert"
            className="flex items-start gap-3 rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-700 dark:text-[#fca5a5]"
          >
            <AlertTriangle className="w-4.5 h-4.5 shrink-0 mt-0.5 text-red-600 dark:text-[#ff453a]" />
            <div>
              <p className="font-medium text-red-900 dark:text-white">I couldn&apos;t execute that query</p>
              <p className="mt-1 font-mono text-xs">{result.error}</p>
            </div>
          </div>
        ) : result.message ? (
          <div className="space-y-1.5">
            {result.interpretation && (
              <p className="text-[15px] leading-relaxed text-zinc-800 dark:text-zinc-200">{result.interpretation}.</p>
            )}
            <div className="flex items-start gap-2.5 rounded-2xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-sm text-amber-800 dark:text-[#fde68a]">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-[#ff9f0a]" />
              <span>{result.message}</span>
            </div>
          </div>
        ) : isSingleScalar ? (
          <div className="space-y-2.5">
            <p className="text-[15px] leading-relaxed text-zinc-800 dark:text-zinc-200">
              {result.interpretation
                ? `Here is the verified result for ${result.interpretation}:`
                : "Here is the verified result:"}
            </p>
            <div className="inline-flex flex-col rounded-2xl border border-black/10 dark:border-white/10 bg-white dark:bg-white/[0.04] px-5 py-3.5 shadow-xs">
              <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
                {result.columns[0]}
              </span>
              <span className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-zinc-950 dark:text-white tabular-nums">
                {fmtCell(result.rows[0][0])}
              </span>
            </div>
          </div>
        ) : (
          <p className="text-[15px] leading-relaxed text-zinc-700 dark:text-zinc-200">
            {result.interpretation ? (
              <>
                <span className="text-zinc-950 dark:text-white">{result.interpretation}</span>
                <span className="text-zinc-500 dark:text-zinc-400">
                  {" "}
                  — returned <span className="text-zinc-900 dark:text-zinc-200 tabular-nums">{totalRows}</span>{" "}
                  {totalRows === 1 ? "row" : "rows"} from{" "}
                  <code className="rounded bg-black/[0.06] dark:bg-white/[0.06] px-1.5 py-0.5 text-[12.5px] text-zinc-900 dark:text-zinc-200">
                    {result.table_name}
                  </code>
                  .
                </span>
              </>
            ) : (
              <>
                Returned <span className="text-zinc-950 dark:text-white tabular-nums">{totalRows}</span>{" "}
                {totalRows === 1 ? "row" : "rows"} from{" "}
                <code className="rounded bg-black/[0.06] dark:bg-white/[0.06] px-1.5 py-0.5 text-[12.5px] text-zinc-900 dark:text-zinc-200">
                  {result.table_name}
                </code>
                .
              </>
            )}
          </p>
        )}

        {/* Inline Data Table (when tabular rows exist) */}
        {!isSingleScalar && !result.error && result.columns?.length > 0 && totalRows > 0 && (
          <div className="rounded-2xl border border-black/10 dark:border-white/[0.09] bg-white dark:bg-[#0b0c10] overflow-hidden shadow-xs">
            <div className="overflow-x-auto max-h-[380px]">
              <table className="w-full text-left text-[13px] border-collapse">
                <thead className="sticky top-0 bg-zinc-100 dark:bg-[#12141b] z-10">
                  <tr className="border-b border-black/[0.08] dark:border-white/[0.08] text-zinc-600 dark:text-zinc-400">
                    {result.columns.map((c) => (
                      <th key={c} className="px-3.5 py-2.5 font-mono text-[11.5px] font-medium whitespace-nowrap">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-black/[0.06] dark:divide-white/[0.05] tabular-nums">
                  {visibleRows.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-black/[0.025] dark:hover:bg-white/[0.025] transition-colors">
                      {row.map((cell, cIdx) => (
                        <td
                          key={cIdx}
                          className={`px-3.5 py-2 whitespace-nowrap ${
                            cell === null ? "text-zinc-400 dark:text-zinc-600 font-mono text-xs" : "text-zinc-800 dark:text-zinc-200"
                          }`}
                        >
                          {fmtCell(cell)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="flex items-center justify-between gap-2 px-3.5 py-2 border-t border-black/[0.06] dark:border-white/[0.06] bg-zinc-50 dark:bg-white/[0.015] text-xs text-zinc-500 dark:text-zinc-400">
              <div className="flex items-center gap-2">
                <span className="font-mono tabular-nums">
                  {visibleRows.length} of {totalRows} rows
                </span>
                {totalRows > 10 && (
                  <button
                    type="button"
                    onClick={() => setExpandedRows((v) => !v)}
                    className="inline-flex items-center gap-1 text-[#0071e3] dark:text-[#5ac8fa] hover:underline cursor-pointer"
                  >
                    {expandedRows ? (
                      <>
                        <span>Show less</span>
                        <ChevronUp className="w-3.5 h-3.5" />
                      </>
                    ) : (
                      <>
                        <span>Show all {totalRows}</span>
                        <ChevronDown className="w-3.5 h-3.5" />
                      </>
                    )}
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => exportCsv(result.columns, result.rows, result.table_name || "query_result")}
                className="inline-flex items-center gap-1 text-zinc-700 dark:text-zinc-300 hover:text-black dark:hover:text-white transition-colors cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export CSV</span>
              </button>
            </div>
          </div>
        )}

        {/* ChatGPT-style Collapsible SQL / MQL Code Block */}
        {result.sql && (
          <div className="rounded-2xl border border-white/[0.08] bg-[#0a0b0f] overflow-hidden">
            <div className="flex items-center justify-between gap-2 px-3.5 py-2 bg-white/[0.03] border-b border-white/[0.06]">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowCode((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-mono text-zinc-300 hover:text-white cursor-pointer"
                >
                  <Code2 className="w-3.5 h-3.5 text-[#5ac8fa]" />
                  <span>{codeTab === "mql" ? "MONGODB MQL" : result.dialect.toUpperCase()}</span>
                  {showCode ? <ChevronUp className="w-3.5 h-3.5 text-zinc-500" /> : <ChevronDown className="w-3.5 h-3.5 text-zinc-500" />}
                </button>

                {hasMql && showCode && (
                  <div className="flex items-center rounded-full bg-black/40 border border-white/[0.08] p-0.5 text-[11px] font-mono">
                    <button
                      type="button"
                      onClick={() => setCodeTab("sql")}
                      className={`rounded-full px-2 py-0.5 cursor-pointer transition-colors ${
                        codeTab === "sql" ? "bg-white/15 text-white" : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      SQL
                    </button>
                    <button
                      type="button"
                      onClick={() => setCodeTab("mql")}
                      className={`rounded-full px-2 py-0.5 cursor-pointer transition-colors ${
                        codeTab === "mql" ? "bg-[#30d158]/20 text-[#86efac]" : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      MQL
                    </button>
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={() => handleCopy(codeContent, "code")}
                className="inline-flex items-center gap-1 text-xs text-zinc-400 hover:text-white transition-colors cursor-pointer"
              >
                {copied === "code" ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-[#30d158]" />
                    <span className="text-[#86efac]">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    <span>Copy code</span>
                  </>
                )}
              </button>
            </div>

            {showCode && (
              <pre
                className={`p-3.5 text-[12.5px] leading-relaxed overflow-x-auto max-h-64 ${
                  codeTab === "mql" ? "text-[#a7f3d0]" : "text-[#93c5fd]"
                }`}
              >
                <code>{codeContent}</code>
              </pre>
            )}
          </div>
        )}

        {/* ChatGPT-style Subtle Action Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-xs text-zinc-500">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => handleCopy(plainSummary, "answer")}
              title="Copy answer"
              aria-label="Copy answer"
              className="rounded-lg p-1.5 text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06] transition-colors cursor-pointer"
            >
              {copied === "answer" ? <Check className="w-3.5 h-3.5 text-[#30d158]" /> : <Copy className="w-3.5 h-3.5" />}
            </button>
            <button
              type="button"
              onClick={() => handleVote(1)}
              title="Good response"
              aria-label="Good response"
              className={`rounded-lg p-1.5 transition-colors cursor-pointer ${
                fb === 1 ? "text-[#30d158] bg-[#30d158]/10" : "text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06]"
              }`}
            >
              <ThumbsUp className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => handleVote(-1)}
              title="Needs fix"
              aria-label="Needs fix"
              className={`rounded-lg p-1.5 transition-colors cursor-pointer ${
                fb === -1 ? "text-[#ff453a] bg-[#ff453a]/10" : "text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06]"
              }`}
            >
              <ThumbsDown className="w-3.5 h-3.5" />
            </button>
            {onRegenerate && (
              <button
                type="button"
                onClick={onRegenerate}
                title="Regenerate"
                aria-label="Regenerate"
                className="rounded-lg p-1.5 text-zinc-500 hover:text-zinc-200 hover:bg-white/[0.06] transition-colors cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 font-mono text-[11px] text-zinc-500 tabular-nums">
            {!result.error && (
              <span className="inline-flex items-center gap-1 text-[#30d158]">
                <ShieldCheck className="w-3 h-3" />
                Verified
              </span>
            )}
            {result.retried && <span className="text-[#ff9f0a]">Self-corrected</span>}
            <span>{result.latency_ms} ms</span>
            <span className="hidden sm:inline">· {result.model}</span>
          </div>
        </div>
      </div>
    </div>
  );
});
