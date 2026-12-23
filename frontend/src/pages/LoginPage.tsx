import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type FormEvent,
  type PointerEvent,
} from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import gsap from "gsap";
import { ArrowLeft, ArrowRight, Eye, EyeOff, Lock, Mail, User } from "lucide-react";
import { useAuth } from "@/context/AuthContext";
import { BrandMark } from "@/components/Navbar";
import { ThemeToggle } from "@/components/ThemeToggle";

type AuthMode = "login" | "register";

const BEZEL = 20;

function lensMap(w: number, h: number) {
  const r = 28;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}"><defs><linearGradient id="x" x1="0" x2="1"><stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#000"/></linearGradient><linearGradient id="y" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#00f"/><stop offset="1" stop-color="#000"/></linearGradient><filter id="b"><feGaussianBlur stdDeviation="${BEZEL / 2.4}"/></filter></defs><rect width="${w}" height="${h}" fill="#000"/><rect width="${w}" height="${h}" rx="${r}" fill="url(#x)"/><rect width="${w}" height="${h}" rx="${r}" fill="url(#y)" style="mix-blend-mode:difference"/><rect x="${BEZEL}" y="${BEZEL}" width="${w - BEZEL * 2}" height="${h - BEZEL * 2}" rx="${r - 8}" fill="#808080" filter="url(#b)"/></svg>`;
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

function RollText({ text }: { text: string }) {
  return (
    <span key={text} className="roll-label" aria-hidden="true">
      {text.split("").map((ch, idx) => (
        <span key={idx} style={{ "--i": idx } as CSSProperties}>
          {ch === " " ? "\u00A0" : ch}
        </span>
      ))}
    </span>
  );
}

export function LoginPage() {
  const [searchParams] = useSearchParams();
  const initialMode: AuthMode = searchParams.get("mode") === "register" ? "register" : "login";

  const uid = useId().replace(/:/g, "");
  const navigate = useNavigate();
  const { user, login, register, continueAsGuest } = useAuth();

  const stageRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const dropRef = useRef<HTMLSpanElement>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const spring = useRef({ x: 0, w: 0, vx: 0, tx: 0, tw: 0, raf: 0 });

  const [mode, setMode] = useState<AuthMode>(initialMode);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [phase, setPhase] = useState<"idle" | "busy" | "done">("idle");
  const [guestBusy, setGuestBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [squish, setSquish] = useState(0);
  const [box, setBox] = useState({ w: 0, h: 0 });
  const [refract, setRefract] = useState(false);

  useEffect(() => {
    if (user && phase === "idle") {
      navigate("/workspace", { replace: true });
    }
  }, [user, phase, navigate]);

  useEffect(() => {
    const chromium = /Chrome\//.test(navigator.userAgent) && !/Edg\/|OPR\//.test(navigator.userAgent);
    setRefract(chromium && CSS.supports("backdrop-filter", "url(#x) blur(1px)"));
  }, []);

  useLayoutEffect(() => {
    const el = panelRef.current;
    if (!el) return;
    const read = () => setBox({ w: el.offsetWidth, h: el.offsetHeight });
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // GSAP stage entrance & ambient orb drift
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;

    const ctx = gsap.context(() => {
      gsap.from(".login-card-enter", {
        y: 26,
        opacity: 0,
        scale: 0.97,
        duration: 0.8,
        ease: "power3.out",
        clearProps: "transform",
      });
      gsap.to(".login-orb-a", {
        x: 42,
        y: -30,
        duration: 8.5,
        repeat: -1,
        yoyo: true,
        ease: "sine.inOut",
      });
      gsap.to(".login-orb-b", {
        x: -36,
        y: 34,
        duration: 10.5,
        repeat: -1,
        yoyo: true,
        ease: "sine.inOut",
      });
    }, el);
    return () => ctx.revert();
  }, []);

  // Spring-animated liquid drop under active tab (adapted from 21st.dev #43555)
  const paintDrop = () => {
    const s = spring.current;
    const el = dropRef.current;
    if (!el) return;
    const v = Math.abs(s.vx);
    el.style.width = `${s.w}px`;
    el.style.transform = `translateX(${s.x}px) scale(${(1 + Math.min(0.2, v / 2600)).toFixed(3)}, ${(1 - Math.min(0.1, v / 4200)).toFixed(3)})`;
  };

  const aimDrop = (idx: number, instant = false) => {
    const btn = tabRefs.current[idx];
    const s = spring.current;
    if (!btn) return;
    s.tx = btn.offsetLeft;
    s.tw = btn.offsetWidth;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (instant || reduced) {
      s.x = s.tx;
      s.w = s.tw;
      s.vx = 0;
      paintDrop();
      return;
    }
    if (s.raf) return;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.032, (now - last) / 1000);
      last = now;
      s.vx += (-(s.x - s.tx) * 480 - s.vx * 28) * dt;
      s.x += s.vx * dt;
      s.w += (s.tw - s.w) * Math.min(1, dt * 14);
      paintDrop();
      if (Math.abs(s.x - s.tx) < 0.2 && Math.abs(s.vx) < 2) {
        s.x = s.tx;
        s.w = s.tw;
        s.vx = 0;
        paintDrop();
        s.raf = 0;
        return;
      }
      s.raf = requestAnimationFrame(tick);
    };
    s.raf = requestAnimationFrame(tick);
  };

  useLayoutEffect(() => {
    const t = trackRef.current;
    if (!t) return;
    const measure = () => aimDrop(mode === "login" ? 0 : 1, true);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(t);
    return () => ro.disconnect();
  }, [phase]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    return () => {
      cancelAnimationFrame(spring.current.raf);
      spring.current.raf = 0;
    };
  }, []);

  const switchMode = (next: AuthMode) => {
    setMode(next);
    setError(null);
    aimDrop(next === "login" ? 0 : 1);
  };

  const handlePointer = (e: PointerEvent<HTMLDivElement>) => {
    const el = panelRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${(((e.clientX - r.left) / r.width) * 100).toFixed(1)}%`);
    el.style.setProperty("--my", `${(((e.clientY - r.top) / r.height) * 100).toFixed(1)}%`);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);

    if (mode === "register" && name.trim().length < 2) {
      setError("Please enter your name (at least 2 characters).");
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError("Please enter a valid email address.");
      return;
    }
    if (password.length < 6) {
      setError("Password must be at least 6 characters.");
      return;
    }

    setPhase("busy");
    try {
      if (mode === "login") {
        await login(email.trim(), password);
      } else {
        await register(name.trim(), email.trim(), password);
      }
      setSquish((s) => s + 1);
      setPhase("done");
      window.setTimeout(() => {
        navigate("/workspace", { replace: true });
      }, 650);
    } catch (err) {
      setPhase("idle");
      setError(err instanceof Error ? err.message : "Authentication failed.");
    }
  };

  const handleGuest = async () => {
    setError(null);
    setGuestBusy(true);
    try {
      await continueAsGuest();
      setSquish((s) => s + 1);
      navigate("/workspace", { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start guest session.");
    } finally {
      setGuestBusy(false);
    }
  };

  const lensActive = refract && box.w > 0;
  const ctaText =
    phase === "busy"
      ? mode === "login"
        ? "Signing in..."
        : "Creating workspace..."
      : mode === "login"
        ? "Sign in"
        : "Create account";

  return (
    <div
      ref={stageRef}
      className="relative min-h-screen bg-[#f5f5f7] dark:bg-[#050507] text-[#1d1d1f] dark:text-[#f5f5f7] flex flex-col items-center justify-center px-4 py-12 overflow-hidden"
    >
      {/* Ambient Light Field */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden" aria-hidden="true">
        <div
          className="login-orb-a absolute top-[14%] left-[22%] h-[420px] w-[420px] rounded-full opacity-35 blur-[130px]"
          style={{
            background: "radial-gradient(circle, rgba(90,200,250,0.42), rgba(10,132,255,0.12) 55%, transparent 75%)",
          }}
        />
        <div
          className="login-orb-b absolute bottom-[10%] right-[18%] h-[440px] w-[440px] rounded-full opacity-25 blur-[140px]"
          style={{
            background: "radial-gradient(circle, rgba(255,255,255,0.28), rgba(148,163,184,0.08) 55%, transparent 75%)",
          }}
        />
        <div className="architectural-grid absolute inset-0" />
      </div>

      {/* Top Return & Theme Pills */}
      <div className="fixed top-5 left-5 right-5 z-30 flex items-center justify-between pointer-events-none">
        <Link
          to="/"
          className="glass-pill pointer-events-auto inline-flex items-center gap-2 rounded-full px-4 py-2 text-[13px] text-zinc-700 dark:text-zinc-300 hover:text-black dark:hover:text-white transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span>LexiconSQL</span>
        </Link>
        <ThemeToggle className="glass-pill pointer-events-auto w-9 h-9" />
      </div>

      {/* Liquid Glass Floating Card */}
      <div
        ref={panelRef}
        onPointerMove={handlePointer}
        data-squish={squish ? (squish % 2 ? "a" : "b") : undefined}
        className="login-card-enter liquid-panel w-full max-w-[420px] p-7 sm:p-9 z-10"
        style={
          lensActive
            ? ({
                backdropFilter: `url(#${uid}-lens) blur(14px) saturate(1.65) brightness(1.04)`,
              } as CSSProperties)
            : undefined
        }
      >
        {lensActive && (
          <svg width="0" height="0" className="absolute pointer-events-none" aria-hidden="true">
            <filter
              id={`${uid}-lens`}
              x="0"
              y="0"
              width={box.w}
              height={box.h}
              filterUnits="userSpaceOnUse"
              colorInterpolationFilters="sRGB"
            >
              <feImage href={lensMap(box.w, box.h)} x="0" y="0" width={box.w} height={box.h} result="map" />
              <feDisplacementMap in="SourceGraphic" in2="map" scale="-34" xChannelSelector="R" yChannelSelector="B" />
            </filter>
          </svg>
        )}
        <span className="liquid-panel__rim" aria-hidden="true" />

        {phase === "done" ? (
          <div className="py-8 text-center" role="status">
            <div className="mx-auto w-14 h-14 rounded-full border border-[#30d158]/40 bg-[#30d158]/15 flex items-center justify-center mb-5">
              <svg viewBox="0 0 24 24" className="w-6 h-6 stroke-[#30d158]" fill="none" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M5 12.5l4.5 4.5L19 7.5" />
              </svg>
            </div>
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-white">Welcome to LexiconSQL</h1>
            <p className="mt-2 text-[14px] text-zinc-600 dark:text-zinc-400">
              Signed in as <span className="text-zinc-900 dark:text-zinc-200">{email}</span>. Opening your studio…
            </p>
          </div>
        ) : (
          <>
            <div className="flex items-center gap-2.5 text-[13px] font-medium text-zinc-700 dark:text-zinc-300">
              <BrandMark className="w-6 h-6" />
              <span>LexiconSQL</span>
            </div>

            <h1 className="mt-5 text-[28px] font-semibold tracking-[-0.03em] text-zinc-900 dark:text-white">
              {mode === "login" ? "Sign in" : "Create account"}
            </h1>
            <p className="mt-1 text-[14px] text-zinc-600 dark:text-zinc-400">
              {mode === "login"
                ? "Pick up your multilingual data studio where you left off."
                : "Start querying SQL, JSON, and MongoDB in 5 languages."}
            </p>

            {/* Spring Segmented Mode Toggle */}
            <div
              ref={trackRef}
              role="radiogroup"
              aria-label="Authentication mode"
              className="relative mt-6 grid grid-cols-2 rounded-full bg-black/[0.05] dark:bg-white/[0.05] border border-black/[0.08] dark:border-white/[0.09] p-1"
            >
              <span ref={dropRef} className="glass-toggle-drop" aria-hidden="true" />
              {(["login", "register"] as const).map((m, i) => (
                <button
                  key={m}
                  ref={(el) => {
                    tabRefs.current[i] = el;
                  }}
                  type="button"
                  role="radio"
                  aria-checked={mode === m}
                  onClick={() => switchMode(m)}
                  className={`relative z-10 rounded-full py-2 text-[13px] font-medium transition-colors cursor-pointer ${
                    mode === m ? "text-zinc-950 dark:text-white" : "text-zinc-500 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-200"
                  }`}
                >
                  {m === "login" ? "Sign in" : "Create account"}
                </button>
              ))}
            </div>

            <form onSubmit={handleSubmit} className="mt-6 space-y-4" noValidate>
              {mode === "register" && (
                <div>
                  <label htmlFor={`${uid}-name`} className="block text-[12px] font-medium text-zinc-700 dark:text-zinc-300 mb-1.5">
                    Full name
                  </label>
                  <div className="relative">
                    <User className="w-4 h-4 text-zinc-400 dark:text-zinc-500 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      id={`${uid}-name`}
                      type="text"
                      autoComplete="name"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="Alex Rivera"
                      className="w-full rounded-xl border border-black/12 dark:border-white/10 bg-white/80 dark:bg-black/35 pl-10 pr-4 py-2.5 text-[14px] text-zinc-900 dark:text-white placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none focus:border-[#0071e3] dark:focus:border-[#5ac8fa]/60 transition-colors"
                    />
                  </div>
                </div>
              )}

              <div>
                <label htmlFor={`${uid}-email`} className="block text-[12px] font-medium text-zinc-700 dark:text-zinc-300 mb-1.5">
                  Email
                </label>
                <div className="relative">
                  <Mail className="w-4 h-4 text-zinc-400 dark:text-zinc-500 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    id={`${uid}-email`}
                    type="email"
                    autoComplete="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@company.com"
                    className="w-full rounded-xl border border-black/12 dark:border-white/10 bg-white/80 dark:bg-black/35 pl-10 pr-4 py-2.5 text-[14px] text-zinc-900 dark:text-white placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none focus:border-[#0071e3] dark:focus:border-[#5ac8fa]/60 transition-colors"
                  />
                </div>
              </div>

              <div>
                <label htmlFor={`${uid}-pw`} className="block text-[12px] font-medium text-zinc-700 dark:text-zinc-300 mb-1.5">
                  Password
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 text-zinc-400 dark:text-zinc-500 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    id={`${uid}-pw`}
                    type={showPw ? "text" : "password"}
                    autoComplete={mode === "login" ? "current-password" : "new-password"}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="••••••••"
                    className="w-full rounded-xl border border-black/12 dark:border-white/10 bg-white/80 dark:bg-black/35 pl-10 pr-10 py-2.5 text-[14px] text-zinc-900 dark:text-white placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none focus:border-[#0071e3] dark:focus:border-[#5ac8fa]/60 transition-colors"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPw((v) => !v)}
                    aria-label={showPw ? "Hide password" : "Show password"}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors cursor-pointer"
                  >
                    {showPw ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>

              {error && (
                <div
                  role="alert"
                  className="rounded-xl border border-red-500/35 bg-red-500/10 px-3.5 py-2.5 text-[13px] text-red-700 dark:text-[#fca5a5]"
                >
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={phase === "busy"}
                className="w-full rounded-full bg-zinc-900 dark:bg-white text-white dark:text-black py-3 text-[14px] font-semibold tracking-tight hover:bg-zinc-800 dark:hover:bg-zinc-200 disabled:opacity-60 transition-all cursor-pointer flex items-center justify-center gap-2 shadow-[0_12px_30px_-10px_rgba(0,0,0,0.3)] dark:shadow-[0_12px_30px_-10px_rgba(255,255,255,0.4)]"
              >
                <span className="sr-only">{ctaText}</span>
                <RollText text={ctaText} />
                {phase !== "busy" && <ArrowRight className="w-4 h-4" />}
              </button>
            </form>

            <div className="my-5 flex items-center gap-3 text-[11px] uppercase tracking-[0.14em] text-zinc-500">
              <span className="h-px flex-1 bg-black/[0.08] dark:bg-white/[0.08]" />
              <span>or</span>
              <span className="h-px flex-1 bg-black/[0.08] dark:bg-white/[0.08]" />
            </div>

            <button
              type="button"
              onClick={handleGuest}
              disabled={guestBusy}
              className="w-full rounded-full border border-black/12 dark:border-white/12 bg-black/[0.03] dark:bg-white/[0.04] py-2.5 text-[13.5px] font-medium text-zinc-800 dark:text-zinc-200 hover:bg-black/[0.06] dark:hover:bg-white/[0.08] disabled:opacity-60 transition-all cursor-pointer"
            >
              {guestBusy ? "Opening guest studio..." : "Continue as Guest"}
            </button>

            <p className="mt-5 text-center text-[12px] text-zinc-500">
              Protected by local salted PBKDF2 auth &amp; read-only SQLGlot isolation.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
