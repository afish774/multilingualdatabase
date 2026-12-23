import { useEffect, useRef } from "react";
import { Link, useLocation } from "react-router-dom";
import gsap from "gsap";
import { ArrowRight } from "lucide-react";
import { useAuth } from "@/context/AuthContext";
import { ThemeToggle } from "@/components/ThemeToggle";

export function BrandMark({ className = "w-5 h-5" }: { className?: string }) {
  return (
    <svg viewBox="0 0 28 28" fill="none" className={className} aria-hidden="true">
      <rect x="2" y="2" width="24" height="24" rx="7" fill="url(#lx-bg)" stroke="rgba(255,255,255,0.22)" strokeWidth="1" />
      <path d="M9 9.5h10M9 14h6.5M9 18.5h10" stroke="#f5f5f7" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="18.75" cy="14" r="1.75" fill="#5ac8fa" />
      <defs>
        <linearGradient id="lx-bg" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
          <stop stopColor="#262934" />
          <stop offset="1" stopColor="#0d0e13" />
        </linearGradient>
      </defs>
    </svg>
  );
}

export function Navbar() {
  const navRef = useRef<HTMLElement>(null);
  const { user } = useAuth();
  const location = useLocation();
  const isLanding = location.pathname === "/";

  useEffect(() => {
    const el = navRef.current;
    if (!el) return;

    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!prefersReduced) {
      gsap.fromTo(
        el,
        { y: -18, opacity: 0 },
        { y: 0, opacity: 1, duration: 0.7, ease: "power3.out" },
      );
    }

    const onScroll = () => {
      if (prefersReduced) return;
      const compact = window.scrollY > 40;
      gsap.to(el, {
        scale: compact ? 0.97 : 1,
        y: compact ? -2 : 0,
        duration: 0.35,
        ease: "power2.out",
        overwrite: "auto",
      });
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header className="fixed top-4 left-0 right-0 z-50 flex justify-center px-4 pointer-events-none">
      <nav
        ref={navRef}
        aria-label="Primary navigation"
        className="glass-pill pointer-events-auto flex items-center gap-2 sm:gap-6 rounded-full px-5 py-2.5 max-w-4xl w-full sm:w-auto justify-between"
      >
        <Link to="/" className="flex items-center gap-2.5 text-sm font-semibold tracking-tight text-zinc-900 dark:text-white">
          <BrandMark className="w-6 h-6" />
          <span>LexiconSQL</span>
        </Link>

        {isLanding && (
          <div className="hidden md:flex items-center gap-6 text-sm text-zinc-600 dark:text-zinc-400">
            <a href="#capabilities" className="hover:text-black dark:hover:text-white transition-colors">
              Capabilities
            </a>
            <a href="#architecture" className="hover:text-black dark:hover:text-white transition-colors">
              Architecture
            </a>
            <a href="#benchmarks" className="hover:text-black dark:hover:text-white transition-colors">
              Benchmarks
            </a>
          </div>
        )}

        <div className="flex items-center gap-2">
          <ThemeToggle className="w-8 h-8" />
          {user ? (
            <Link
              to="/workspace"
              className="inline-flex items-center gap-1.5 rounded-full bg-zinc-900 dark:bg-white text-white dark:text-black px-4 py-1.5 text-sm font-medium hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-colors"
            >
              <span>Open Studio</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          ) : (
            <>
              <Link
                to="/login"
                className="rounded-full px-3.5 py-1.5 text-sm text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white transition-colors"
              >
                Sign in
              </Link>
              <Link
                to="/login?mode=register"
                className="inline-flex items-center gap-1.5 rounded-full bg-zinc-900 dark:bg-white text-white dark:text-black px-4 py-1.5 text-sm font-medium hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-colors"
              >
                <span>Get Started</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </>
          )}
        </div>
      </nav>
    </header>
  );
}
