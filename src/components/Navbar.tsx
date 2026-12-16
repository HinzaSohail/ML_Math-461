interface NavbarProps {
  tourActive: boolean;
  onToggleTour: () => void;
  activeSection?: string;
}

const NAV_LINKS = [
  { id: 'curriculum', label: 'Curriculum' },
  { id: 'sandbox', label: 'Live Sandbox' },
  { id: 'simulations', label: 'Simulations' },
  { id: 'diagnostics', label: 'Diagnostics' },
  { id: 'assessment', label: 'Assessment' }
] as const;

export function Navbar({ tourActive, onToggleTour, activeSection }: NavbarProps) {
  return (
    <header className="sticky top-0 z-50 bg-[#F7F8FA]/95 dark:bg-[#0B0F17]/95 backdrop-blur-md border-b border-slate-200 dark:border-slate-800">
      <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
        <a
          href="#observatory"
          className="font-display text-lg font-bold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap shrink-0 hover:opacity-80 transition-opacity"
        >
          MATH 461 Atelier
        </a>

        <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600 dark:text-slate-300">
          {NAV_LINKS.map((link) => {
            const isCurrent = activeSection === link.id;
            return (
              <a
                key={link.id}
                href={`#${link.id}`}
                className={`relative py-1 transition-colors whitespace-nowrap shrink-0 ${
                  isCurrent
                    ? 'text-blue-700 dark:text-sky-400 font-semibold'
                    : 'hover:text-blue-700 dark:hover:text-sky-400'
                }`}
              >
                {link.label}
                <span
                  aria-hidden="true"
                  className={`absolute left-0 right-0 -bottom-0.5 h-[2px] rounded-full bg-blue-700 dark:bg-sky-400 transition-opacity duration-150 ${
                    isCurrent ? 'opacity-100' : 'opacity-0'
                  }`}
                />
              </a>
            );
          })}
        </nav>

        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onToggleTour}
            className="px-4 py-2 text-xs font-semibold rounded-lg bg-blue-700 text-white hover:bg-blue-800 dark:bg-sky-500 dark:text-slate-950 dark:hover:bg-sky-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {tourActive ? 'Close Viva Tour' : 'Guided Viva Tour'}
          </button>
        </div>
      </div>
    </header>
  );
}
