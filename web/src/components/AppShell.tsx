import {
  Boxes,
  Clapperboard,
  Cog,
  ExternalLink,
  LayoutDashboard,
  ListChecks,
  Moon,
  Sun,
  Users,
} from 'lucide-react';
import { Outlet } from 'react-router-dom';
import {
  AppLayout,
  Button,
  useTheme,
  type NavFooterLink,
  type NavItem,
  type PaletteItem,
} from '@ui';
import { Toaster } from '@ui/adapters/sonner';
import { useRouteChrome } from './useRouteChrome';

const items: NavItem[] = [
  { path: '/', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/shows', label: 'Shows', icon: Clapperboard },
  { path: '/jobs', label: 'Jobs', icon: ListChecks },
  { path: '/models', label: 'Models', icon: Boxes },
  { path: '/settings', label: 'Settings', icon: Cog },
];

const paletteItems: PaletteItem[] = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/shows', label: 'Shows', icon: Clapperboard, parentLabel: 'Shows' },
  { to: '/shows', label: 'People / roster', icon: Users, parentLabel: 'Shows' },
  { to: '/shows', label: 'Episodes', icon: Clapperboard, parentLabel: 'Shows' },
  { to: '/jobs', label: 'Job queue', icon: ListChecks, parentLabel: 'Jobs' },
  { to: '/models', label: 'Models and runs', icon: Boxes, parentLabel: 'Models' },
  { to: '/settings', label: 'Application settings', icon: Cog, parentLabel: 'Settings' },
];

const footerLinks: NavFooterLink[] = [
  {
    href: 'https://github.com/JakePeralta7/Dossier',
    label: 'GitHub',
    title: 'View Dossier on GitHub',
    icon: <ExternalLink size={16} />,
  },
];

function ThemeToggle() {
  const { isDark, toggleTheme } = useTheme();
  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={toggleTheme}
      aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
      title={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
    >
      {isDark ? <Sun size={18} /> : <Moon size={18} />}
    </Button>
  );
}

function BrandMark() {
  return (
    <div
      aria-hidden="true"
      className="grid h-8 w-8 place-items-center rounded-md bg-accent-500 text-sm font-bold text-accent-fg"
    >
      D
    </div>
  );
}

export function AppShell() {
  useRouteChrome();
  return (
    <AppLayout
      items={items}
      brand={<BrandMark />}
      title="Dossier"
      subtitle="Show roster workshop"
      storageKey="dossier:sidebar-collapsed"
      paletteItems={paletteItems}
      footerLinks={footerLinks}
      header={
        <div className="flex justify-end px-4 pt-3">
          <ThemeToggle />
        </div>
      }
      toaster={<Toaster position="bottom-right" richColors closeButton duration={4000} />}
    >
      <Outlet />
    </AppLayout>
  );
}
