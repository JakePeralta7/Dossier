import { Navigate, Route, Routes } from 'react-router-dom';
import { AppShell } from './components/AppShell';
import { DashboardPage } from './pages/DashboardPage';
import { EpisodePage } from './pages/EpisodePage';
import { JobsPage } from './pages/JobsPage';
import { MappingPage } from './pages/MappingPage';
import { ModelsPage } from './pages/ModelsPage';
import { PeoplePage } from './pages/PeoplePage';
import { SettingsPage } from './pages/SettingsPage';
import { ShowPage } from './pages/ShowPage';
import { ShowsPage } from './pages/ShowsPage';

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<DashboardPage />} />
        <Route path="shows" element={<ShowsPage />} />
        <Route path="shows/:id" element={<ShowPage />} />
        <Route path="shows/:id/people" element={<PeoplePage />} />
        <Route path="episodes/:id" element={<EpisodePage />} />
        <Route path="episodes/:id/mapping" element={<MappingPage />} />
        <Route path="jobs" element={<JobsPage />} />
        <Route path="models" element={<ModelsPage />} />
        <Route path="settings" element={<SettingsPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
