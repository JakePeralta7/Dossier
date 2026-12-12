import {
  Badge,
  Breadcrumbs,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  ErrorState,
  Loading,
  PageLayout,
  StatCard,
} from "@ui";
import { Activity, Clapperboard, ListChecks, Users } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { operatorMessage } from "../api/errors";
import { formatDuration, jobKindLabel } from "../api/format";
import type { Episode, Job, Page, Ready, Show } from "../api/types";

const CHECK_SUBJECTS: ReadonlyArray<readonly [keyof Ready["checks"], string]> = [
  ["database", "database"],
  ["valkey", "job queue"],
];

/**
 * A plain sentence naming what is degraded from a `/readyz` payload, or
 * null when everything is healthy (no status line is shown then).
 */
function degradedSentence(ready: Ready): string | null {
  if (!ready.checks) return "Service status unavailable.";
  const problems = CHECK_SUBJECTS.filter(([key]) => ready.checks[key] !== "ok").map(
    ([key, subject]) =>
      ready.checks[key] === "not_configured"
        ? `${subject} is not configured`
        : `${subject} is unavailable`,
  );
  if (problems.length === 0) {
    return ready.status === "ok" ? null : "Some services are unavailable.";
  }
  return `${problems
    .map((problem, index) => (index === 0 ? `The ${problem}` : `the ${problem}`))
    .join(" and ")}.`;
}

interface DashboardData {
  shows: Page<Show>;
  episodes: Episode[];
  episodeTotal: number;
  peopleTotal: number;
  jobs: Page<Job>;
}

export function DashboardPage() {
  const [data, setData] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [ready, setReady] = useState<Ready | null>(null);
  const [readyUnavailable, setReadyUnavailable] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const shows = await api.listShows(100);
      const perShow = await Promise.all(
        shows.items.map(async (show) => ({
          show,
          episodes: await api.listEpisodes(show.id, 5),
          people: await api.listPeople(show.id, "", 1),
        })),
      );
      const episodes = perShow
        .flatMap((entry) => entry.episodes.items)
        .sort((a, b) => b.created_at.localeCompare(a.created_at))
        .slice(0, 6);
      const episodeTotal = perShow.reduce((sum, entry) => sum + entry.episodes.total, 0);
      const peopleTotal = perShow.reduce((sum, entry) => sum + entry.people.total, 0);
      const jobs = await api.listJobs({ status: "running", limit: 6 });
      setData({ shows, episodes, episodeTotal, peopleTotal, jobs });
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  // Health is a single best-effort fetch on load, independent of the
  // dashboard data: its failure only degrades the status line.
  useEffect(() => {
    let alive = true;
    api
      .readyz()
      .then((result) => {
        if (alive) setReady(result);
      })
      .catch(() => {
        if (alive) setReadyUnavailable(true);
      });
    return () => {
      alive = false;
    };
  }, []);

  if (loading) {
    return (
      <PageLayout
        title="Dashboard"
        breadcrumbs={<Breadcrumbs items={[{ label: "Dashboard" }]} />}
      >
        <Loading label="Loading dashboard…" />
      </PageLayout>
    );
  }

  if (error || !data) {
    return (
      <PageLayout
        title="Dashboard"
        breadcrumbs={<Breadcrumbs items={[{ label: "Dashboard" }]} />}
      >
        <ErrorState error={error} onRetry={() => void load()} />
      </PageLayout>
    );
  }

  const showsById = new Map(data.shows.items.map((show) => [show.id, show.name]));
  const healthText = ready
    ? degradedSentence(ready)
    : readyUnavailable
      ? "Service status unavailable."
      : null;

  return (
    <PageLayout
      title="Dashboard"
      icon={<Activity className="text-fg-muted" size={22} />}
      breadcrumbs={<Breadcrumbs items={[{ label: "Dashboard" }]} />}
    >
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Shows"
          value={String(data.shows.total)}
          icon={<Clapperboard size={18} />}
          to="/shows"
        />
        <StatCard
          label="Episodes"
          value={String(data.episodeTotal)}
          icon={<Activity size={18} />}
          to="/shows"
        />
        <StatCard
          label="Running jobs"
          value={String(data.jobs.total)}
          icon={<ListChecks size={18} />}
          to="/jobs"
        />
        <StatCard
          label="People"
          value={String(data.peopleTotal)}
          icon={<Users size={18} />}
          to="/shows"
        />
      </div>

      {healthText ? (
        <p role="status" className="mt-3 text-xs text-fg-muted">
          {healthText}
        </p>
      ) : null}

      <div className="mt-6 grid gap-4 lg:grid-cols-2">
        <Card variant="bordered" padding="none">
          <CardHeader title="Recent episodes" />
          <CardBody>
            {data.episodes.length === 0 ? (
              <EmptyState
                title="No episodes yet"
                description="Create a show, then upload a camera/microphone bundle."
              />
            ) : (
              <ul className="divide-y divide-border">
                {data.episodes.map((episode) => (
                  <li key={episode.id}>
                    <Link
                      to={`/episodes/${episode.id}`}
                      className="flex items-center justify-between gap-3 py-3 first:pt-0 last:pb-0 hover:text-accent-500"
                    >
                      <span className="min-w-0">
                        <span className="block truncate font-medium text-fg">
                          {episode.title || "Untitled episode"}
                        </span>
                        <span className="block truncate text-xs text-fg-muted">
                          {showsById.get(episode.show_id) ?? "Unknown show"}
                          {episode.duration_s ? ` · ${formatDuration(episode.duration_s)}` : ""}
                        </span>
                      </span>
                      <Badge variant={episode.status === "ready" ? "success" : "neutral"}>
                        {episode.status}
                      </Badge>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none">
          <CardHeader title="Running jobs" />
          <CardBody>
            {data.jobs.items.length === 0 ? (
              <EmptyState title="No jobs running" />
            ) : (
              <ul className="space-y-3">
                {data.jobs.items.map((job) => (
                  <li key={job.id}>
                    <div className="flex items-center justify-between gap-3">
                      <span className="truncate font-medium text-fg">{jobKindLabel(job.kind)}</span>
                      <span className="text-xs text-fg-muted">
                        {Math.round(job.progress * 100)}%
                      </span>
                    </div>
                    <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-bg-muted">
                      <div
                        className="h-full rounded-full bg-accent-500"
                        style={{ width: `${Math.max(2, job.progress * 100)}%` }}
                      />
                    </div>
                    {job.status === "failed" && job.message ? (
                      <p className="mt-1 truncate text-xs text-fg-muted">
                        {operatorMessage(job.message)}
                      </p>
                    ) : null}
                  </li>
                ))}
              </ul>
            )}
          </CardBody>
        </Card>
      </div>
    </PageLayout>
  );
}
