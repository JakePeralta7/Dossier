import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { Model, TrainingRunCreate } from "../api/types";
import { EPISODE_ID, makeJob } from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { ModelsPage } from "./ModelsPage";

const MODEL_ID = "77777777-7777-4777-8777-777777777777";

function makeModel(overrides: Partial<Model> = {}): Model {
  return {
    id: MODEL_ID,
    kind: "voice",
    name: "voice-base",
    version: "1",
    path: "voice/v1",
    dim: 192,
    normalized: true,
    metrics: {},
    created_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

interface ModelsApiState {
  runs: Model[];
  posts: Array<Record<string, unknown>>;
  listCalls: number;
}

function serveModelsApi({
  runs = [],
  postErrorDetail,
}: {
  runs?: Model[];
  postErrorDetail?: string;
} = {}): ModelsApiState {
  const state: ModelsApiState = { runs: [...runs], posts: [], listCalls: 0 };

  server.use(
    http.get("/api/training/runs", ({ request }) => {
      state.listCalls += 1;
      const kindFilter = new URL(request.url).searchParams.get("kind");
      const items = kindFilter ? state.runs.filter((run) => run.kind === kindFilter) : state.runs;
      return HttpResponse.json({
        items,
        total: items.length,
        limit: 100,
        offset: 0,
      });
    }),
    http.post("/api/training/runs", async ({ request }) => {
      const body = (await request.json()) as Record<string, unknown>;
      state.posts.push(body);
      if (postErrorDetail) {
        return HttpResponse.json({ detail: postErrorDetail }, { status: 500 });
      }
      const input = body as unknown as TrainingRunCreate;
      const model = makeModel({
        kind: input.kind,
        name: input.name,
        version: input.version,
      });
      state.runs = [model, ...state.runs];
      return HttpResponse.json({ model, job: makeJob({ kind: "eval_run" }) }, { status: 201 });
    }),
  );
  return state;
}

async function openNewRunDialog(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getAllByRole("button", { name: "New run" })[0]!);
  return screen.findByRole("dialog");
}

describe("ModelsPage start-a-run dialog", () => {
  it("rejects bad JSON and non-object params before submitting", async () => {
    const user = userEvent.setup();
    const state = serveModelsApi();
    render(<ModelsPage />);
    const dialog = await openNewRunDialog(user);

    await user.type(within(dialog).getByLabelText("Name"), "voice-eval");
    await user.type(within(dialog).getByLabelText("Version"), "1");
    const params = within(dialog).getByLabelText(/Params/);

    fireEvent.change(params, { target: { value: "{not json" } });
    await user.click(within(dialog).getByRole("button", { name: "Start run" }));
    expect(await within(dialog).findByText("Params must be valid JSON.")).toBeInTheDocument();
    expect(state.posts).toHaveLength(0);

    fireEvent.change(params, { target: { value: "[]" } });
    await user.click(within(dialog).getByRole("button", { name: "Start run" }));
    expect(await within(dialog).findByText("Params must be a JSON object.")).toBeInTheDocument();
    expect(state.posts).toHaveLength(0);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("rejects a non-UUID episode ID before submitting and explains the eval alternatives", async () => {
    const user = userEvent.setup();
    const state = serveModelsApi();
    render(<ModelsPage />);
    const dialog = await openNewRunDialog(user);

    expect(within(dialog).getAllByText(/params\.dataset_dir/).length).toBeGreaterThan(0);
    expect(
      within(dialog).getByText(/Training is supported for voice and ASD only/),
    ).toBeInTheDocument();

    await user.type(within(dialog).getByLabelText("Name"), "voice-eval");
    await user.type(within(dialog).getByLabelText("Version"), "1");
    await user.type(within(dialog).getByLabelText("Episode ID"), "not-a-uuid");
    await user.click(within(dialog).getByRole("button", { name: "Start run" }));

    expect(await within(dialog).findByText(/Enter a valid episode UUID/)).toBeInTheDocument();
    expect(state.posts).toHaveLength(0);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("submits the payload, closes the dialog, announces the run and reloads the list", async () => {
    const user = userEvent.setup();
    const state = serveModelsApi();
    render(<ModelsPage />);

    expect((await screen.findAllByRole("button", { name: "New run" })).length).toBeGreaterThan(0);
    expect(screen.queryByText(/Start a run with New run above/)).not.toBeInTheDocument();
    expect(screen.queryByText(/started via the API/)).not.toBeInTheDocument();
    await waitFor(() => expect(state.listCalls).toBeGreaterThanOrEqual(1));

    const dialog = await openNewRunDialog(user);
    await user.selectOptions(within(dialog).getByLabelText("Kind"), "voice");
    await user.selectOptions(within(dialog).getByLabelText("Task"), "eval");
    await user.type(within(dialog).getByLabelText("Name"), " voice-eval ");
    await user.type(within(dialog).getByLabelText("Version"), " 2 ");
    await user.type(within(dialog).getByLabelText("Episode ID"), EPISODE_ID);
    fireEvent.change(within(dialog).getByLabelText(/Params/), {
      target: { value: '{"dataset_dir": "shows/s/ep1"}' },
    });

    await user.click(within(dialog).getByRole("button", { name: "Start run" }));

    expect((await screen.findAllByText("voice-eval")).length).toBeGreaterThan(0);
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(screen.getByText("Run started: voice-eval v2.")).toBeInTheDocument();
    expect(state.posts).toEqual([
      {
        kind: "voice",
        name: "voice-eval",
        version: "2",
        task: "eval",
        episode_id: EPISODE_ID,
        params: { dataset_dir: "shows/s/ep1" },
      },
    ]);
    expect(state.listCalls).toBeGreaterThanOrEqual(2);
  });

  it("omits an empty episode ID and defaults empty params to an empty object", async () => {
    const user = userEvent.setup();
    const state = serveModelsApi({ runs: [makeModel()] });
    render(<ModelsPage />);
    await screen.findAllByText("voice-base");

    const dialog = await openNewRunDialog(user);
    await user.selectOptions(within(dialog).getByLabelText("Kind"), "asd");
    await user.selectOptions(within(dialog).getByLabelText("Task"), "train");
    await user.type(within(dialog).getByLabelText("Name"), "asd-train");
    await user.type(within(dialog).getByLabelText("Version"), "3");

    await user.click(within(dialog).getByRole("button", { name: "Start run" }));

    expect((await screen.findAllByText("asd-train")).length).toBeGreaterThan(0);
    expect(state.posts).toHaveLength(1);
    expect(state.posts[0]).toEqual({
      kind: "asd",
      name: "asd-train",
      version: "3",
      task: "train",
      params: {},
    });
    expect(state.posts[0]).not.toHaveProperty("episode_id");
  });

  it("switches the kind filter to the created run kind so the new run is visible", async () => {
    const user = userEvent.setup();
    const state = serveModelsApi({ runs: [makeModel()] });
    render(<ModelsPage />);
    await screen.findAllByText("voice-base");

    // Active filter is voice; the dialog Kind is changed to asd before submit,
    // so a reload under the unchanged voice filter would hide the new run.
    await user.selectOptions(screen.getByLabelText("Kind"), "voice");
    expect(screen.getAllByText("voice-base").length).toBeGreaterThan(0);
    expect(screen.queryByText("asd-filtered")).not.toBeInTheDocument();

    const dialog = await openNewRunDialog(user);
    await user.selectOptions(within(dialog).getByLabelText("Kind"), "asd");
    await user.type(within(dialog).getByLabelText("Name"), "asd-filtered");
    await user.type(within(dialog).getByLabelText("Version"), "1");

    await user.click(within(dialog).getByRole("button", { name: "Start run" }));

    expect((await screen.findAllByText("asd-filtered")).length).toBeGreaterThan(0);
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect((screen.getByLabelText("Kind") as HTMLSelectElement).value).toBe("asd");
    expect(state.posts).toHaveLength(1);
    expect(state.posts[0]).toMatchObject({ kind: "asd", name: "asd-filtered" });
  });

  it("surfaces a server error inline in the dialog and keeps it open", async () => {
    const user = userEvent.setup();
    const state = serveModelsApi({
      postErrorDetail: "training is not supported for face",
    });
    render(<ModelsPage />);
    await screen.findByText("No model runs");

    const dialog = await openNewRunDialog(user);
    await user.selectOptions(within(dialog).getByLabelText("Kind"), "face");
    await user.selectOptions(within(dialog).getByLabelText("Task"), "train");
    await user.type(within(dialog).getByLabelText("Name"), "face-train");
    await user.type(within(dialog).getByLabelText("Version"), "1");

    await user.click(within(dialog).getByRole("button", { name: "Start run" }));

    expect(
      await within(dialog).findByText("training is not supported for face"),
    ).toBeInTheDocument();
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(state.posts).toHaveLength(1);
    expect(state.listCalls).toBe(1);
  });
});

describe("ModelsPage kind badge", () => {
  // Smoke only: representative badge is capitalised, raw kind never shown.
  it("shows a capitalised kind badge instead of the raw backend kind", async () => {
    serveModelsApi({
      runs: [makeModel({ id: "model-voice", kind: "voice", name: "voice-run" })],
    });
    render(<ModelsPage />);

    expect((await screen.findAllByText("voice-run")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Voice").length).toBeGreaterThan(0);
    expect(screen.queryByText("voice", { exact: true })).not.toBeInTheDocument();
  });
});

describe("ModelsPage expanded run row", () => {
  it("shows only the artifact path, not the id or the raw metrics", async () => {
    const user = userEvent.setup();
    serveModelsApi({
      runs: [makeModel({ metrics: { secret_metric: 123 } })],
    });
    render(<ModelsPage />);

    await screen.findAllByText("voice-base");
    await user.click(within(screen.getByRole("list")).getByRole("button", { name: /voice-base/ }));

    expect((await screen.findAllByText("Artifact models/voice/v1")).length).toBeGreaterThan(0);
    expect(screen.queryByText(new RegExp(MODEL_ID))).not.toBeInTheDocument();
    expect(screen.queryByText(/secret_metric/)).not.toBeInTheDocument();
    expect(screen.queryByText(/normalized/)).not.toBeInTheDocument();
  });
});

describe("ModelsPage responsive card", () => {
  it("renders a touch-target card toggle operable from the keyboard", async () => {
    const user = userEvent.setup();
    serveModelsApi({ runs: [makeModel()] });
    const { container } = render(<ModelsPage />);
    await screen.findAllByText("voice-base");

    const newRun = screen.getAllByRole("button", { name: "New run" })[0];
    expect(newRun).toBeDefined();
    expect(newRun?.className).toContain("touch-target");

    const toggle = within(screen.getByRole("list")).getByRole("button", {
      name: /voice-base/,
    });
    expect(toggle).toHaveClass("touch-target");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    toggle.focus();
    await user.keyboard("{Enter}");
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect((await screen.findAllByText("Artifact models/voice/v1")).length).toBeGreaterThan(0);
    await expectNoSeriousAxeViolations(container);
  });
});
