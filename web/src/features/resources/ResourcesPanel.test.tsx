import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { makeResource, SHOW_ID } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { installMockXhr, serveResourcesApi } from "../../test/resources-api";
import { ResourcesPanel } from "./ResourcesPanel";

const FONT_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const BRAND_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
const SFX_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";
const NEW_ID = "dddddddd-dddd-4ddd-8ddd-dddddddddddd";

const fontFile = () => new File(["font-bytes"], "brand.ttf", { type: "font/ttf" });

function renderPanel() {
  return render(<ResourcesPanel showId={SHOW_ID} />);
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ResourcesPanel catalog", () => {
  it("filters by kind with counts and hides archived resources until asked", async () => {
    const user = userEvent.setup();
    const state = serveResourcesApi({
      resources: [
        makeResource({ id: FONT_ID, name: "Brand Serif", kind: "font" }),
        makeResource({
          id: BRAND_ID,
          name: "Logo",
          kind: "brand",
          filename: "logo.png",
          mime: "image/png",
        }),
        makeResource({
          id: SFX_ID,
          name: "Boom",
          kind: "sfx",
          filename: "boom.wav",
          mime: "audio/wav",
          archived_at: "2026-02-01T00:00:00Z",
        }),
      ],
    });
    renderPanel();

    expect(await screen.findByText("Brand Serif")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Font (1)" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Brand image (1)" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "SFX (0)" })).toBeInTheDocument();
    expect(screen.queryByText("Logo")).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Brand image (1)" }));
    expect(screen.getByText("Logo")).toBeInTheDocument();
    expect(screen.queryByText("Brand Serif")).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "SFX (0)" }));
    expect(screen.queryByText("Boom")).not.toBeInTheDocument();

    await user.click(screen.getByRole("switch", { name: "Include archived" }));
    expect(await screen.findByText("Boom")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "SFX (1)" })).toBeInTheDocument();
    expect(state.listRequests.at(-1)?.get("include_archived")).toBe("true");
  });

  it("does not claim an empty catalog when every resource is archived", async () => {
    const user = userEvent.setup();
    serveResourcesApi({
      resources: [
        makeResource({
          id: SFX_ID,
          name: "Boom",
          kind: "sfx",
          filename: "boom.wav",
          mime: "audio/wav",
          archived_at: "2026-02-01T00:00:00Z",
        }),
      ],
    });
    renderPanel();

    // Include archived is off, so the archived-only catalog looks filtered
    // empty — but it must not claim there are no resources yet. Behavioural
    // check: revealing archived resources surfaces the hidden row.
    expect(await screen.findByText(/No Font resources/)).toBeInTheDocument();
    expect(screen.queryByText(/No resources yet/)).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Add resource/ }).length).toBeGreaterThan(0);

    await user.click(screen.getByRole("switch", { name: "Include archived" }));
    await user.click(screen.getByRole("tab", { name: "SFX (1)" }));
    expect(await screen.findByText("Boom")).toBeInTheDocument();
  });

  it("gives the upload next step in the empty state", async () => {
    serveResourcesApi();
    renderPanel();

    // Empty-catalog heading + upload affordance; copy itself is not pinned.
    expect(await screen.findByText(/No resources yet/)).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Font (0)" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Add resource/ }).length).toBeGreaterThan(0);
  });
});

describe("ResourcesPanel uploads", () => {
  it("opens the upload dialog on a file drop without uploading yet", async () => {
    serveResourcesApi();
    const xhr = installMockXhr();
    renderPanel();
    await screen.findByText("No resources yet");

    fireEvent.change(screen.getByLabelText(/Drop a file to add a resource/), {
      target: { files: [fontFile()] },
    });

    const dialog = await screen.findByRole("dialog", { name: "Add resource" });
    expect(within(dialog).getByText("brand.ttf")).toBeInTheDocument();
    expect(xhr.records).toHaveLength(0);
  });

  it("reports XHR progress, uploads on confirm and refreshes the list", async () => {
    const user = userEvent.setup();
    const state = serveResourcesApi();
    const xhr = installMockXhr();
    renderPanel();
    await screen.findByText("No resources yet");

    fireEvent.change(screen.getByLabelText(/Drop a file to add a resource/), {
      target: { files: [fontFile()] },
    });
    const dialog = await screen.findByRole("dialog", { name: "Add resource" });
    await user.type(within(dialog).getByLabelText("Name"), "Brand Serif");
    await user.type(within(dialog).getByLabelText("Attribution"), "Studio");
    await user.click(within(dialog).getByRole("button", { name: "Upload resource" }));

    const record = xhr.last();
    expect(record.method).toBe("POST");
    expect(record.url).toBe(`/api/shows/${SHOW_ID}/resources`);
    expect(record.body?.get("kind")).toBe("font");
    expect(record.body?.get("name")).toBe("Brand Serif");
    expect(record.body?.get("file")).toBeTruthy();
    expect(JSON.parse(String(record.body?.get("metadata")))).toEqual({
      attribution: "Studio",
    });

    act(() => record.progress(40, 100));
    expect(within(dialog).getByText("Uploading… 40%")).toBeInTheDocument();

    const created = makeResource({ id: NEW_ID, name: "Brand Serif", filename: "brand.ttf" });
    state.add(created);
    await act(async () => record.respond(201, created));

    expect(await screen.findByText("Brand Serif")).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.queryByRole("dialog", { name: "Add resource" })).not.toBeInTheDocument(),
    );
    expect(screen.getByRole("status")).toHaveTextContent("Resource “Brand Serif” added.");
  });

  it.each([
    [413, "resource exceeds the 536870912-byte limit"],
    [415, "'.svg' is not accepted for a brand resource"],
  ])("shows a %s envelope detail and keeps the dialog open", async (status, detail) => {
    const user = userEvent.setup();
    serveResourcesApi();
    const xhr = installMockXhr();
    renderPanel();
    await screen.findByText("No resources yet");

    await user.click(screen.getAllByRole("button", { name: "Add resource" })[0]);
    const dialog = await screen.findByRole("dialog", { name: "Add resource" });
    fireEvent.change(within(dialog).getByLabelText(/Drop the resource file/), {
      target: { files: [fontFile()] },
    });
    await user.type(within(dialog).getByLabelText("Name"), "Bad Font");
    await user.click(within(dialog).getByRole("button", { name: "Upload resource" }));

    await act(async () =>
      xhr.last().respond(status, {
        code: status === 413 ? "PayloadTooLargeError" : "UnsupportedMediaTypeError",
        detail,
        fields: null,
      }),
    );

    expect(await within(dialog).findByText(detail)).toBeInTheDocument();
    expect(screen.getByRole("dialog", { name: "Add resource" })).toBeInTheDocument();
  });

  it("replaces the file, archiving the old card and showing the new one", async () => {
    const user = userEvent.setup();
    const old = makeResource({ id: FONT_ID, name: "Brand Serif", filename: "old.ttf" });
    const state = serveResourcesApi({ resources: [old] });
    const xhr = installMockXhr();
    renderPanel();
    await screen.findByText(/old\.ttf/);

    await user.click(screen.getByRole("button", { name: "Replace file for Brand Serif" }));
    const dialog = await screen.findByRole("dialog", { name: "Replace resource file" });
    expect(within(dialog).getByText("Font")).toBeInTheDocument();
    fireEvent.change(within(dialog).getByLabelText(/Drop the resource file/), {
      target: { files: [new File(["new"], "new.ttf", { type: "font/ttf" })] },
    });
    await user.click(within(dialog).getByRole("button", { name: "Replace file" }));

    const record = xhr.last();
    expect(record.url).toBe(`/api/shows/${SHOW_ID}/resources/${FONT_ID}/replace`);
    expect(record.body?.has("kind")).toBe(false);

    const next = makeResource({ id: NEW_ID, name: "Brand Serif", filename: "new.ttf" });
    state.replace(FONT_ID, next);
    await act(async () => record.respond(201, next));

    expect(await screen.findByText(/new\.ttf/)).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText(/old\.ttf/)).not.toBeInTheDocument());

    await user.click(screen.getByRole("switch", { name: "Include archived" }));
    expect(await screen.findByText(/old\.ttf/)).toBeInTheDocument();
  });
});

describe("ResourcesPanel lifecycle", () => {
  it("renames a resource through PATCH", async () => {
    const user = userEvent.setup();
    const state = serveResourcesApi({
      resources: [makeResource({ id: FONT_ID, name: "Old name" })],
    });
    renderPanel();
    await screen.findByText("Old name");

    await user.click(screen.getByRole("button", { name: "Edit Old name" }));
    const dialog = await screen.findByRole("dialog", { name: "Edit resource" });
    const name = within(dialog).getByLabelText("Name");
    await user.clear(name);
    await user.type(name, "New name");
    await user.click(within(dialog).getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("New name")).toBeInTheDocument();
    expect(screen.queryByText("Old name")).not.toBeInTheDocument();
    expect(state.updates).toBe(1);
  });

  it("archives after confirmation and reveals the card with Include archived", async () => {
    const user = userEvent.setup();
    const state = serveResourcesApi({ resources: [makeResource({ id: FONT_ID })] });
    renderPanel();
    await screen.findByText("Brand Serif");

    await user.click(screen.getByRole("button", { name: "Archive Brand Serif" }));
    const dialog = await screen.findByRole("dialog", { name: "Archive resource" });
    expect(within(dialog).getByText(/leave editor pickers/i)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Archive" }));

    await waitFor(() => expect(screen.queryByText("Brand Serif")).not.toBeInTheDocument());

    await user.click(screen.getByRole("switch", { name: "Include archived" }));
    expect(await screen.findByText("Brand Serif")).toBeInTheDocument();
    expect(screen.getByText("Archived")).toBeInTheDocument();
    expect(state.archives).toBe(1);
  });

  it("restores an archived resource", async () => {
    const user = userEvent.setup();
    const state = serveResourcesApi({
      resources: [
        makeResource({
          id: SFX_ID,
          name: "Boom",
          kind: "sfx",
          filename: "boom.wav",
          mime: "audio/wav",
          archived_at: "2026-02-01T00:00:00Z",
        }),
      ],
    });
    renderPanel();

    await user.click(screen.getByRole("switch", { name: "Include archived" }));
    await user.click(await screen.findByRole("tab", { name: "SFX (1)" }));
    expect(await screen.findByText("Boom")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Restore Boom" }));

    expect(await screen.findByRole("button", { name: "Archive Boom" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Resource “Boom” restored.");
    expect(state.restores).toBe(1);
  });

  it("reports a restore name collision", async () => {
    const user = userEvent.setup();
    serveResourcesApi({
      resources: [
        makeResource({ id: FONT_ID, name: "Brand Serif" }),
        makeResource({
          id: NEW_ID,
          name: "Brand Serif",
          archived_at: "2026-02-01T00:00:00Z",
        }),
      ],
    });
    renderPanel();
    await screen.findByText("Brand Serif");

    await user.click(screen.getByRole("switch", { name: "Include archived" }));
    await screen.findByText("Archived");
    await user.click(screen.getByRole("button", { name: "Restore Brand Serif" }));

    expect(await screen.findByRole("alert")).toBeVisible();
  });
});
