import { describe, expect, it } from "vitest";
import vocabularyPy from "../../../../app/core/resource_kinds.py?raw";
import type { ResourceKind } from "../../api/types";
import { ALL_RESOURCE_ACCEPT, RESOURCE_KINDS } from "./kinds";

/**
 * Contract between the backend resource-kind vocabulary and the web display
 * table. The kind tuple and the per-kind extension allowlist are defined once
 * in app/core/resource_kinds.py; the picker's accept arrays mirror them. A kind
 * or extension added on one side without the other fails here instead of
 * surfacing as a 415 on upload or an unselectable kind.
 */

function backendKinds(): string[] {
  const tuple = /RESOURCE_KINDS[^=]*=\s*\(([^)]*)\)/.exec(vocabularyPy)?.[1] ?? "";
  return [...tuple.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
}

function backendExtensions(): Record<string, string[]> {
  const block = /KIND_EXTENSIONS[^=]*=\s*{([\s\S]*?)\n}/.exec(vocabularyPy)?.[1] ?? "";
  const table: Record<string, string[]> = {};
  for (const entry of block.matchAll(/"([^"]+)":\s*frozenset\({([^}]*)}\)/g)) {
    table[entry[1]] = [...entry[2].matchAll(/"([^"]+)"/g)].map((match) => match[1]);
  }
  return table;
}

describe("resource kind vocabulary contract", () => {
  it("lists the backend kinds in display order", () => {
    const ids: readonly ResourceKind[] = RESOURCE_KINDS.map((option) => option.id);
    expect(ids).toEqual(backendKinds());
  });

  it("accepts exactly the backend allowlist for every kind", () => {
    const backend = backendExtensions();
    expect(Object.keys(backend).sort()).toEqual(RESOURCE_KINDS.map((option) => option.id).sort());
    for (const option of RESOURCE_KINDS) {
      expect(new Set(option.accept)).toEqual(new Set(backend[option.id]));
    }
  });

  it("offers the de-duplicated union of every accepted extension", () => {
    const union = [...new Set(RESOURCE_KINDS.flatMap((option) => option.accept))].join(",");
    expect(ALL_RESOURCE_ACCEPT).toBe(union);
  });
});
