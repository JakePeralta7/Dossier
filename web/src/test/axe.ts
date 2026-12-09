import axe from 'axe-core';
import { expect } from 'vitest';

export interface BlockingViolation {
  id: string;
  impact: string | null | undefined;
  help: string;
  nodes: string[];
}

/**
 * Run axe on one subtree and fail on `serious`/`critical` violations.
 * `moderate` findings are reported by axe but not asserted, per the task.
 */
export async function expectNoSeriousAxeViolations(
  context: Element,
): Promise<void> {
  const results = await axe.run(context);
  const blocking: BlockingViolation[] = results.violations
    .filter(
      (violation) =>
        violation.impact === 'serious' || violation.impact === 'critical',
    )
    .map((violation) => ({
      id: violation.id,
      impact: violation.impact,
      help: violation.help,
      nodes: violation.nodes.map((node) => node.target.join(' ')),
    }));
  expect(blocking, JSON.stringify(blocking, null, 2)).toEqual([]);
}
