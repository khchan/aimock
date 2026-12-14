import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { loadFixtureFile, validateFixtures } from "../fixture-loader.js";
import { LLMock } from "../llmock.js";
import { createServer } from "../server.js";
import type { Fixture } from "../types.js";

const reply = { answers: [{ type: "refusal" as const, name: "urgent" }] };
const named: Fixture = {
  match: { endpoint: "decisions", questionNames: ["urgent"] },
  response: { json: reply },
};

describe("Decisions fixture registration", () => {
  it.each([
    { questionNames: ["urgent"] },
    { endpoint: "chat" as const, questionNames: ["urgent"] },
    { endpoint: "decisions" as const, questionNames: ["other"] },
    { endpoint: "decisions" as const, questionNames: ["urgent", null] },
  ])("rejects incompatible match %j through control and code", async (match) => {
    const mock = new LLMock();
    const fixture = { ...named, match };
    await mock.start();
    try {
      const response = await fetch(mock.url + "/__aimock/fixtures", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ fixtures: [named, fixture] }),
      });
      expect(response.status).toBe(400);
      expect(() => mock.addFixture(fixture)).toThrow(/question/i);
      expect(mock.getFixtures()).toHaveLength(0);
    } finally {
      await mock.stop();
    }
  });

  it("rejects invalid error headers and status before registration", () => {
    const mock = new LLMock();
    const error = { message: "try again" };
    for (const response of [
      { error: { message: "" } },
      { error, status: 100 },
      { error, retryAfter: -1 },
    ]) {
      expect(validateFixtures([{ match: named.match, response }])).toHaveLength(1);
    }
    expect(() => mock.onDecisions({}, { error, status: 429, retryAfter: -1 })).toThrow(
      /retryAfter/,
    );
    expect(() => mock.onDecisions({}, { error, status: 100 })).toThrow(/status/);
    expect(mock.getFixtures()).toHaveLength(0);
  });

  it("checks exact answer order for static replies only", () => {
    const mock = new LLMock();
    const match = { questionNames: [null, "urgent"] };
    const answers = [...reply.answers, { type: "refusal" as const, name: null }];
    expect(() => mock.onDecisions(match, { answers })).toThrow(/answers\[0\].name/);
    mock.onDecisions(match, { answers: answers.reverse() });
    mock.onDecisions(match, () => reply);
    mock.onDecisions(match, { status: 429, error: { message: "slow down" } });
    expect(mock.getFixtures()).toHaveLength(3);
  });

  it("warns when a duplicate or catch-all shadows a named rule", () => {
    const broad: Fixture = { ...named, match: { endpoint: "decisions" } };
    expect(validateFixtures([named, named])).toMatchObject([
      {
        severity: "warning",
        fixtureIndex: 1,
        message: expect.stringMatching(/duplicate.*urgent/i),
      },
    ]);
    expect(validateFixtures([broad, named])).toMatchObject([
      {
        severity: "warning",
        fixtureIndex: 1,
        message: expect.stringMatching(/catch-all.*urgent/i),
      },
    ]);
    expect(validateFixtures([named, broad])).toEqual([]);
    const mock = new LLMock();
    mock.addFixture(named);
    mock.onDecisions({ questionNames: ["other"] }, () => reply);
    mock.onDecisions({ questionNames: ["urgent"], context: "other" }, () => reply);
    mock.onDecisions({ questionNames: ["urgent"], sequenceIndex: 0 }, () => reply);
    mock.on({ endpoint: "decisions", predicate: () => true }, () => ({ json: reply }));
    mock.on({ endpoint: "decisions", predicate: () => false }, () => ({ json: reply }));
    expect(validateFixtures([...mock.getFixtures()])).toEqual([]);
  });
});

describe("Decisions fixture loading and server startup", () => {
  const unscoped = { ...named, match: { questionNames: ["urgent"] } };
  it("rejects a bad file with the file name and fixture index", () => {
    const dir = mkdtempSync(join(tmpdir(), "aimock-decisions-"));
    try {
      const file = join(dir, "bad.json");
      writeFileSync(file, JSON.stringify({ fixtures: [named, unscoped] }));
      expect(() => loadFixtureFile(file)).toThrow(/bad\.json.*1.*questionNames/);
      expect(() => new LLMock().loadFixtureFile(file)).toThrow(/bad\.json.*1.*questionNames/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects invalid initial fixtures before binding a server", async () => {
    await expect(createServer([unscoped]).then(({ server }) => server.close())).rejects.toThrow(
      /questionNames/,
    );
  });

  it("allows a one-shot error queued before startup", async () => {
    const mock = new LLMock();
    mock.nextRequestError(429, { message: "" });
    await mock.start();
    try {
      const response = await fetch(mock.url + "/v1/decisions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "mock",
          input: "ticket",
          questions: [{ type: "predicate", instructions: "Urgent?" }],
        }),
      });
      expect(response.status).toBe(429);
    } finally {
      await mock.stop();
    }
  });

  it("keeps invalid later additions from intercepting chat requests", async () => {
    const fixtures: Fixture[] = [];
    const { server, url } = await createServer(fixtures);
    try {
      fixtures.push(unscoped, { match: {}, response: { content: "chat" } });
      const response = await fetch(url + "/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "mock", messages: [{ role: "user", content: "hello" }] }),
      });
      expect(response.status).toBe(200);
      expect(await response.json()).toMatchObject({ choices: [{ message: { content: "chat" } }] });
    } finally {
      server.close();
    }
  });
});
