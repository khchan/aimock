import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LLMock } from "../llmock.js";

const model = "gpt-6-luna";
const question = (name?: string) => ({
  type: "predicate",
  ...(name !== undefined && { name }),
  instructions: "Is the ticket urgent?",
});
const request = (name: string) => ({ model, input: "ticket", questions: [question(name)] });
const answer = (name: string, probability: number) => ({
  type: "predicate" as const,
  name,
  probability,
});
const fixture = (name: string, probability: number, sequenceIndex?: number) => ({
  match: {
    endpoint: "decisions",
    model,
    inputText: "ticket",
    questionNames: [name],
    sequenceIndex,
  },
  response: { json: { answers: [answer(name, probability)] } },
});
const path = "/v1/decisions";
let mock: LLMock;
async function post(body: unknown, headers: Record<string, string> = {}, url = path) {
  return fetch(mock.url + url, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

beforeEach(async () => {
  mock = new LLMock({ strict: true, metrics: true });
  await mock.start();
});
afterEach(async () => {
  await mock.stop();
});

describe("OpenAI Decisions", () => {
  it("loads a file fixture and journals a single ordered batch with a partial refusal", async () => {
    mock.loadFixtureFile("fixtures/example-decisions.json");
    const body = { model, input: "support ticket", questions: [question("urgent"), question()] };
    const res = await post(body);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({
      model,
      answers: [answer("urgent", 0.95), { type: "refusal", name: null }],
      usage: {
        input_tokens: 0,
        input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
        output_tokens: 0,
        output_tokens_details: { reasoning_tokens: 0 },
        total_tokens: 0,
      },
    });
    const [rule] = mock.getFixtures();
    expect(mock.journal.findByFixture(rule)).toHaveLength(1);
    expect(mock.journal.getFixtureMatchCount(rule)).toBe(1);
    const entries = await fetch(mock.url + "/__aimock/journal?service=decisions");
    expect(await entries.json()).toMatchObject([
      {
        requestBody: body,
        response: { status: 200, fixture: { match: { endpoint: "decisions" } } },
      },
    ]);
    expect(await (await fetch(mock.url + "/metrics")).text()).toContain(path);
    expect(await (await fetch(mock.url + "/__aimock/openapi.json")).json()).toHaveProperty([
      "paths",
      path,
      "post",
    ]);
  });
  it("keeps control sequences separate by ordered names and test ID", async () => {
    const fixtures = [
      fixture("a", 0.1, 0),
      fixture("a", 0.2, 1),
      fixture("b", 0.3, 0),
      fixture("b", 0.4, 1),
    ];
    expect((await post({ fixtures }, {}, "/__aimock/fixtures")).ok).toBe(true);
    for (const [name, id, p] of [
      ["a", "A", 0.1],
      ["b", "A", 0.3],
      ["a", "B", 0.1],
      ["a", "A", 0.2],
      ["b", "A", 0.4],
    ] as const) {
      const r = await post(request(name), { "x-test-id": id });
      expect(await r.json()).toMatchObject({ answers: [answer(name, p)] });
    }
    mock.clearRequests();
    const first = () => post(request("a"), { "x-test-id": "A" });
    expect((await first()).status).toBe(503);
    mock.resetMatchCounts("A");
    expect(await (await first()).json()).toMatchObject({ answers: [answer("a", 0.1)] });
  });
  it("gates both directions before calling predicates or unscoped factories", async () => {
    const chat = vi.fn(() => true);
    const decisions = vi.fn(() => false);
    mock.on(
      { endpoint: "decisions", predicate: decisions },
      { json: { answers: [answer("a", 0.5)] } },
    );
    mock.on({ predicate: chat }, () => ({ content: "chat" }));
    for (const [flag, status] of [
      ["1", 503],
      ["0", 404],
    ] as const) {
      const r = await post(request("a"), { "x-aimock-strict": flag });
      expect(r.status).toBe(status);
      expect(await r.json()).toMatchObject({
        error: {
          code: "no_fixture_match",
          message: flag === "1" ? "Strict mode: no fixture matched" : "No fixture matched",
        },
      });
    }
    expect(chat).not.toHaveBeenCalled();
    expect(decisions).toHaveBeenCalledTimes(2);
    expect(
      (
        await post(
          { model, messages: [{ role: "user", content: "ticket" }] },
          {},
          "/v1/chat/completions",
        )
      ).status,
    ).toBe(200);
    expect(decisions).toHaveBeenCalledTimes(2);
  });
  it("matches the full name vector, model and text, and passes original structured input to the factory", async () => {
    const questions = [question("a"), question(), question("a")];
    const body = {
      model,
      input: [{ role: "user", content: [{ type: "input_json", data: { message: "ticket" } }] }],
      questions,
    };
    const match = { model, questionNames: ["a", null, "a"] };
    mock.onDecisions(
      { ...match, inputText: /ticket/i },
      { status: 400, error: { message: "wrong input" } },
    );
    const answers = [answer("a", 0), { type: "refusal" as const, name: null }, answer("a", 1)];
    mock.onDecisions(match, async (wire) => {
      expect(wire).toEqual(body);
      return { answers };
    });
    expect(
      (await post({ ...body, questions: [question(), question("a"), question("a")] })).status,
    ).toBe(503);
    expect((await post({ ...body, model: "other" })).status).toBe(503);
    expect(await (await post(body)).json()).toMatchObject({ answers });
  });
  it("preserves boolean and string choices, fractional scores and explicit usage", async () => {
    const questions = [
      { type: "choice", instructions: "Route?", choices: [{ value: false }, { value: "false" }] },
      {
        type: "score",
        name: "quality",
        instructions: [{ type: "input_text", text: "Rate" }],
        levels: [{ label: "low" }, { label: "high" }],
      },
    ];
    const usage = {
      input_tokens: 9,
      input_tokens_details: { cached_tokens: 2, cache_write_tokens: 1 },
      output_tokens: 1,
      output_tokens_details: { reasoning_tokens: 0 },
      total_tokens: 10,
    };
    const answers = [
      {
        type: "choice" as const,
        name: null,
        choice: false,
        confidence: 0.7,
        probabilities: [
          { value: false, probability: 0.9 },
          { value: "false", probability: 0.1 },
        ],
      },
      {
        type: "score" as const,
        name: "quality",
        score: 0.75,
        confidence: 0.6,
        probabilities: [
          { value: 0, label: "low", probability: 0.25 },
          { value: 1, label: "high", probability: 0.75 },
        ],
      },
    ];
    mock.onDecisions({ inputText: /TICKET/i }, { answers, usage });
    expect(await (await post({ model, input: "ticket", questions })).json()).toEqual({
      model,
      answers,
      usage,
    });
    const badChoice = { ...questions[0], choices: [{ value: true }, { value: "false" }] };
    expect(
      (await post({ model, input: "ticket", questions: [badChoice, questions[1]] })).status,
    ).toBe(500);
  });
  it("rejects malformed requests before spending a one-shot error", async () => {
    mock.nextRequestError(429);
    const badQuestions = [
      [],
      Array(401).fill(question()),
      [null],
      [{ type: "refusal", instructions: "no" }],
      [{ type: "predicate", instructions: [] }],
      [{ type: "choice", instructions: "pick", choices: [{ value: true }, { value: true }] }],
      [{ type: "score", instructions: "rate", levels: [{ label: "one" }] }],
    ];
    for (const body of [
      "{",
      null,
      { ...request("a"), input: {} },
      { ...request("a"), input: [{ role: "user" }] },
      { ...request("a"), input: [{ type: "function_call_output", output: "ok" }] },
      { ...request("a"), input: [{ type: "custom_tool_call", call_id: "1", name: "tool" }] },
      ...badQuestions.map((questions) => ({ model, input: "ticket", questions })),
    ]) {
      const r = await post(body);
      expect(r.status).toBe(400);
      expect(await r.json()).toMatchObject({ error: { type: "invalid_request_error" } });
    }
    const replies = await Promise.all([post(request("a")), post(request("a"))]);
    expect(replies.map((r) => r.status).sort()).toEqual([429, 503]);
  });
  it("accepts tool calls and outputs alongside messages", async () => {
    mock.onDecisions({}, { answers: [answer("a", 1)] });
    const input = [
      { role: "user", content: "ticket" },
      { type: "function_call", call_id: "1", name: "lookup", arguments: "{}" },
      { type: "function_call_output", call_id: "1", output: "ok" },
      { type: "custom_tool_call", call_id: "2", name: "lookup", input: "ticket" },
      {
        type: "custom_tool_call_output",
        call_id: "2",
        output: [{ type: "input_text", text: "ok" }],
      },
    ];
    expect((await post({ ...request("a"), input })).status).toBe(200);
  });
  it("accepts 400 questions and invokes the factory once", async () => {
    mock.onDecisions({}, ({ questions }) => ({
      answers: questions.map(() => ({ type: "refusal", name: null })),
    }));
    const r = await post({ model, input: "ticket", questions: Array(400).fill(question()) });
    expect(await r.json()).toHaveProperty("answers.length", 400);
    expect(mock.journal.getFixtureMatchCount(mock.getFixtures()[0])).toBe(1);
  });
  it("rejects an invalid control batch atomically", async () => {
    const fixtures = [fixture("valid", 0.5), fixture("bad", 1.1)];
    expect((await post({ fixtures }, {}, "/__aimock/fixtures")).status).toBe(400);
    expect(mock.getFixtures()).toHaveLength(0);
  });
  it("journals bad factory output and thrown errors without returning the exception", async () => {
    mock.onDecisions({ inputText: "ticket" }, () => ({ answers: [answer("wrong", 0.5)] }));
    mock.onDecisions({}, () => {
      throw new Error("private input");
    });
    for (const input of ["ticket", "other"]) {
      const r = await post({ ...request("a"), input });
      expect(r.status).toBe(500);
      expect(await r.text()).not.toContain("private input");
    }
    expect(mock.getRequests().map((row) => row.response.status)).toEqual([500, 500]);
  });
  it("keeps misses local with an OpenAI recording upstream configured", async () => {
    const upstream = new LLMock();
    await upstream.start();
    try {
      await mock.stop();
      mock = new LLMock({ record: { providers: { openai: upstream.url }, proxyOnly: true } });
      await mock.start();
      expect((await post(request("a"))).status).toBe(404);
      expect(upstream.getRequests()).toHaveLength(0);
    } finally {
      await upstream.stop();
    }
  });
  it("releases a claimed injection if chaos answers first", async () => {
    mock.nextRequestError(500);
    const r = await post(request("a"), { "x-aimock-chaos-ratelimit": "1" });
    expect(r.status).toBe(429);
    expect((await post(request("a"))).status).toBe(500);
    expect((await post(request("a"))).status).toBe(503);
  });
  it("honors context and delays nonstreaming fixtures", async () => {
    mock.onDecisions(
      { context: "support" },
      { answers: [answer("a", 0.8)] },
      { chaos: { latencyMs: 50 } },
    );
    expect((await post(request("a"))).status).toBe(503);
    const start = performance.now();
    const response = await post(request("a"), { "x-aimock-context": "support" });
    expect(response.status).toBe(200);
    expect(performance.now() - start).toBeGreaterThanOrEqual(45);
  });
  it("matches names from the wire after a transform replaces the normalized request", async () => {
    await mock.stop();
    mock = new LLMock({
      strict: true,
      requestTransform: () => ({ model: "normalized", messages: [] }),
    });
    mock.onDecisions(
      { model: "normalized", inputText: "ticket", questionNames: ["a"] },
      { answers: [answer("a", 0.7)] },
    );
    await mock.start();
    expect(await (await post(request("a"))).json()).toMatchObject({
      model,
      answers: [answer("a", 0.7)],
    });
  });
  it("uses fixture errors and honors Retry-After", async () => {
    mock.onDecisions(
      {},
      { status: 429, retryAfter: 4, error: { message: "Slow down", type: "rate_limit_error" } },
    );
    const r = await post(request("a"));
    expect(r.status).toBe(429);
    expect(r.headers.get("retry-after")).toBe("4");
    expect(await r.json()).toMatchObject({ error: { message: "Slow down" } });
  });
  it("journals terminal chaos once without calling the factory", async () => {
    const factory = vi.fn(() => ({ answers: [answer("a", 0.5)] }));
    mock.onDecisions({}, factory, { chaos: { rateLimitRate: 1 } });
    expect((await post(request("a"))).status).toBe(429);
    expect(factory).not.toHaveBeenCalled();
    expect(mock.getRequests()).toMatchObject([
      { service: "decisions", requestBody: request("a"), response: { status: 429 } },
    ]);
  });
});

describe("Decisions validation", () => {
  const score = {
    type: "score",
    name: "rating",
    confidence: 0.9,
    score: 0.75,
    probabilities: [
      { value: 0, label: "low", probability: 0.25 },
      { value: 1, label: "high", probability: 0.75 },
    ],
  };
  it.each([
    { answers: [{ ...score, score: 1 }] },
    { answers: [{ ...score, confidence: "invalid" }] },
    { answers: [{ ...score, probabilities: [score.probabilities[0], score.probabilities[0]] }] },
    {
      answers: [
        {
          ...score,
          probabilities: [score.probabilities[0], { ...score.probabilities[1], probability: 0.5 }],
        },
      ],
    },
    { answers: [{ type: "refusal", name: null, probability: 0.4 }] },
    { answers: [answer("a", 0.2)], usage: { input_tokens: 4 } },
  ])("rejects inconsistent static replies through control %#", async (json) => {
    const fixtures = [{ match: { endpoint: "decisions" }, response: { json } }];
    const result = await post({ fixtures }, {}, "/__aimock/fixtures");
    expect(result.status).toBe(400);
    expect(mock.getFixtures()).toHaveLength(0);
  });
  it("rejects stream holds on an otherwise valid Decisions fixture", async () => {
    const fixtures = [{ ...fixture("a", 0.5), hold: { afterFrames: 1 } }];
    const r = await post({ fixtures }, {}, "/__aimock/fixtures");
    expect(r.status).toBe(400);
    expect(await r.text()).toContain("its replies cannot stream");
  });
  it("rejects malformed matchers instead of broadening them", async () => {
    const fixtures = [
      {
        match: { endpoint: "decisions", questionNames: [1] },
        response: { json: { answers: [answer("a", 0.5)] } },
      },
    ];
    expect((await post({ fixtures }, {}, "/__aimock/fixtures")).status).toBe(400);
  });
  it("rejects a score for a different rubric at serve time", async () => {
    mock.on({ endpoint: "decisions" }, { json: { answers: [score] } });
    const questions = [
      {
        name: "rating",
        type: "score",
        instructions: "Rate",
        levels: [{ label: "low" }, { label: "medium" }],
      },
    ];
    expect((await post({ model, input: "ticket", questions })).status).toBe(500);
  });
  it("accepts the largest choice and score questions and rejects one extra option", async () => {
    const choices = Array.from({ length: 255 }, (_, i) => ({ value: String(i) }));
    const levels = Array.from({ length: 10 }, (_, i) => ({ label: String(i) }));
    const choice = { type: "choice", instructions: "Pick", choices };
    const scoreQuestion = { type: "score", instructions: "Rate", levels };
    mock.onDecisions(
      {},
      {
        answers: [
          { name: null, type: "refusal" },
          { name: null, type: "refusal" },
        ],
      },
    );
    const send = (questions: unknown[]) => post({ model, input: "", questions });
    expect((await send([choice, scoreQuestion])).status).toBe(200);
    expect(
      (await send([{ ...choice, choices: [...choices, { value: "extra" }] }, scoreQuestion]))
        .status,
    ).toBe(400);
    expect(
      (await send([choice, { ...scoreQuestion, levels: [...levels, { label: "extra" }] }])).status,
    ).toBe(400);
  });
});

describe("Decisions callback isolation", () => {
  it("checks replies against the original questions even if a factory changes their order", async () => {
    const body = { ...request("a"), questions: [question("a"), question("b")] };
    mock.onDecisions({}, (wire) => {
      wire.questions.reverse();
      return { answers: [answer("b", 0.5), answer("a", 0.2)] };
    });
    expect((await post(body)).status).toBe(500);
    expect(mock.getRequests()).toMatchObject([{ requestBody: body, response: { status: 500 } }]);
  });

  it("echoes and journals the original model when a generic factory mutates its arguments", async () => {
    mock.on({ endpoint: "decisions" }, (normalized, sent) => {
      normalized.model = "changed";
      Object.assign(sent?.body as object, { model: "changed" });
      return { json: { answers: [answer("a", 0.2)] } };
    });
    const r = await post(request("a"));
    expect(await r.json()).toMatchObject({ model });
    expect(mock.getRequests()).toMatchObject([{ body: { model }, requestBody: request("a") }]);
  });

  it("sanitizes predicate failures and journals the original request once", async () => {
    mock.on(
      {
        endpoint: "decisions",
        predicate: () => {
          throw new Error("private input");
        },
      },
      { json: { answers: [answer("a", 0.2)] } },
    );
    const r = await post(request("a"));
    expect(r.status).toBe(500);
    expect(await r.text()).not.toContain("private input");
    expect(mock.getRequests()).toMatchObject([
      { requestBody: request("a"), response: { status: 500, fixture: null } },
    ]);
  });

  it("consumes one injected error with an empty message", async () => {
    mock.onDecisions({}, { answers: [answer("a", 0.2)] });
    mock.nextRequestError(429, { message: "" });
    expect((await post(request("a"))).status).toBe(429);
    expect((await post(request("a"))).status).toBe(200);
  });

  it.each(["bogus", -1, NaN, 0.5])(
    "rejects invalid retryAfter %s before sending headers",
    async (retryAfter) => {
      mock.onDecisions({}, () => ({
        status: 429,
        error: { message: "Slow down" },
        retryAfter: retryAfter as number,
      }));
      const r = await post(request("a"));
      expect(r.status).toBe(500);
      expect(r.headers.has("retry-after")).toBe(false);
      expect(mock.getRequests()).toMatchObject([{ response: { status: 500 } }]);
    },
  );
});
