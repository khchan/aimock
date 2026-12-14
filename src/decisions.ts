import type * as http from "node:http";
import { applyChaosAsync, responseGone } from "./chaos.js";
import {
  buildDecision,
  parseDecisionsRequest,
  validateDecisionsReply,
} from "./decision-contract.js";
import { errorResponseIssues, isOneShotError, releaseOneShotError } from "./fixture-loader.js";
import {
  attachSentRequest,
  flattenHeaders,
  getContext,
  getTestId,
  isErrorResponse,
  isJSONResponse,
  isPlainObject,
  resolveResponse,
  strictNoMatchLogLine,
  strictNoMatchMessage,
} from "./helpers.js";
import type { Journal } from "./journal.js";
import { renderError } from "./response/errors.js";
import { resolveRequestDecisions, strictOverrideField } from "./response/policy.js";
import { DECISIONS_PATH } from "./route-registry.js";
import { selectFixtureForServing } from "./router.js";
import { writeErrorResponse } from "./sse-writer.js";
import type { ChatCompletionRequest, DecisionsRequest, Fixture, HandlerDefaults } from "./types.js";

async function resolveDecisionsFixture(
  fixture: Fixture,
  normalized: ChatCompletionRequest,
  request: DecisionsRequest,
): Promise<{ status: number; body: string; retryAfter?: number }> {
  const response = await resolveResponse(fixture, normalized);
  if (isPlainObject(response) && isErrorResponse(response)) {
    if (!isOneShotError(fixture) && errorResponseIssues(response, "decisions").length > 0) {
      throw new Error("Invalid Decisions fixture error");
    }
    return {
      status: response.status ?? 500,
      body: renderError("openai", "fixture", response.error).body,
      retryAfter: response.retryAfter,
    };
  }

  const checked = validateDecisionsReply(
    isPlainObject(response) && isJSONResponse(response) ? response.json : undefined,
    request,
  );
  if ("issue" in checked) throw new Error(checked.issue.message);
  return { status: 200, body: JSON.stringify(buildDecision(request, checked.reply)) };
}

export async function handleDecisions(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  raw: string,
  fixtures: Fixture[],
  journal: Journal,
  defaults: HandlerDefaults,
  setCorsHeaders: (res: http.ServerResponse) => void,
): Promise<void> {
  setCorsHeaders(res);
  const entry = {
    method: req.method ?? "POST",
    path: req.url ?? DECISIONS_PATH,
    headers: flattenHeaders(req.headers),
    service: "decisions",
  };

  let rawBody: unknown;
  try {
    rawBody = JSON.parse(raw);
  } catch {
    journal.add({ ...entry, body: null, response: { status: 400, fixture: null } });
    writeErrorResponse(
      res,
      400,
      renderError("openai", "validation", {
        message: "Malformed JSON body",
        param: null,
        code: "invalid_json",
        includeParam: true,
      }).body,
    );
    return;
  }

  journal = journal.withEntryFields({ requestBody: rawBody });
  const parsed = parseDecisionsRequest(rawBody);
  if ("issue" in parsed) {
    journal.add({ ...entry, body: null, response: { status: 400, fixture: null } });
    writeErrorResponse(
      res,
      400,
      renderError("openai", "validation", {
        ...parsed.issue,
        code: null,
        includeParam: true,
      }).body,
    );
    return;
  }

  const { request } = parsed;
  const normalized: ChatCompletionRequest = {
    model: request.model,
    messages: [],
    _endpointType: "decisions",
    _context: getContext(req),
  };
  attachSentRequest(normalized, req, JSON.parse(raw), raw);
  const context = { ...entry, body: { ...normalized, messages: [] } };
  function fixtureFailure(fixture: Fixture | null) {
    releaseOneShotError(fixtures, fixture);
    if (responseGone(res)) return;
    journal.add({ ...context, response: { status: 500, fixture } });
    writeErrorResponse(
      res,
      500,
      renderError("openai", "unknown-response", {
        message: "Decisions fixture failed to produce a valid reply",
        type: "server_error",
      }).body,
    );
  }

  const testId = getTestId(req);
  let selection;
  try {
    selection = selectFixtureForServing(
      fixtures,
      normalized,
      journal.getFixtureMatchCountsForTest(testId),
      defaults.requestTransform,
    );
  } catch {
    return fixtureFailure(null);
  }
  const { fixture, skippedBySequenceOrTurn } = selection;
  if (fixture) journal.incrementFixtureMatchCount(fixture, fixtures, testId);

  if (
    await applyChaosAsync(
      res,
      fixture,
      defaults.chaos,
      req.headers,
      req.url,
      journal,
      context,
      fixture ? "fixture" : "internal",
      defaults.registry,
      defaults.logger,
    )
  ) {
    releaseOneShotError(fixtures, fixture);
    return;
  }

  if (!fixture) {
    const strict = resolveRequestDecisions(defaults.strict, req.headers).fixtureMiss;
    const status = strict ? 503 : 404;
    if (strict) {
      defaults.logger.error(
        strictNoMatchLogLine(entry.method, DECISIONS_PATH, skippedBySequenceOrTurn),
      );
    }
    journal.add({
      ...context,
      response: {
        status,
        fixture: null,
        source: "internal",
        ...strictOverrideField(defaults.strict, req.headers),
      },
    });
    writeErrorResponse(
      res,
      status,
      renderError("openai", strict ? "strict-miss" : "fixture-miss", {
        message: strict ? strictNoMatchMessage(skippedBySequenceOrTurn) : "No fixture matched",
        code: "no_fixture_match",
      }).body,
    );
    return;
  }

  let result: Awaited<ReturnType<typeof resolveDecisionsFixture>>;
  try {
    result = await resolveDecisionsFixture(fixture, normalized, request);
  } catch {
    return fixtureFailure(fixture);
  }
  if (responseGone(res)) {
    releaseOneShotError(fixtures, fixture);
    return;
  }
  journal.add({ ...context, response: { status: result.status, fixture } });
  if (result.status === 200) {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(result.body);
  } else {
    writeErrorResponse(res, result.status, result.body, { retryAfter: result.retryAfter });
  }
}
