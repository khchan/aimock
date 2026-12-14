import { isJsonObject } from "./helpers.js";
import type { DecisionUsage, DecisionsReply, DecisionsRequest } from "./types.js";

const MAX_QUESTIONS = 400;
const MAX_CHOICES = 255;
const MAX_LEVELS = 10;
const DISTRIBUTION_TOLERANCE = 1e-6;

interface DecisionIssue {
  param: string | null;
  message: string;
}

function issue(param: string, expectation: string): DecisionIssue {
  return { param, message: `${param} ${expectation}` };
}

function isBoundedArray(value: unknown, min: number, max: number): value is unknown[] {
  return Array.isArray(value) && value.length >= min && value.length <= max;
}

export function validateDecisionsQuestionNames(value: unknown): DecisionIssue | undefined {
  const path = "match.questionNames";
  if (!isBoundedArray(value, 1, MAX_QUESTIONS)) {
    return issue(path, `must be an array of 1–${MAX_QUESTIONS} names`);
  }
  for (const [i, name] of value.entries()) {
    if (typeof name !== "string" && name !== null) {
      return issue(`${path}[${i}]`, "must be a string or null");
    }
  }
}

const MESSAGE_ROLES = new Set<unknown>(["user", "assistant", "system", "developer"]);

function isInputItem(value: unknown): boolean {
  if (!isJsonObject(value)) return false;
  if (value.type === undefined || value.type === "message") {
    return (
      MESSAGE_ROLES.has(value.role) &&
      (typeof value.content === "string" || Array.isArray(value.content))
    );
  }
  if (typeof value.call_id !== "string") return false;
  switch (value.type) {
    case "function_call":
      return typeof value.name === "string" && typeof value.arguments === "string";
    case "custom_tool_call":
      return typeof value.name === "string" && typeof value.input === "string";
    case "function_call_output":
    case "custom_tool_call_output":
      return typeof value.output === "string" || Array.isArray(value.output);
    default:
      return false;
  }
}

function isInstructionPart(value: unknown): boolean {
  if (!isJsonObject(value)) return false;

  switch (value.type) {
    case "input_text":
      return typeof value.text === "string";
    case "input_image":
      return (
        typeof value.image_url === "string" &&
        (value.detail === undefined ||
          value.detail === null ||
          value.detail === "low" ||
          value.detail === "high" ||
          value.detail === "auto" ||
          value.detail === "original")
      );
    case "input_json":
      return (
        isJsonObject(value.data) || (Array.isArray(value.data) && value.data.every(isJsonObject))
      );
    default:
      return false;
  }
}

function isChoiceValue(value: unknown): value is string | boolean {
  return typeof value === "string" || typeof value === "boolean";
}

function validateQuestion(value: unknown, path: string): DecisionIssue | undefined {
  if (!isJsonObject(value)) return issue(path, "must be an object");
  if (value.name !== undefined && typeof value.name !== "string") {
    return issue(`${path}.name`, "must be a string");
  }
  if (typeof value.instructions !== "string") {
    if (!Array.isArray(value.instructions) || value.instructions.length === 0) {
      return issue(`${path}.instructions`, "must be text or a nonempty array of instruction parts");
    }
    for (const [i, part] of value.instructions.entries()) {
      if (!isInstructionPart(part)) {
        return issue(`${path}.instructions[${i}]`, "must be a text, image, or JSON part");
      }
    }
  }

  switch (value.type) {
    case "predicate":
      return;
    case "choice": {
      const { choices } = value;
      if (!isBoundedArray(choices, 2, MAX_CHOICES)) {
        return issue(`${path}.choices`, `must be an array of 2–${MAX_CHOICES} choices`);
      }
      const seen = new Set<string | boolean>();
      for (const [i, choice] of choices.entries()) {
        const choicePath = `${path}.choices[${i}]`;
        if (!isJsonObject(choice) || !isChoiceValue(choice.value)) {
          return issue(`${choicePath}.value`, "must be a string or boolean");
        }
        if (choice.description !== undefined && typeof choice.description !== "string") {
          return issue(`${choicePath}.description`, "must be a string");
        }
        if (seen.has(choice.value)) return issue(`${choicePath}.value`, "must be unique");
        seen.add(choice.value);
      }
      return;
    }
    case "score": {
      const { levels } = value;
      if (!isBoundedArray(levels, 2, MAX_LEVELS)) {
        return issue(`${path}.levels`, `must be an array of 2–${MAX_LEVELS} levels`);
      }
      for (const [i, level] of levels.entries()) {
        const levelPath = `${path}.levels[${i}]`;
        if (!isJsonObject(level) || typeof level.label !== "string") {
          return issue(`${levelPath}.label`, "must be a string");
        }
        if (level.description !== undefined && typeof level.description !== "string") {
          return issue(`${levelPath}.description`, "must be a string");
        }
      }
      return;
    }
    default:
      return issue(`${path}.type`, "must be predicate, choice, or score");
  }
}

export function parseDecisionsRequest(
  value: unknown,
): { request: DecisionsRequest } | { issue: DecisionIssue } {
  if (!isJsonObject(value)) {
    return { issue: { param: null, message: "Request body must be a JSON object" } };
  }
  if (typeof value.model !== "string" || value.model.trim().length === 0) {
    return { issue: issue("model", "must be a nonempty string") };
  }
  if (typeof value.input !== "string") {
    if (!Array.isArray(value.input)) {
      return { issue: issue("input", "must be text or an array of message and tool items") };
    }
    for (const [i, item] of value.input.entries()) {
      if (!isInputItem(item)) {
        return { issue: issue(`input[${i}]`, "must be a message or tool item") };
      }
    }
  }
  if (!isBoundedArray(value.questions, 1, MAX_QUESTIONS)) {
    return { issue: issue("questions", `must be an array of 1–${MAX_QUESTIONS} questions`) };
  }
  for (const [i, question] of value.questions.entries()) {
    const questionIssue = validateQuestion(question, `questions[${i}]`);
    if (questionIssue) return { issue: questionIssue };
  }
  return { request: value as unknown as DecisionsRequest };
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isProbability(value: unknown): value is number {
  return isFiniteNumber(value) && value >= 0 && value <= 1;
}

function validateDistribution(
  answer: Record<string, unknown>,
  path: string,
  question?: DecisionsRequest["questions"][number],
): DecisionIssue | undefined {
  if (!isFiniteNumber(answer.confidence)) {
    return issue(`${path}.confidence`, "must be a finite number");
  }
  const { probabilities } = answer;
  const distributionPath = `${path}.probabilities`;
  const max = answer.type === "choice" ? MAX_CHOICES : MAX_LEVELS;
  if (!isBoundedArray(probabilities, 2, max)) {
    return issue(distributionPath, `must be an array of 2–${max} probabilities`);
  }
  const choiceValues =
    question?.type === "choice" ? new Set(question.choices.map(({ value }) => value)) : undefined;
  const levels = question?.type === "score" ? question.levels : undefined;
  const expectedCount = choiceValues?.size ?? levels?.length;
  if (expectedCount !== undefined && probabilities.length !== expectedCount) {
    return issue(distributionPath, "must contain one probability for every option");
  }

  const seen = new Set<string | boolean | number>();
  let sum = 0;
  let mean = 0;
  for (const [i, entry] of probabilities.entries()) {
    const entryPath = `${distributionPath}[${i}]`;
    if (!isJsonObject(entry)) return issue(entryPath, "must be an object");
    const { value, probability, label } = entry;
    if (!isProbability(probability)) {
      return issue(`${entryPath}.probability`, "must be a finite number between 0 and 1");
    }
    if (answer.type === "choice") {
      if (!isChoiceValue(value) || (choiceValues && !choiceValues.has(value))) {
        return issue(`${entryPath}.value`, "must be a supplied string or boolean choice");
      }
    } else {
      if (
        typeof value !== "number" ||
        !Number.isInteger(value) ||
        value < 0 ||
        value >= probabilities.length
      ) {
        return issue(`${entryPath}.value`, "must be a zero-based level index");
      }
      if (typeof label !== "string" || (levels && levels[value].label !== label)) {
        return issue(`${entryPath}.label`, "must match the label for this level index");
      }
      mean += value * probability;
    }
    if (seen.has(value)) return issue(`${entryPath}.value`, "must be unique in the distribution");
    seen.add(value);
    sum += probability;
  }
  if (Math.abs(sum - 1) > DISTRIBUTION_TOLERANCE) {
    return issue(distributionPath, "must sum to 1 within 1e-6");
  }

  if (answer.type === "choice") {
    if (!isChoiceValue(answer.choice) || !seen.has(answer.choice)) {
      return issue(`${path}.choice`, "must be a supplied string or boolean choice");
    }
  } else if (
    !isFiniteNumber(answer.score) ||
    Math.abs(answer.score - mean) > DISTRIBUTION_TOLERANCE
  ) {
    return issue(`${path}.score`, "must equal the weighted mean within 1e-6");
  }
}

function validateAnswer(
  value: unknown,
  path: string,
  question?: DecisionsRequest["questions"][number],
  name = question ? (question.name ?? null) : undefined,
): DecisionIssue | undefined {
  if (!isJsonObject(value)) return issue(path, "must be an object");
  if (value.name !== null && typeof value.name !== "string") {
    return issue(`${path}.name`, "must be a string or null");
  }
  if (name !== undefined && value.name !== name) {
    return issue(`${path}.name`, "must match the question name");
  }
  if (question && value.type !== "refusal" && value.type !== question.type) {
    return issue(`${path}.type`, "must match the question type or be refusal");
  }

  switch (value.type) {
    case "refusal":
      if (Object.keys(value).some((key) => key !== "type" && key !== "name")) {
        return issue(path, "refusal must contain only type and name");
      }
      return;
    case "predicate":
      if (!isProbability(value.probability)) {
        return issue(`${path}.probability`, "must be a finite number between 0 and 1");
      }
      return;
    case "choice":
    case "score":
      return validateDistribution(value, path, question);
    default:
      return issue(`${path}.type`, "must be predicate, choice, score, or refusal");
  }
}

function validateUsage(value: unknown): DecisionIssue | undefined {
  if (!isJsonObject(value)) return issue("usage", "must be an object");
  if (!isJsonObject(value.input_tokens_details)) {
    return issue("usage.input_tokens_details", "must be an object");
  }
  if (!isJsonObject(value.output_tokens_details)) {
    return issue("usage.output_tokens_details", "must be an object");
  }
  const counts = {
    input_tokens: value.input_tokens,
    "input_tokens_details.cached_tokens": value.input_tokens_details.cached_tokens,
    "input_tokens_details.cache_write_tokens": value.input_tokens_details.cache_write_tokens,
    output_tokens: value.output_tokens,
    "output_tokens_details.reasoning_tokens": value.output_tokens_details.reasoning_tokens,
    total_tokens: value.total_tokens,
  };
  for (const [key, count] of Object.entries(counts)) {
    if (typeof count !== "number" || !Number.isInteger(count) || count < 0) {
      return issue(`usage.${key}`, "must be a nonnegative integer");
    }
  }
}

export function validateDecisionsReply(
  value: unknown,
  expected?: DecisionsRequest | (string | null)[],
): { reply: DecisionsReply } | { issue: DecisionIssue } {
  if (!isJsonObject(value)) return { issue: issue("reply", "must be an object") };
  if (Object.keys(value).some((key) => key !== "answers" && key !== "usage")) {
    return { issue: issue("reply", "must contain only answers and optional usage") };
  }
  if (!isBoundedArray(value.answers, 1, MAX_QUESTIONS)) {
    return { issue: issue("answers", `must be an array of 1–${MAX_QUESTIONS} answers`) };
  }
  const names = Array.isArray(expected) ? expected : undefined;
  const questions = Array.isArray(expected) ? undefined : expected?.questions;
  if (expected && value.answers.length !== (names ?? questions)?.length) {
    return { issue: issue("answers", "must contain one answer for every question") };
  }
  for (const [i, answer] of value.answers.entries()) {
    const answerIssue = validateAnswer(answer, `answers[${i}]`, questions?.[i], names?.[i]);
    if (answerIssue) return { issue: answerIssue };
  }
  if (value.usage !== undefined) {
    const usageIssue = validateUsage(value.usage);
    if (usageIssue) return { issue: usageIssue };
  }
  return { reply: value as unknown as DecisionsReply };
}

export function buildDecision(
  request: DecisionsRequest,
  reply: DecisionsReply,
): { model: string; answers: DecisionsReply["answers"]; usage: DecisionUsage } {
  return {
    model: request.model,
    answers: reply.answers,
    usage: reply.usage ?? {
      input_tokens: 0,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
      output_tokens: 0,
      output_tokens_details: { reasoning_tokens: 0 },
      total_tokens: 0,
    },
  };
}
