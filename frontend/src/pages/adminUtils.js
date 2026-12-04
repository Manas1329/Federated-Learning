export const PARTICIPANT_CODES_KEY = "fedmed_admin_participant_codes";

const INTEGER_LIMITS = {
  NUM_ROUNDS: [1, 500],
  TARGET_CLIENTS: [1, 50],
  MIN_CLIENTS: [1, 50],
  EXPERIMENT_TIMEOUT_SEC: [60, 7200],
};

const NUMBER_MINIMUMS = {
  DP_EPSILON: 0,
  DROPOUT_HARD_DEADLINE: 1,
  ROUND_TIMEOUT: 1,
};

const BOOLEAN_SETTINGS = new Set([
  "USE_QUANTIZATION",
  "USE_DP",
  "FORCE_CPU",
  "ADAPTIVE_DROPOUT_ENABLED",
  "FIXED_DEADLINE_CONTROL",
]);

export function isSensitiveSetting(key) {
  return /(?:secret|token|password|credential|api[_-]?key)/i.test(key);
}

export function validateAdminSettings(values) {
  for (const [key, value] of Object.entries(values)) {
    if (BOOLEAN_SETTINGS.has(key) && typeof value !== "boolean") {
      return `${key.replaceAll("_", " ")} must be enabled or disabled.`;
    }

    if (Object.hasOwn(INTEGER_LIMITS, key)) {
      const [minimum, maximum] = INTEGER_LIMITS[key];
      if (!Number.isInteger(value) || value < minimum || value > maximum) {
        return `${key.replaceAll("_", " ")} must be a whole number from ${minimum} to ${maximum}.`;
      }
    }

    if (Object.hasOwn(NUMBER_MINIMUMS, key)
      && (typeof value !== "number" || !Number.isFinite(value)
        || (key === "DP_EPSILON" ? value <= NUMBER_MINIMUMS[key] : value < NUMBER_MINIMUMS[key]))) {
      const comparison = key === "DP_EPSILON" ? "greater than" : "greater than or equal to";
      return `${key.replaceAll("_", " ")} must be a number ${comparison} ${NUMBER_MINIMUMS[key]}.`;
    }

    if (key === "FL_SERVER_ADDRESS"
      && (typeof value !== "string" || value.length < 1 || value.length > 200)) {
      return "Flower server address must contain between 1 and 200 characters.";
    }
  }

  if (Number.isInteger(values.MIN_CLIENTS)
    && Number.isInteger(values.TARGET_CLIENTS)
    && values.MIN_CLIENTS > values.TARGET_CLIENTS) {
    return "Minimum clients cannot exceed target clients.";
  }

  return "";
}

export function getModelReviewStatus(status) {
  const normalized = String(status || "").trim().toLowerCase();
  if (normalized === "approved") return "Approved";
  if (normalized === "rejected") return "Rejected";
  if (["received", "pending", "unreviewed"].includes(normalized)) return "Unreviewed";
  return status ? `Backend status: ${status}` : "Not reported";
}

export function readParticipantCodes(storage = globalThis.sessionStorage) {
  const stored = storage?.getItem(PARTICIPANT_CODES_KEY) || "";
  return [...new Set(stored.split(",").map((code) => code.trim()).filter(Boolean))];
}

export function writeParticipantCodes(codes, storage = globalThis.sessionStorage) {
  storage?.setItem(PARTICIPANT_CODES_KEY, [...new Set(codes)].join(","));
}
