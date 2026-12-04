export const PARTICIPANT_CODES_KEY = "fedmed_admin_participant_codes";

const INTEGER_LIMITS = {
  NUM_ROUNDS: [1, 500],
  MIN_ROUNDS: [1, 500],
  LOCAL_EPOCHS: [1, 50],
  BATCH_SIZE: [1, 256],
  TARGET_CLIENTS: [1, 50],
  MIN_CLIENTS: [1, 50],
  EXPERIMENT_TIMEOUT_SEC: [60, 7200],
  EXPERIMENT_SEED: [0, 4294967295],
  SPLIT_SEED: [0, 4294967295],
  EARLY_STOPPING_PATIENCE: [1, 500],
};

const NUMBER_MINIMUMS = {
  DP_EPSILON: 0,
  LEARNING_RATE: 0,
  EARLY_STOPPING_MIN_DELTA: 0,
  DP_NOISE_MULTIPLIER: 0,
  DP_MAX_GRAD_NORM: 0,
  DP_DELTA: 0,
  DROPOUT_HARD_DEADLINE: 1,
  ROUND_TIMEOUT: 1,
};

const BOOLEAN_SETTINGS = new Set([
  "USE_QUANTIZATION",
  "USE_DP",
  "FORCE_CPU",
  "EARLY_STOPPING_ENABLED",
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
        || (["DP_EPSILON", "LEARNING_RATE", "DP_NOISE_MULTIPLIER", "DP_MAX_GRAD_NORM", "DP_DELTA"].includes(key)
          ? value <= NUMBER_MINIMUMS[key]
          : value < NUMBER_MINIMUMS[key]))) {
      const comparison = ["DP_EPSILON", "LEARNING_RATE", "DP_NOISE_MULTIPLIER", "DP_MAX_GRAD_NORM", "DP_DELTA"].includes(key)
        ? "greater than"
        : "greater than or equal to";
      return `${key.replaceAll("_", " ")} must be a number ${comparison} ${NUMBER_MINIMUMS[key]}.`;
    }

    if (["TRAIN_RATIO", "VALIDATION_RATIO", "TEST_RATIO"].includes(key)
      && (typeof value !== "number" || !Number.isFinite(value) || value <= 0 || value >= 1)) {
      return `${key.replaceAll("_", " ")} must be a number greater than 0 and less than 1.`;
    }

    if (key === "DP_DELTA" && value >= 1) {
      return "DP delta must be less than 1.";
    }

    if (key === "TRAINING_MODE" && !["warm_start", "fresh"].includes(value)) {
      return "Training mode must be warm_start or fresh.";
    }

    if (key === "DP_ACCOUNTANT" && !["prv", "rdp"].includes(value)) {
      return "DP accountant must be prv or rdp.";
    }

    if (key === "RUN_ID"
      && (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(value) || value === "." || value === "..")) {
      return "Run ID must be a safe identifier of at most 64 characters.";
    }

    if (key === "INIT_MODEL_PATH"
      && (typeof value !== "string" || value.length > 1024 || /[\0\r\n]/.test(value))) {
      return "Initial model path must be at most 1024 characters and contain no control characters.";
    }

    if (["TRAIN_RATIO", "VALIDATION_RATIO", "TEST_RATIO"].includes(key) && typeof value === "number" && value >= 1) {
      return `${key.replaceAll("_", " ")} must be less than 1.`;
    }

    if (key === "FL_SERVER_ADDRESS"
      && (typeof value !== "string" || value.length < 1 || value.length > 200)) {
      return "Flower server address must contain between 1 and 200 characters.";
    }
  }

  if ([values.TRAIN_RATIO, values.VALIDATION_RATIO, values.TEST_RATIO].every(Number.isFinite)
    && Math.abs(values.TRAIN_RATIO + values.VALIDATION_RATIO + values.TEST_RATIO - 1) > 1e-6) {
    return "Train, validation, and test ratios must sum to 1.";
  }

  if (Number.isInteger(values.MIN_ROUNDS) && Number.isInteger(values.NUM_ROUNDS)
    && values.MIN_ROUNDS > values.NUM_ROUNDS) {
    return "Minimum rounds cannot exceed total rounds.";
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
