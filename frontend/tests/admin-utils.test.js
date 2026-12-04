import assert from "node:assert/strict";
import { test } from "node:test";
import {
  getModelReviewStatus, isSensitiveSetting, readParticipantCodes,
  validateAdminSettings, writeParticipantCodes,
} from "../src/pages/adminUtils.js";

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.get(key) ?? null; }
  setItem(key, value) { this.values.set(key, String(value)); }
}

test("training settings validation enforces backend numeric bounds and client relationships", () => {
  assert.match(validateAdminSettings({ NUM_ROUNDS: 501 }), /1 to 500/);
  assert.match(validateAdminSettings({ MIN_CLIENTS: 4, TARGET_CLIENTS: 3 }), /cannot exceed/);
  assert.match(validateAdminSettings({ DP_EPSILON: 0 }), /greater than 0/);
  assert.match(validateAdminSettings({ TRAIN_RATIO: 0.8, VALIDATION_RATIO: 0.15, TEST_RATIO: 0.15 }), /sum to 1/);
  assert.match(validateAdminSettings({ RUN_ID: "../outside" }), /safe identifier/);
  assert.match(validateAdminSettings({ DP_ACCOUNTANT: "unknown" }), /accountant/);
  assert.equal(validateAdminSettings({ NUM_ROUNDS: 20, MIN_CLIENTS: 1, TARGET_CLIENTS: 1, DP_EPSILON: 0.000001 }), "");
  assert.equal(validateAdminSettings({
    TRAINING_MODE: "warm_start",
    RUN_ID: "FL-A-20261202-04",
    TRAIN_RATIO: 0.7,
    VALIDATION_RATIO: 0.15,
    TEST_RATIO: 0.15,
    NUM_ROUNDS: 10,
    MIN_ROUNDS: 5,
    TARGET_CLIENTS: 3,
    MIN_CLIENTS: 2,
    DP_DELTA: 1e-5,
    DP_ACCOUNTANT: "prv",
  }), "");
});

test("settings rendering can suppress sensitive configuration keys", () => {
  assert.equal(isSensitiveSetting("AGENT_TOKEN"), true);
  assert.equal(isSensitiveSetting("DATABASE_PASSWORD"), true);
  assert.equal(isSensitiveSetting("NUM_ROUNDS"), false);
});

test("model update statuses distinguish approved, rejected and unreviewed records", () => {
  assert.equal(getModelReviewStatus("Approved"), "Approved");
  assert.equal(getModelReviewStatus("Rejected"), "Rejected");
  assert.equal(getModelReviewStatus("Received"), "Unreviewed");
  assert.equal(getModelReviewStatus("Escalated"), "Backend status: Escalated");
});

test("participant selections are unique and remain scoped to browser session storage", () => {
  const storage = new MemoryStorage();
  writeParticipantCodes(["HOSP_A", "HOSP_A", "HOSP_B"], storage);
  assert.deepEqual(readParticipantCodes(storage), ["HOSP_A", "HOSP_B"]);
});
