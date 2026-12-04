import assert from "node:assert/strict";
import test from "node:test";
import { appendSocketMessage } from "../src/utils/liveSocketMessages.js";

test("a reconnecting process history replaces stale history and log messages for that process", () => {
  const firstHistory = { type: "process_history", process_id: "proc-a", logs: ["one"] };
  const liveLog = { type: "process_log", process_id: "proc-a", timestamp: "t1", line: "two" };
  const otherProcess = { type: "process_log", process_id: "proc-b", timestamp: "t2", line: "private" };
  const nextHistory = { type: "process_history", process_id: "proc-a", logs: ["one", "two"] };

  const beforeReconnect = [firstHistory, liveLog, otherProcess];
  const afterReconnect = appendSocketMessage(beforeReconnect, nextHistory);

  assert.deepEqual(afterReconnect, [otherProcess, nextHistory]);
});

test("duplicate timestamped process messages are ignored", () => {
  const message = {
    type: "process_log",
    process_id: "proc-a",
    timestamp: "2025-01-01T00:00:00Z",
    line: "round complete",
  };
  const current = [message];

  assert.equal(appendSocketMessage(current, { ...message }), current);
});

test("socket message history remains capped", () => {
  const current = Array.from({ length: 3 }, (_, index) => ({ type: "raw", line: String(index) }));

  assert.deepEqual(appendSocketMessage(current, { type: "raw", line: "3" }, 3), [
    { type: "raw", line: "1" },
    { type: "raw", line: "2" },
    { type: "raw", line: "3" },
  ]);
});
