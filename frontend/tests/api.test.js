import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { api, getStoredToken, getWebSocketUrl, setStoredToken } from "../src/services/api.js";

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.get(key) ?? null; }
  setItem(key, value) { this.values.set(key, String(value)); }
  removeItem(key) { this.values.delete(key); }
}

beforeEach(() => {
  globalThis.localStorage = new MemoryStorage();
  globalThis.window = {
    location: { protocol: "https:", host: "frontend.example" },
    unauthorizedEvents: 0,
    dispatchEvent() { this.unauthorizedEvents += 1; },
  };
});

test("authenticated API requests attach the current bearer token", async () => {
  setStoredToken("signed-user-token");
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ username: "admin", role: "admin" }),
    };
  };

  const result = await api.me();

  assert.equal(result.role, "admin");
  assert.equal(captured.path, "/api/auth/me");
  assert.equal(captured.options.headers.get("Authorization"), "Bearer signed-user-token");
}
);

test("unauthorized responses clear the session token and notify auth state", async () => {
  setStoredToken("expired-token");
  globalThis.fetch = async () => ({
    ok: false,
    status: 401,
    headers: { get: () => "application/json" },
    json: async () => ({ detail: "Session expired" }),
  });

  await assert.rejects(api.me(), /Session expired/);
  assert.equal(getStoredToken(), null);
  assert.equal(window.unauthorizedEvents, 1);
});

test("agent provisioning sends the selected hospital and name without persisting the returned token", async () => {
  setStoredToken("signed-user-token");
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ agent_id: 8, plaintext_token: "one-time-test-token" }),
    };
  };

  const result = await api.provisionAgent(7, "Regional Node");

  assert.equal(new URL(`http://localhost${captured.path}`).searchParams.get("hospital_id"), "7");
  assert.equal(new URL(`http://localhost${captured.path}`).searchParams.get("agent_name"), "Regional Node");
  assert.equal(captured.options.method, "POST");
  assert.equal(captured.options.body, undefined);
  assert.equal(result.plaintext_token, "one-time-test-token");
  assert.equal(getStoredToken(), "signed-user-token");
});

test("agent revocation uses the admin route and returns backend response", async () => {
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ success: true, agent_id: 8, status: "revoked" }),
    };
  };

  const result = await api.revokeAgent(8);

  assert.equal(captured.path, "/api/admin/agents/8/revoke");
  assert.equal(captured.options.method, "POST");
  assert.equal(result.status, "revoked");
});

test("hospital deletion uses the admin DELETE endpoint", async () => {
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ success: true, hospital_id: 12 }),
    };
  };

  const result = await api.deleteHospital(12);

  assert.equal(captured.path, "/api/admin/hospitals/12");
  assert.equal(captured.options.method, "DELETE");
  assert.equal(result.hospital_id, 12);
});

test("admin workspace result previews use the role-protected workspace view endpoint", async () => {
  let captured;
  globalThis.fetch = async (path) => {
    captured = path;
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ type: "text", content: "actual result content" }),
    };
  };

  const result = await api.adminWorkspaceView("experiments", "run-1/summary.json");

  const url = new URL(`http://localhost${captured}`);
  assert.equal(url.pathname, "/api/admin/workspace/view");
  assert.equal(url.searchParams.get("root_key"), "experiments");
  assert.equal(url.searchParams.get("rel_path"), "run-1/summary.json");
  assert.equal(result.content, "actual result content");
});

test("hospital profile requests rely on the authenticated backend identity", async () => {
  setStoredToken("signed-user-token");
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({ id: 4, code: "HOSP_A" }),
    };
  };

  const result = await api.hospitalProfile();

  assert.equal(result.code, "HOSP_A");
  assert.equal(captured.path, "/api/hospital/profile");
  assert.equal(captured.path.includes("hospital_id"), false);
  assert.equal(captured.options.headers.get("Authorization"), "Bearer signed-user-token");
});

test("websocket URLs use secure protocol and encode the ticket", () => {
  assert.equal(
    getWebSocketUrl("/ws/admin", "ticket with space"),
    "wss://frontend.example/ws/admin?ticket=ticket+with+space",
  );
});
