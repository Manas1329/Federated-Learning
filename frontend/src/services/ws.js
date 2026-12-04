import { api } from "./api";

export async function connectAuthenticatedWs(path, { onMessage, onOpen, onClose, onError }) {
  const { ticket } = await api.issueWsTicket();
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}${path}?ticket=${encodeURIComponent(ticket)}`;
  const ws = new WebSocket(url);

  ws.onopen = () => onOpen && onOpen(ws);
  ws.onclose = (ev) => onClose && onClose(ev);
  ws.onerror = (ev) => onError && onError(ev);
  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      onMessage && onMessage(data);
    } catch {
      // ignore non-JSON frames
    }
  };
  return ws;
}

export function createReconnectingWs(path, handlers) {
  let closedManually = false;
  let currentWs = null;
  let retryDelay = 2000;

  const connect = async () => {
    if (closedManually) return;
    try {
      currentWs = await connectAuthenticatedWs(path, {
        ...handlers,
        onOpen: (ws) => {
          retryDelay = 2000;
          handlers.onOpen && handlers.onOpen(ws);
        },
        onClose: (ev) => {
          handlers.onClose && handlers.onClose(ev);
          if (!closedManually) {
            setTimeout(connect, retryDelay);
            retryDelay = Math.min(retryDelay * 1.5, 15000);
          }
        },
      });
    } catch {
      if (!closedManually) {
        setTimeout(connect, retryDelay);
        retryDelay = Math.min(retryDelay * 1.5, 15000);
      }
    }
  };

  connect();
  return () => {
    closedManually = true;
    if (currentWs) currentWs.close();
  };
}
