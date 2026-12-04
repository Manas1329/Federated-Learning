import { useEffect, useRef, useState } from "react";
import { api, getWebSocketUrl } from "../services/api";
import { appendSocketMessage } from "../utils/liveSocketMessages.js";

export function useLiveSocket(path, enabled = true) {
  const [status, setStatus] = useState(enabled ? "connecting" : "standby");
  const [messages, setMessages] = useState([]);
  const [error, setError] = useState("");
  const socketRef = useRef(null);

  useEffect(() => {
    if (!enabled || !path) {
      setStatus("standby");
      return undefined;
    }

    let active = true;
    let retryTimer;
    let retryCount = 0;
    const open = async () => {
      if (!active) return;
      setStatus(retryCount ? "reconnecting" : "connecting");
      try {
        const { ticket } = await api.issueWsTicket();
        if (!active) return;
        const socket = new WebSocket(getWebSocketUrl(path, ticket));
        socketRef.current = socket;
        socket.onopen = () => {
          if (!active) return;
          retryCount = 0;
          setStatus("connected");
          setError("");
        };
        socket.onmessage = (event) => {
          if (!active) return;
          try {
            const message = JSON.parse(event.data);
            setMessages((current) => appendSocketMessage(current, message));
          } catch {
            setMessages((current) => appendSocketMessage(current, { type: "raw", line: event.data }));
          }
        };
        socket.onerror = () => {
          if (active) setError("Live connection encountered an error.");
        };
        socket.onclose = () => {
          if (!active) return;
          setStatus("reconnecting");
          retryCount += 1;
          retryTimer = window.setTimeout(open, Math.min(1000 * (2 ** Math.min(retryCount, 5)), 30000));
        };
      } catch (reason) {
        if (!active) return;
        setError(reason.message || "Unable to establish live connection.");
        setStatus("reconnecting");
        retryCount += 1;
        retryTimer = window.setTimeout(open, Math.min(1000 * (2 ** Math.min(retryCount, 5)), 30000));
      }
    };

    setMessages([]);
    open();
    return () => {
      active = false;
      window.clearTimeout(retryTimer);
      if (socketRef.current) {
        socketRef.current.onclose = null;
        socketRef.current.close();
        socketRef.current = null;
      }
    };
  }, [path, enabled]);

  const send = (payload) => {
    if (socketRef.current?.readyState !== WebSocket.OPEN) {
      throw new Error("Live connection is not open.");
    }
    socketRef.current.send(JSON.stringify(payload));
  };

  return { status, messages, error, send };
}
