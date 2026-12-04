import { useState } from "react";

export function useAction() {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const run = async (action, successText) => {
    setBusy(true);
    setMessage("");
    setError("");
    try {
      const result = await action();
      if (result?.success === false) {
        throw new Error(result.message || "The backend did not complete the action.");
      }
      setMessage(result?.message || successText || "Action completed.");
      return result;
    } catch (reason) {
      setError(reason.message || "Action failed.");
      return null;
    } finally {
      setBusy(false);
    }
  };
  return { busy, message, error, run };
}
