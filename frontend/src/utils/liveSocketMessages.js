export function appendSocketMessage(current, message, limit = 300) {
  let retained = current;
  if (message.type === "process_history" && message.process_id) {
    retained = current.filter((entry) =>
      entry.process_id !== message.process_id
      || !["process_history", "process_log", "process_status"].includes(entry.type),
    );
  } else if (["process_log", "process_status"].includes(message.type) && message.timestamp) {
    const duplicate = current.some((entry) =>
      entry.type === message.type
      && entry.process_id === message.process_id
      && entry.timestamp === message.timestamp
      && entry.line === message.line
      && entry.status === message.status,
    );
    if (duplicate) return current;
  }
  return [...retained.slice(-(limit - 1)), message].slice(-limit);
}
