/* REST + SSE client. Single place where the frontend talks to the backend. */

async function request(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  let payload = null;
  try { payload = await response.json(); } catch { /* non-JSON error body */ }
  if (!response.ok) {
    throw new Error((payload && payload.detail) || `${method} ${path} → ${response.status}`);
  }
  return payload;
}

export const api = {
  get: (path) => request("GET", path),
  post: (path, body) => request("POST", path, body ?? {}),
  put: (path, body) => request("PUT", path, body),
  patch: (path, body) => request("PATCH", path, body),
  delete: (path) => request("DELETE", path),
};

/**
 * Server-Sent Events over fetch (works with POST-less GET endpoints and gives
 * us Last-Event-ID-style replay via `sinceSeq`). Returns {close()}.
 *
 * The backend emits frames built by events.Event.to_sse():
 *   id: <seq>\n event: message\ndata: <json>\n\n
 */
export function sseConnect({ url, sinceSeq = 0, onEvent, onError, signal }) {
  const controller = new AbortController();
  const actualSignal = signal ?? controller.signal;
  const fullUrl = sinceSeq > 0 ? `${url}${url.includes("?") ? "&" : "?"}since_seq=${sinceSeq}` : url;

  (async () => {
    try {
      const response = await fetch(fullUrl, {
        headers: { Accept: "text/event-stream", "Cache-Control": "no-cache" },
        signal: actualSignal,
      });
      if (!response.ok || !response.body) {
        throw new Error(`SSE ${response.status}`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      const dispatchFrame = (frame) => {
        // One SSE frame: lines until blank line.
        let seq = sinceSeq;
        let data = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("id:")) seq = parseInt(line.slice(3).trim(), 10) || seq;
          else if (line.startsWith("data:")) data += line.slice(5).trim();
        }
        if (!data) return;
        try {
          const parsed = JSON.parse(data);
          parsed.seq = seq;
          onEvent(parsed);
        } catch (e) {
          console.warn("bad SSE payload", e);
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          dispatchFrame(frame);
        }
      }
    } catch (err) {
      if (err.name === "AbortError") return; // deliberate close
      if (onError) onError(err);
    }
  })();

  return { close: () => controller.abort() };
}
