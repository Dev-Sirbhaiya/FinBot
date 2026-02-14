"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getAnalysis, startAnalysis } from "@/lib/api";

export interface ProgressEvent {
  task_id: string;
  event_type: string;
  status: string;
  progress_pct: number;
  message: string;
  agent_name?: string;
  timestamp: string;
}

export function useAnalysis() {
  const [taskId, setTaskId] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("idle");
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [events, setEvents] = useState<ProgressEvent[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, []);

  const start = useCallback(
    async (ticker: string, options?: { depth?: string; enable_ml?: boolean; enable_rl_validation?: boolean }) => {
      setError(null);
      setResult(null);
      setEvents([]);
      setStatus("starting");
      setProgress(0);

      try {
        const task = await startAnalysis({ ticker, ...options });
        setTaskId(task.task_id);
        setStatus(task.status);

        // Close existing WebSocket before opening new one
        if (wsRef.current) {
          wsRef.current.close();
          wsRef.current = null;
        }
        if (pollRef.current) {
          clearInterval(pollRef.current);
          pollRef.current = null;
        }

        // Connect WebSocket for real-time updates
        const apiBase = process.env.NEXT_PUBLIC_API_URL || "";
        let wsUrl: string;
        if (apiBase && apiBase.startsWith("http")) {
          wsUrl = apiBase.replace(/^http/, "ws") + task.websocket_url;
        } else {
          const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
          wsUrl = `${wsProtocol}//${window.location.host}${task.websocket_url}`;
        }
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;

        ws.onmessage = (event) => {
          const data = JSON.parse(event.data);
          if (data.type === "ping") return;

          const progressEvent = data as ProgressEvent;
          setEvents((prev) => [...prev, progressEvent]);
          setStatus(progressEvent.status);
          setProgress(progressEvent.progress_pct);
          setMessage(progressEvent.message);

          if (
            progressEvent.status === "COMPLETED" ||
            progressEvent.status === "FAILED"
          ) {
            ws.close();
            // Fetch full result
            getAnalysis(task.task_id)
              .then((r) => setResult(r))
              .catch((e) => setError(e.message));
          }
        };

        ws.onerror = () => {
          // Fallback to polling
          pollForResult(task.task_id);
        };

        ws.onclose = () => {
          wsRef.current = null;
        };
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to start analysis");
        setStatus("error");
      } finally {
        // H25: Guarantee progress is never stuck in a non-terminal state
        // if start throws after partial setup.
        setStatus((cur) => (cur === "starting" ? "error" : cur));
      }
    },
    []
  );

  const pollForResult = useCallback(async (id: string) => {
    if (pollRef.current) clearInterval(pollRef.current);
    const poll = setInterval(async () => {
      try {
        const data = await getAnalysis(id);
        const s = (data as Record<string, unknown>).status as string;
        setStatus(s);
        if (s === "COMPLETED" || s === "FAILED") {
          clearInterval(poll);
          pollRef.current = null;
          setResult(data);
        }
      } catch {
        clearInterval(poll);
        pollRef.current = null;
      }
    }, 3000);
    pollRef.current = poll;
  }, []);

  const cancel = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setStatus("idle");
  }, []);

  return {
    taskId,
    status,
    progress,
    message,
    result,
    error,
    events,
    start,
    cancel,
  };
}
