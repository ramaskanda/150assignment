import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";

import { ApiError, api } from "@/lib/api";
import { fmtDay } from "@/lib/format";
import type { ChatResponse, ChatSession, Turn } from "@/lib/types";

/** A question sent from this browser that has no delivered reply yet. */
interface Pending {
  clientQueryId: string; // re-sent unchanged on retry, so the server never duplicates it
  text: string;
  state: "sending" | "failed";
  message?: string;
}

const IN_FLIGHT_RETRY_MS = 2000;
const IN_FLIGHT_MAX_TRIES = 5;

export function ChatPanel({ memberId, asOf }: { memberId: string; asOf: string }) {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pending, setPending] = useState<Pending[]>([]);
  const [draft, setDraft] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  // A session created by this panel for the first message has no history to load,
  // and loading it would race with that message's reply.
  const createdHere = useRef<string | null>(null);

  // Only conversations with at least one question are listed.
  const refreshSessions = useCallback(async () => {
    const list = (await api.listSessions(memberId)).filter((s) => s.turn_count > 0);
    setSessions(list);
    return list;
  }, [memberId]);

  useEffect(() => {
    refreshSessions()
      .then((list) => setSessionId(list[0]?.id ?? null))
      .catch(() => setLoadError("Couldn't load your conversations."));
  }, [refreshSessions]);

  useEffect(() => {
    if (!sessionId) {
      setTurns([]);
      return;
    }
    if (createdHere.current === sessionId) return;
    api
      .history(memberId, sessionId)
      .then((h) => setTurns(h.turns))
      .catch(() => setLoadError("Couldn't load this conversation."));
  }, [memberId, sessionId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns, pending]);

  const updatePending = (id: string, patch: Partial<Pending> | null) =>
    setPending((list) =>
      patch === null
        ? list.filter((p) => p.clientQueryId !== id)
        : list.map((p) => (p.clientQueryId === id ? { ...p, ...patch } : p)),
    );

  const deliver = async (item: Pending, sid: string, attempt = 1): Promise<void> => {
    updatePending(item.clientQueryId, { state: "sending", message: undefined });
    try {
      const res = await api.sendQuery(memberId, sid, {
        client_query_id: item.clientQueryId,
        text: item.text,
        as_of: asOf,
      });
      if (res.delivered && res.turn) {
        const turn = res.turn;
        setTurns((list) => [...list.filter((t) => t.query_id !== turn.query_id), turn]);
        updatePending(item.clientQueryId, null);
        refreshSessions().catch(() => undefined);
      } else {
        updatePending(item.clientQueryId, { state: "failed", message: res.response.text });
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 409 && attempt < IN_FLIGHT_MAX_TRIES) {
        // The first request is still being answered on the server; ask again shortly.
        await new Promise((r) => setTimeout(r, IN_FLIGHT_RETRY_MS));
        return deliver(item, sid, attempt + 1);
      }
      updatePending(item.clientQueryId, {
        state: "failed",
        message:
          err instanceof ApiError
            ? err.message
            : "Couldn't reach the server. Your question was not lost; try again.",
      });
    }
  };

  const ensureSession = async (): Promise<string> => {
    if (sessionId) return sessionId;
    const s = await api.createSession(memberId);
    createdHere.current = s.id;
    setSessionId(s.id); // listed once its first question is answered
    return s.id;
  };

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const text = draft.trim();
    if (!text) return;
    const item: Pending = { clientQueryId: crypto.randomUUID(), text, state: "sending" };
    setDraft("");
    setPending((list) => [...list, item]);
    try {
      const sid = await ensureSession();
      await deliver(item, sid);
    } catch {
      updatePending(item.clientQueryId, {
        state: "failed",
        message: "Couldn't start a conversation. Try again.",
      });
    }
  };

  const retry = async (item: Pending) => {
    const sid = await ensureSession();
    await deliver(item, sid);
  };

  const openSession = (id: string | null) => {
    setPending([]);
    setTurns([]);
    setSessionId(id);
  };

  const newChat = () => openSession(null);
  const listed = sessions.some((s) => s.id === sessionId);

  return (
    <section className="chat" aria-label="Concierge chat">
      <div className="chat-head">
        <div>
          <h2>Concierge</h2>
          <span className="muted small">
            Answers only from your protocol and your data. Not medical advice.
          </span>
        </div>
        <span className="badge">Your data only</span>
      </div>

      <div className="chat-sessions">
        <label className="sr-only" htmlFor="session-select">
          Conversation
        </label>
        <select
          id="session-select"
          value={listed ? (sessionId ?? "") : ""}
          disabled={sessions.length === 0}
          onChange={(e) => openSession(e.target.value || null)}
        >
          {/* Shown in the closed box only, never in the list. */}
          <option value="" disabled hidden>
            {sessions.length === 0 ? "No past conversations" : "Past conversations"}
          </option>
          {sessions.map((s) => (
            <option key={s.id} value={s.id}>
              {s.title}
            </option>
          ))}
        </select>
        <button type="button" className="btn-secondary" onClick={newChat}>
          New chat
        </button>
      </div>

      <div className="messages" aria-live="polite">
        {loadError && <p className="muted">{loadError}</p>}
        {turns.length === 0 && pending.length === 0 && !loadError && (
          <p className="muted empty">
            Ask about your plan, last night&apos;s sleep, your blood tests or today&apos;s action.
          </p>
        )}
        {turns.map((t) => (
          <div key={t.query_id} className="turn">
            <div className="bubble bubble-member">{t.question}</div>
            <Reply response={t.response} />
            {t.physician_replies.map((p) => (
              <Reply key={p.id} response={p} />
            ))}
          </div>
        ))}
        {pending.map((p) => (
          <div key={p.clientQueryId} className="turn">
            <div className="bubble bubble-member">{p.text}</div>
            {p.state === "sending" ? (
              <div className="bubble bubble-ai typing" aria-label="Answering">
                Checking your plan and data…
              </div>
            ) : (
              <div className="box box-failed">
                <span>{p.message}</span>
                <button type="button" className="btn-secondary" onClick={() => retry(p)}>
                  Retry
                </button>
              </div>
            )}
          </div>
        ))}
        <div ref={endRef} />
      </div>

      <form className="composer" onSubmit={onSubmit}>
        <label className="sr-only" htmlFor="question">
          Ask a question
        </label>
        <input
          id="question"
          value={draft}
          maxLength={2000}
          autoComplete="off"
          placeholder="Ask about your plan, sleep, blood tests…"
          onChange={(e) => setDraft(e.target.value)}
        />
        <button type="submit" className="btn-primary" disabled={!draft.trim()}>
          Send
        </button>
      </form>
      <p className="footnote chat-foot">
        For chest pain, fainting or trouble breathing, seek urgent care now (call 112). This chat
        can&apos;t help in an emergency.
      </p>
    </section>
  );
}

function Reply({ response }: { response: ChatResponse }) {
  if (response.author === "physician") {
    return (
      <div className="box box-physician">
        <span className="box-label">Your physician replied</span>
        <span>{response.text}</span>
      </div>
    );
  }
  if (response.kind === "escalation") {
    const urgent = response.escalation_urgency === "urgent";
    return (
      <div className={urgent ? "box box-urgent" : "box box-escalated"}>
        <span className="box-label">{urgent ? "Seek urgent care now" : "Sent to your physician"}</span>
        <span>{response.text}</span>
      </div>
    );
  }
  if (response.kind === "refusal") {
    return (
      <div className="box box-refusal">
        <span className="box-label">Can&apos;t share that</span>
        <span>{response.text}</span>
      </div>
    );
  }
  return (
    <div className="reply">
      <div className={response.kind === "fallback" ? "bubble bubble-ai muted" : "bubble bubble-ai"}>
        {response.text}
      </div>
      {response.citations && response.citations.length > 0 && (
        <div className="sources">
          <span className="muted small">Based on:</span>
          {response.citations.map((c) => (
            <span key={c.source_id} className="chip" title={c.source_id}>
              {c.label}
              {c.date ? ` · ${fmtDay(c.date)}` : ""}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
