"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";

const API_KEY_STORAGE = "ska_api_key";
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8080";

type Citation = {
  marker?: number | null;
  document_id: string;
  title: string;
  section_id?: string | null;
  version?: number | null;
};

type AskResponse = {
  answer: string;
  citations: Citation[];
  refusal_status: string;
  status?: string;
  conversation_id?: string | null;
  error?: string;
};

type ChatMessage = {
  role: "user" | "assistant";
  text: string;
  citations?: Citation[];
};

export default function HomePage() {
  const [apiKey, setApiKey] = useState("");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const stored = sessionStorage.getItem(API_KEY_STORAGE);
    if (stored) setApiKey(stored);
  }, []);

  const saveKey = useCallback((value: string) => {
    setApiKey(value);
    if (value.trim()) sessionStorage.setItem(API_KEY_STORAGE, value.trim());
    else sessionStorage.removeItem(API_KEY_STORAGE);
  }, []);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const question = input.trim();
    if (!question || loading) return;
    if (!apiKey.trim()) {
      setError("Enter your API key above (Bearer ska_…).");
      return;
    }

    setError(null);
    setLoading(true);
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: question }]);

    try {
      const body: { question: string; conversation_id?: string } = { question };
      if (conversationId) body.conversation_id = conversationId;

      const response = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey.trim()}`,
        },
        body: JSON.stringify(body),
      });

      const data = (await response.json()) as AskResponse;
      if (!response.ok) {
        throw new Error(data.error ?? `Request failed (${response.status})`);
      }

      if (data.conversation_id) setConversationId(data.conversation_id);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          citations: data.citations ?? [],
        },
      ]);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Something went wrong";
      setError(message);
      setMessages((prev) => [...prev, { role: "assistant", text: `Error: ${message}` }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <header>
        <h1>Secure Knowledge Assistant</h1>
        <p>
          Questions call <code>POST /ask</code> on {API_URL}. Your API key stays in this browser tab
          only (session storage).
        </p>
      </header>

      <section className="settings" aria-label="API settings">
        <label htmlFor="api-key">API key</label>
        <input
          id="api-key"
          type="password"
          autoComplete="off"
          placeholder="ska_…"
          value={apiKey}
          onChange={(e) => saveKey(e.target.value)}
        />
      </section>

      <section className="messages" aria-live="polite">
        {messages.length === 0 ? (
          <p className="empty">Ask a question about your authorized documents.</p>
        ) : (
          messages.map((msg, index) => (
            <div key={index} className={`bubble ${msg.role}`}>
              {msg.text}
              {msg.citations && msg.citations.length > 0 ? (
                <CitationList className="citations" citations={msg.citations} />
              ) : null}
            </div>
          ))
        )}
      </section>

      {error ? <p className="error">{error}</p> : null}

      <form className="composer" onSubmit={onSubmit}>
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Your question…"
          disabled={loading}
          rows={3}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          {loading ? "Sending…" : "Send"}
        </button>
      </form>
    </main>
  );
}

function CitationList({ citations, className }: { citations: Citation[]; className: string }) {
  return (
    <ul className={className}>
      {citations.map((c, i) => (
        <li key={i}>
          [{c.marker ?? i + 1}] {c.title} — {c.document_id}
          {c.section_id ? ` / ${c.section_id}` : ""}
          {c.version != null ? ` (v${c.version})` : ""}
        </li>
      ))}
    </ul>
  );
}