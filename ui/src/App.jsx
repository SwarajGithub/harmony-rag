import { useState } from "react";
import Trace from "./Trace.jsx";

export default function App() {
  const [question, setQuestion] = useState("");
  const [interactive, setInteractive] = useState(false);
  const [topN, setTopN] = useState(3);
  const [reply, setReply] = useState("");
  const [steps, setSteps] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);

  async function ask(body, keepSteps) {
    setRunning(true);
    setError("");
    setResult(null);
    if (!keepSteps) setSteps([]);
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.error || `Request failed (${response.status})`);
      }
      await readStream(response, setSteps, setResult);
    } catch (exc) {
      setError(exc.message || "The request failed.");
    } finally {
      setRunning(false);
    }
  }

  async function onSubmit(event) {
    event.preventDefault();
    const text = question.trim();
    if (!text || running) return;
    setReply("");
    await ask({ question: text, top_n: Number(topN) || 3, interactive }, false);
  }

  async function onAnswer(event) {
    event.preventDefault();
    const note = reply.trim();
    if (!note || running || !result?.thread_id) return;
    const threadId = result.thread_id;
    setReply("");
    await ask({ thread_id: threadId, user_answer: note }, true);
  }

  return (
    <main className="page">
      <header className="mast">
        <p className="eyebrow">Conflict-aware retrieval</p>
        <h1>Harmony RAG</h1>
        <p className="lede">
          Ask one question and choose how many documents to retrieve.
          Each step stays on screen: documents fetched, entities, tools called, the rerank, the conflict check, and any follow-up pass.
          Interactive asks one question at the end, and your answer starts another pass. Non-interactive stops with the documents.
        </p>
      </header>

      <form className="ask" onSubmit={onSubmit}>
        <label htmlFor="question">Question</label>
        <textarea
          id="question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) onSubmit(event);
          }}
          rows={4}
          placeholder="What are the requirements for consumer protection when using AI in the neighbouring state?"
        />
        <fieldset className="choices">
          <legend>Mode</legend>
          <label>
            <input
              type="radio"
              name="mode"
              checked={!interactive}
              onChange={() => setInteractive(false)}
            />
            Non-interactive
          </label>
          <label>
            <input
              type="radio"
              name="mode"
              checked={interactive}
              onChange={() => setInteractive(true)}
            />
            Interactive
          </label>
        </fieldset>
        <label className="topn" htmlFor="top-n">
          Top n
          <input
            id="top-n"
            type="number"
            min={1}
            max={20}
            value={topN}
            onChange={(event) => setTopN(event.target.value)}
          />
        </label>
        <div className="ask-row">
          <button type="submit" disabled={running || !question.trim()}>
            {running ? "Running" : "Run"}
          </button>
          <p className="hint">{running ? "Reading the trace as each step finishes." : "Cmd or Ctrl + Enter also runs."}</p>
        </div>
      </form>

      {error ? <p className="banner error" role="alert">{error}</p> : null}
      <Trace steps={steps} result={result} running={running} />
      {result?.status === "needs_user" && !running ? (
        <form className="ask clarify" onSubmit={onAnswer}>
          <p>{result.clarification || result.answer}</p>
          <label htmlFor="reply">Your answer</label>
          <textarea
            id="reply"
            rows={3}
            value={reply}
            onChange={(event) => setReply(event.target.value)}
            placeholder="Add the detail the next search should use."
          />
          <button type="submit" disabled={!reply.trim()}>Send answer</button>
        </form>
      ) : null}
    </main>
  );
}

async function readStream(response, setSteps, setResult) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) applyMessage(line, setSteps, setResult);
    if (done) {
      if (buffer.trim()) applyMessage(buffer, setSteps, setResult);
      break;
    }
  }
}

function applyMessage(line, setSteps, setResult) {
  if (!line.trim()) return;
  const message = JSON.parse(line);
  if (message.type === "step") setSteps((current) => [...current, message.step]);
  if (message.type === "result") setResult(message);
  if (message.type === "error") throw new Error(message.error || "Pipeline failed");
}
