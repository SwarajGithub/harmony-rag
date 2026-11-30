import { useLayoutEffect, useRef, useState } from "react";

const LABELS = {
  rag: "Documents fetched",
  extract_entities_from_user_question: "Question entities",
  extract_entities_from_documents: "Document entities",
  get_context: "Tools called",
  rank_document: "Rerank",
  conflict_evaluator: "Conflict evaluator",
  find_conflicts: "Conflict evaluator",
  share_documents: "Final documents",
  increment_iteration: "Next pass",
  enrich_and_fetch_more_documents: "Follow-up question",
  fetch_more_documents: "More documents",
  ask_user: "Question for you",
  initial_retrieval: "Initial retrieval",
  entity_extractor: "Entities",
  nli_conflict_detector: "Conflict check",
  metadata_filter: "Metadata filter",
  loop_init: "Loop setup",
  resolution_loop: "Resolution loop",
  temporal_lookup: "Temporal lookup",
  geography_lookup: "Geography lookup",
  vector_search: "Vector search",
  graph_expand: "Graph expand",
  tool_integrator: "Tool stage",
  mcp: "MCP",
  reranker: "Rerank",
  rubric_scorer: "Rubric",
  appropriateness: "Selection",
  fallback: "Fallback",
  synthesizer: "Answer",
  session: "Session",
  user_feedback: "User feedback",
  top_n: "Top n",
  llm: "Model",
};

const PARTS = [
  ["recency", "Recency"],
  ["authority", "Authority"],
  ["scope_match", "Scope match"],
  ["corroboration", "Corroboration"],
];

export default function Trace({ steps, result, running }) {
  const [panels, setPanels] = useState({ open: true, token: 0 });

  if (!running && steps.length === 0 && !result) {
    return (
      <section className="empty">
        <h2>What you will see</h2>
        <ol>
          <li>Documents fetched for the question, then any later pass that keeps the earlier set.</li>
          <li>Entities extracted from the question and from those documents.</li>
          <li>Tools called for context, and the reranked documents.</li>
          <li>The conflict decision, the final documents, and one question at the end. Your answer starts another pass.</li>
        </ol>
      </section>
    );
  }

  const groups = groupSteps(steps);

  function setAll(open) {
    setPanels((current) => ({ open, token: current.token + 1 }));
  }

  return (
    <div className="trace">
      <section className="steps" aria-label="Pipeline steps">
        <div className="section-head">
          <h2>Steps</h2>
          <div className="section-actions">
            <button type="button" className="ghost" onClick={() => setAll(true)}>Expand all</button>
            <button type="button" className="ghost" onClick={() => setAll(false)}>Shrink all</button>
            <span>{steps.length} recorded{running ? " so far" : ""}</span>
          </div>
        </div>
        <ol className="timeline">
          {groups.map((group) =>
            group.type === "loop" ? (
              <li key={`loop-${group.iteration}-${group.steps[0].seq}`} className="loop">
                <h3>Iteration {group.iteration}</h3>
                <ol>
                  {group.steps.map((step) => (
                    <Step key={step.seq} step={step} panels={panels} />
                  ))}
                </ol>
              </li>
            ) : (
              <Step key={group.step.seq} step={group.step} panels={panels} />
            ),
          )}
        </ol>
      </section>
      {result ? <Outcome result={result} steps={steps} panels={panels} /> : null}
    </div>
  );
}

function Reasoning({ panels, summary, children }) {
  const ref = useRef(null);
  useLayoutEffect(() => {
    if (ref.current) ref.current.open = panels.open;
  }, [panels]);
  return (
    <details className="reasoning" ref={ref}>
      <summary>{summary}</summary>
      {children}
    </details>
  );
}

function textOf(value) {
  if (value == null || value === false) return "";
  if (typeof value === "string" || typeof value === "number") return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function Step({ step, panels }) {
  const chips = chipsFor(step);
  const branch = branchFor(step);
  return (
    <li className={`step kind-${step.kind || "decision"}`}>
      <div className="step-top">
        <span className="seq">{step.seq}</span>
        <span className="kind">{step.kind}</span>
        <strong>{LABELS[step.stage] || step.stage}</strong>
        <span className="action">{step.action}</span>
      </div>
      <Reasoning panels={panels} summary="Reasoning">
        <p className="why">{textOf(step.why)}</p>
        {branch ? <p className="branch">{branch}</p> : null}
        {chips.length > 0 ? (
          <div className="chips">
            {chips.map((chip) => (
              <span key={chip.label + chip.value} className="chip">
                <em>{chip.label}</em> {chip.value}
              </span>
            ))}
          </div>
        ) : null}
        {Array.isArray(step.documents) && step.documents.length > 0 ? (
          <ul className="doc-mini">
            {step.documents.map((doc, index) => (
              <li key={`${doc.doc_id}-${index}`}>
                <code>{textOf(doc.doc_id)}</code>
                <span>{doc.fetch_route?.method || doc.retrieval_method || "fetched"}</span>
                <span>{textOf(doc.fetch_route?.reason)}</span>
                {doc.decision?.kept === false ? <span className="rejected">Rejected: {textOf(doc.decision.why)}</span> : null}
                {doc.excerpt ? <p className="excerpt">{textOf(doc.excerpt)}</p> : null}
              </li>
            ))}
          </ul>
        ) : null}
        <CallOutput detail={step.detail} />
        <Failures detail={step.detail} />
      </Reasoning>
    </li>
  );
}

function CallOutput({ detail }) {
  if (!detail || (detail.output == null && detail.prompt == null)) return null;
  return (
    <div className="call-output">
      {detail.prompt != null ? (
        <details className="prompt">
          <summary>Prompt</summary>
          <pre>{formatOutput(detail.prompt)}</pre>
        </details>
      ) : null}
      {detail.output != null ? (
        <>
          <p className="output-label">Output</p>
          <pre className="output">{formatOutput(detail.output)}</pre>
        </>
      ) : null}
    </div>
  );
}

function Failures({ detail }) {
  const errors = [
    ...(detail?.errors || []),
    ...(detail?.failures || []),
  ].filter(Boolean);
  if (errors.length === 0) return null;
  return (
    <ul className="failures">
      {errors.map((error) => (
        <li key={error}>{error}</li>
      ))}
    </ul>
  );
}

function documentsFor(result, steps) {
  const returned = Array.isArray(result.documents) ? result.documents : [];
  const source = returned.length
    ? returned
    : [...(steps || [])].reverse().find((step) => Array.isArray(step.documents) && step.documents.length)?.documents || [];
  return [...source].sort((a, b) => rankOf(b) - rankOf(a));
}

function Outcome({ result, steps, panels }) {
  const answer = narrative(result.answer || "");
  const documents = documentsFor(result, steps);
  const status = documents.length && result.status === "no_documents" ? "answered" : result.status;
  return (
    <section className="outcome" aria-label="Final outcome">
      <div className="section-head">
        <h2>Outcome</h2>
        <span className={`status status-${status}`}>{status === "needs_user" ? "needs your answer" : status}</span>
      </div>
      {result.stop_reason ? <p className="stop">{result.stop_reason}</p> : null}
      {answer ? <article className="answer">{answer}</article> : null}
      {documents.length > 0 ? (
      <>
      <h3>Documents ({documents.length}{result.top_n ? `, top ${result.top_n}` : ""})</h3>
      <div className="doc-grid">
        {documents.map((doc, index) => (
          <article key={`${doc.doc_id}-${index}`} className="doc-card">
            <header>
              <code>{textOf(doc.doc_id)}</code>
              <strong>{confidenceText(doc)}</strong>
            </header>
            <p className="citation">{textOf(doc.citation)}</p>
            <p className="route">Similarity {scoreText(doc.retrieval_score)} · Rerank {scoreText(doc.rerank_score)}</p>
            <div className="bar" aria-hidden="true">
              <span style={{ width: `${Math.max(0, Math.min(100, confidenceOf(doc)))}%` }} />
            </div>
            <p className="route">
              Fetched by {doc.fetch_route?.method || "unknown"} because {textOf(doc.fetch_route?.reason) || "no reason was recorded"}.
            </p>
            {doc.decision?.kept === false ? (
              <p className="rejected">Not considered: {textOf(doc.decision.why)}</p>
            ) : doc.decision?.why ? (
              <p className="route">{textOf(doc.decision.why)}</p>
            ) : null}
            <Reasoning panels={panels} summary="Score reasoning">
              <dl className="parts">
                <div>
                  <dt>Similarity</dt>
                  <dd>{scoreText(doc.decision?.similarity ?? doc.retrieval_score)}</dd>
                </div>
                <div>
                  <dt>Rerank</dt>
                  <dd>{scoreText(doc.decision?.reason_confidence?.rerank ?? doc.rerank_score)}</dd>
                </div>
                {PARTS.map(([key, label]) => (
                  <div key={key}>
                    <dt>{label}</dt>
                    <dd>
                      {scoreText(doc.weight_parts?.[key] ?? doc.decision?.reason_confidence?.[key === "scope_match" ? "scope" : key])}
                      {doc.weight_parts?.[`${key}_source`] ? ` · ${doc.weight_parts[`${key}_source`]}` : ""}
                      {doc.weight_parts?.[`${key}_why`] ? ` · ${doc.weight_parts[`${key}_why`]}` : ""}
                    </dd>
                  </div>
                ))}
              </dl>
            </Reasoning>
            {doc.excerpt ? <p className="excerpt">{textOf(doc.excerpt)}</p> : null}
          </article>
        ))}
      </div>
      </>
      ) : <p className="stop">No documents were returned.</p>}
    </section>
  );
}

function groupSteps(steps) {
  const groups = [];
  let loop = null;
  for (const step of steps) {
    const iteration = Number(step.detail?.iteration || 0);
    if (iteration > 0) {
      if (!loop || loop.iteration !== iteration) {
        loop = { type: "loop", iteration, steps: [step] };
        groups.push(loop);
      } else {
        loop.steps.push(step);
      }
      continue;
    }
    loop = null;
    groups.push({ type: "step", step });
  }
  return groups;
}

function chipsFor(step) {
  const detail = step.detail || {};
  const chips = [];
  addList(chips, "Extracted", detail.entities);
  addList(chips, "Tool", detail.tools);
  addList(chips, "Geography", detail.geographies);
  addList(chips, "Organization", detail.organizations);
  addList(chips, "Time", detail.timestamps);
  addList(chips, "Visited", detail.visited_entities);
  if (detail.purpose) chips.push({ label: "Asked", value: String(detail.purpose) });
  if (detail.query) chips.push({ label: "Query", value: textOf(detail.query) });
  if (detail.tool) chips.push({ label: "Tool", value: String(detail.tool) });
  if (detail.source) chips.push({ label: "Source", value: String(detail.source) });
  if (detail.classification) chips.push({ label: "Class", value: String(detail.classification) });
  if (detail.delta !== undefined && detail.delta !== null) chips.push({ label: "Delta", value: String(detail.delta) });
  return chips;
}

function addList(chips, label, values) {
  if (!Array.isArray(values)) return;
  for (const value of values) {
    if (value) chips.push({ label, value: String(value) });
  }
}

function branchFor(step) {
  const detail = step.detail || {};
  if (step.stage === "ask_user" && step.action === "asked") {
    return "Branch: the run is paused. Your answer goes to the model, which starts another retrieval pass.";
  }
  if ((step.stage === "conflict_evaluator" || step.stage === "find_conflicts") && typeof detail.has_contradiction === "boolean") {
    return detail.has_contradiction
      ? "Branch: a conflict was found, so another retrieval pass starts until retries run out."
      : "Branch: no conflict, so no further pass is needed. The ranked documents are returned.";
  }
  if (step.stage === "increment_iteration") {
    return `Branch: retry ${detail.iteration} of ${detail.max_retries}.`;
  }
  if (step.stage === "nli_conflict_detector" && typeof detail.has_contradiction === "boolean") {
    return detail.has_contradiction
      ? "Branch: contradiction detected, so the metadata filter runs."
      : "Branch: no contradiction, so the pipeline synthesizes from the retrieved documents.";
  }
  if (step.stage === "metadata_filter" && typeof detail.resolved === "boolean") {
    return detail.resolved
      ? `Branch: metadata resolved the conflict (${detail.classification || "unclassified"}).`
      : `Branch: metadata left a conflict (${detail.classification || "unclassified"}), so the resolution loop starts.`;
  }
  if (step.stage === "tool_integrator" && typeof detail.succeeded === "boolean") {
    return detail.succeeded
      ? "Branch: the tool calls succeeded."
      : "Branch: the tool calls failed, so the fallback path runs.";
  }
  if (step.stage === "loop_init") {
    return `Branch: static threshold ${detail.threshold ?? 25}, at most ${detail.max_iter ?? 3} iterations.`;
  }
  return "";
}

function weightOf(doc) {
  return typeof doc.weight === "number" ? doc.weight : -1;
}

function confidenceOf(doc) {
  const confidence = doc.decision?.confidence;
  return typeof confidence === "number" ? confidence : weightOf(doc);
}

function rankOf(doc) {
  return confidenceOf(doc);
}

function confidenceText(doc) {
  const confidence = doc.decision?.confidence;
  if (typeof confidence === "number") return `${confidence.toFixed(0)} confidence`;
  return formatWeight(doc.weight);
}

function formatWeight(weight) {
  return typeof weight === "number" ? weight.toFixed(1) : "unscored";
}

function scoreText(value) {
  return typeof value === "number" ? value.toFixed(1) : "none";
}

function formatOutput(value) {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function narrative(answer) {
  const marker = "\n\nProvenance\n";
  const index = answer.indexOf(marker);
  return (index === -1 ? answer : answer.slice(0, index)).trim();
}
