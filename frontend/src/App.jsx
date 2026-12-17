import React, { useState, useRef, useEffect } from "react";

const SAMPLE_PROMPTS = [
  "Audit our software internships, calculate total annual stipend burn, and summarize by track.",
  "Review my subscriptions in PostgreSQL, calculate annual cost, and suggest how to cut spending by 30%.",
  "Compare our active AI/ML intern stipends against current Indian market averages via web search.",
];

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content:
        "Hello! I am Demo 8 (Autonomous Planner–Executive Agent). Give me a multi-step goal—I will first build a Todo plan on the right, execute each step one by one, and replan dynamically if anything changes.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [planSteps, setPlanSteps] = useState([]);
  const [sessionId] = useState(() => `demo8_${Date.now()}`);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendMessage = async (textToSend) => {
    const q = (textToSend ?? input).trim();
    if (!q || loading) return;

    setInput("");
    setLoading(true);
    setPlanSteps([]);
    setMessages((prev) => [...prev, { role: "user", content: q }]);

    try {
      const apiBase = import.meta.env.BASE_URL.replace(/\/$/, "");
      const res = await fetch(`${apiBase}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, session_id: sessionId }),
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const chunk of lines) {
          if (!chunk.startsWith("data: ")) continue;
          const evt = JSON.parse(chunk.slice(6));

          if (evt.type === "plan_created") {
            setPlanSteps(
              evt.steps.map((s) => ({ text: s, status: "pending", result: "" }))
            );
          } else if (evt.type === "step_started") {
            setPlanSteps((prev) =>
              prev.map((item) =>
                item.text === evt.step && item.status !== "done"
                  ? { ...item, status: "active" }
                  : item
              )
            );
          } else if (evt.type === "step_completed") {
            setPlanSteps((prev) =>
              prev.map((item) =>
                item.text === evt.step && item.status !== "done"
                  ? { ...item, status: "done", result: evt.result }
                  : item
              )
            );
          } else if (evt.type === "plan_updated") {
            setPlanSteps((prev) => {
              const completed = prev.filter((p) => p.status === "done");
              const updatedRemaining = evt.remaining_steps.map((s) => ({
                text: s,
                status: "pending",
                result: "",
              }));
              return [...completed, ...updatedRemaining];
            });
          } else if (evt.type === "complete") {
            setMessages((prev) => [
              ...prev,
              { role: "assistant", content: evt.final_message },
            ]);
          } else if (evt.type === "error") {
            setMessages((prev) => [
              ...prev,
              { role: "assistant", content: `Error: ${evt.message}` },
            ]);
          }
        }
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Connection error: ${err.message}` },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="layout">
      <div className="chat-pane">
        <div className="header">
          <h1>Demo 8 · Planner–Executive Agent</h1>
          <span className="badge">Plan-and-Solve + Replanning</span>
        </div>

        <div className="messages">
          {messages.map((m, idx) => (
            <div key={idx} className={`msg ${m.role}`}>
              {m.content}
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <div className="prompts">
          {SAMPLE_PROMPTS.map((p, i) => (
            <button
              key={i}
              className="prompt-chip"
              onClick={() => sendMessage(p)}
              disabled={loading}
            >
              {p.slice(0, 58)}...
            </button>
          ))}
        </div>

        <form
          className="input-bar"
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a multi-step goal..."
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>
            {loading ? "Planning..." : "Run"}
          </button>
        </form>
      </div>

      <aside className="plan-pane">
        <div className="plan-title">Live Execution Plan</div>
        {planSteps.length === 0 ? (
          <div className="empty-plan">
            No active plan yet. Send a multi-step request to watch the Planner
            create a Todo checklist, the Executive run each step, and the
            Replanner adjust dynamically.
          </div>
        ) : (
          planSteps.map((step, idx) => (
            <div key={idx} className={`step-card ${step.status}`}>
              <div className="step-header">
                <span>
                  {step.status === "done"
                    ? "✅"
                    : step.status === "active"
                    ? "🔄"
                    : "⏳"}
                </span>
                <span>
                  {idx + 1}. {step.text}
                </span>
              </div>
              {step.result && <div className="step-result">{step.result}</div>}
            </div>
          ))
        )}
      </aside>
    </div>
  );
}
