import React, { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import InlineSandbox from "./InlineSandbox";

const SUGGESTIONS = [
  { title: "Plan a 2-day trip", sub: "Relaxed Puducherry itinerary for 4 friends", text: "We are 4 friends visiting Puducherry from 21 to 23 Nov. Plan a relaxed 2-day itinerary." },
  { title: "Find live hotel prices", sub: "Booking.com, near the railway station", text: "Find 3 hotels near Puducherry railway station on Booking.com for 21-23 Nov, 4 adults, 2 rooms, with total prices." },
  { title: "Compare booking sites", sub: "Booking.com vs Agoda prices", text: "Compare hotel prices in Puducherry for 21-23 Nov, 4 adults, on Booking.com and Agoda." },
  { title: "Trains and timings", sub: "Morning trains Chennai to Puducherry", text: "Is there a morning train from Chennai to Puducherry? Give train names and timings." },
];

function ActivityList({ items, live }) {
  if (!items || items.length === 0) return null;
  const shown = live ? items.slice(-6) : items;
  return (
    <ul className={`activity-list ${live ? "live" : ""}`}>
      {live && items.length > shown.length && (
        <li className="activity-item more">{items.length - shown.length} earlier step{items.length - shown.length > 1 ? "s" : ""}</li>
      )}
      {shown.map((it, i) => {
        const active = live && i === shown.length - 1 && it.kind === "tool";
        return (
          <li key={it.id} className={`activity-item ${it.kind} ${active ? "active" : "done"}`}>
            <span className="activity-dot" aria-hidden="true" />
            <span className="activity-label">{it.label}</span>
          </li>
        );
      })}
    </ul>
  );
}

export default function ChatView({ messages, onSendMessage, onResume, onStop, loading, currentStage, activity = [], draft = "", onSelectCitation, sessionId }) {
  const [input, setInput] = useState("");
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading, currentStage, activity.length, draft.length > 0]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;
    const text = input.trim();
    setInput("");
    onSendMessage(text);
  };

  return (
    <div className="chat-wrapper">
      <div className="messages-list">
        {messages.length === 0 ? (
          <div className="welcome-hero">
            <div className="welcome-badge" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="10" /><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" />
              </svg>
            </div>
            <h2 className="hero-title">Where do you want to travel next?</h2>
            <p className="hero-subtext">Plan trips, check live prices on booking sites and watch the agent browse for you. You approve every booking step.</p>
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button key={s.title} className="suggestion-chip" onClick={() => onSendMessage(s.text)} disabled={loading}>
                  <span className="chip-title">{s.title}</span>
                  <span className="chip-sub">{s.sub}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg, index) => {
            const isUser = msg.role === "user";

            if (isUser) {
              return (
                <div key={index} className="chat-row user">
                  <div className="user-bubble">{msg.content}</div>
                  <div className="avatar user">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                      <circle cx="12" cy="7" r="4"></circle>
                    </svg>
                  </div>
                </div>
              );
            }

            // Assistant Response
            const payload = msg.payload || {};
            
            // Handle Approval UI
            if (payload.type === "approval_needed") {
              const data = payload.data || {};
              return (
                <div key={index} className="chat-row bot">
                  <div className="avatar bot">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
                      <line x1="12" y1="9" x2="12" y2="13"></line>
                      <line x1="12" y1="17" x2="12.01" y2="17"></line>
                    </svg>
                  </div>
                  <div className="bot-response-container">
                    <div className="approval-card">
                      <div className="approval-header">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                        </svg>
                        Your approval is needed
                      </div>
                      <div className="approval-body">
                        <p className="approval-text">
                          The agent wants to run <strong>{data.tool}</strong>. Review the details before it continues.
                        </p>
                        {payload.image && (
                          <img className="approval-image" src={`data:image/jpeg;base64,${payload.image}`} alt="Browser screen at this step" />
                        )}
                        <table className="approval-table">
                          <tbody>
                            {Object.entries(data.args || {}).map(([key, val], i) => (
                              <tr key={i}>
                                <td>{key.replace(/_/g, " ")}</td>
                                <td>{String(val)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        <div className="approval-actions">
                          <button className="btn-approve" onClick={() => onResume && onResume("approved")} disabled={loading}>
                            Approve
                          </button>
                          <button className="btn-reject" onClick={() => onResume && onResume("rejected")} disabled={loading}>
                            Reject
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            }

            const content = payload.content || payload.answer || payload.org_section?.content || payload.general_section?.content || msg.content || "";
            const citations = payload.citations || payload.org_section?.citations || [];

            return (
              <div key={index} className="chat-row bot">
                <div className="avatar bot">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
                  </svg>
                </div>
                <div className="bot-response-container">
                  {msg.activity && msg.activity.length > 0 && (
                    <details className="activity-summary">
                      <summary>Worked through {msg.activity.length} step{msg.activity.length > 1 ? "s" : ""}</summary>
                      <ActivityList items={msg.activity} live={false} />
                    </details>
                  )}
                  <div className="knowledge-card unified">
                    {citations && citations.length > 0 && (
                      <div className="card-header unified">
                        <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
                          </svg>
                          Travel Assistant
                        </span>
                        <span style={{ fontSize: "11.5px", color: "var(--org-emerald)" }}>
                          ✓ Verified Sources ({citations.length})
                        </span>
                      </div>
                    )}
                    <div className="card-body markdown-body">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {content}
                      </ReactMarkdown>
                    </div>

                    {/* Interactive Citation Pills */}
                    {citations && citations.length > 0 && (
                      <div className="citations-bar">
                        <span style={{ fontSize: "11px", color: "var(--text-muted)", fontWeight: "700" }}>SOURCES:</span>
                        {citations.map((cit, cIdx) => (
                          <button
                            key={cIdx}
                            className="citation-pill"
                            onClick={() => onSelectCitation(cit)}
                            title="Click to view reference passage"
                          >
                            📄 {cit.source} {cit.page > 0 ? `· P.${cit.page}` : ""}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}

        {loading && (
          <div className="chatgpt-status-row">
            <div className="chatgpt-status-line">
              <span className="chatgpt-status-icon">
                <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="2" y1="12" x2="22" y2="12"></line>
                  <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path>
                </svg>
              </span>
              <span className="chatgpt-status-text">
                {draft ? "Writing the answer..." : (currentStage?.label || "Thinking...")}
              </span>
            </div>
            <ActivityList items={activity} live />
            {draft && (
              <div className="draft-bubble markdown-body" aria-live="polite">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{draft}</ReactMarkdown>
                <span className="draft-caret" aria-hidden="true" />
              </div>
            )}
            <div className="sandbox-slot">
              <InlineSandbox sessionId={sessionId} active={loading} onStop={onStop} />
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <div className="chat-input-area">
        <form onSubmit={handleSubmit} className="input-box-wrapper">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
            placeholder="Ask about trips, hotels, trains..."
            className="chat-input"
            rows={1}
          />
          <button type="submit" disabled={!input.trim() || loading} className="btn-send" aria-label="Send message">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <line x1="12" y1="19" x2="12" y2="5"></line>
              <polyline points="5 12 12 5 19 12"></polyline>
            </svg>
          </button>
        </form>
        <p className="composer-hint">The agent can make mistakes. Bookings and payments always need your approval.</p>
      </div>
    </div>
  );
}

