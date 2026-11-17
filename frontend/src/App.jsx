import React, { useState, useEffect, useCallback, useRef } from "react";
import Header from "./components/Header";
import ChatView from "./components/ChatView";
import AdminPortal from "./components/AdminPortal";
import CitationsDrawer from "./components/CitationsDrawer";
import Sidebar from "./components/Sidebar";
import {
  fetchHealth,
  fetchDocuments,
  streamChatMessage,
  uploadDocument,
  ingestUrl,
  deleteDocument,
  fetchChatHistory,
  resumeChat,
  killAgent,
} from "./api";

const getInitialTab = () => {
  if (typeof window === "undefined") return "chat";
  const path = window.location.pathname.toLowerCase();
  const hash = window.location.hash.toLowerCase();
  const search = window.location.search.toLowerCase();

  if (
    path.endsWith("/admin") ||
    hash === "#/admin" ||
    hash === "#admin" ||
    search.includes("admin=true") ||
    search.includes("tab=admin")
  ) {
    return "admin";
  }
  return "chat";
};

export default function App() {
  const [activeTab, setActiveTab] = useState(getInitialTab);
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [healthData, setHealthData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [currentStage, setCurrentStage] = useState(null);
  // Live view of a running turn: activity feed (tools, findings) + the answer as it streams in
  const [activity, setActivity] = useState([]);
  const [draft, setDraft] = useState("");
  const activityRef = useRef([]);  // same list, readable when the turn ends (kept on the answer)
  const [uploading, setUploading] = useState(false);
  const [selectedCitation, setSelectedCitation] = useState(null);
  const [sessions, setSessions] = useState(() => {
    const saved = localStorage.getItem("chat_sessions");
    return saved ? JSON.parse(saved) : [];
  });
  const [sessionId, setSessionId] = useState(() => {
    if (typeof window !== "undefined" && window.location.hash.includes("session=")) {
      return window.location.hash.split("session=")[1];
    }
    return "session_" + Math.random().toString(36).substring(2, 9);
  });

  useEffect(() => {
    localStorage.setItem("chat_sessions", JSON.stringify(sessions));
  }, [sessions]);

  // Sync route on popstate and hashchange
  useEffect(() => {
    const handleLocationChange = () => {
      setActiveTab(getInitialTab());
    };

    window.addEventListener("popstate", handleLocationChange);
    window.addEventListener("hashchange", handleLocationChange);
    return () => {
      window.removeEventListener("popstate", handleLocationChange);
      window.removeEventListener("hashchange", handleLocationChange);
    };
  }, []);

  const handleNavigate = useCallback((tab) => {
    setActiveTab(tab);
    if (tab === "admin") {
      if (window.location.hash !== "#/admin") {
        window.history.pushState(null, "", "#/admin");
      }
    } else {
      const url = new URL(window.location.href);
      let changed = false;

      // Clean up path
      if (url.pathname.endsWith("/admin")) {
        url.pathname = url.pathname.replace(/\/admin$/, "") || "/";
        changed = true;
      }
      // Clean up hash
      if (url.hash.includes("admin")) {
        url.hash = "";
        changed = true;
      }
      // Clean up search params
      if (url.searchParams.has("admin") || url.searchParams.get("tab") === "admin") {
        url.searchParams.delete("admin");
        if (url.searchParams.get("tab") === "admin") {
          url.searchParams.delete("tab");
        }
        changed = true;
      }

      if (changed || window.location.hash) {
        window.history.pushState(null, "", url.pathname + url.search);
      }
    }
  }, []);

  // Lets the Stop button abort whichever SSE fetch (send or resume) is
  // currently in flight, immediately - instead of waiting for the backend
  // to notice it was cancelled.
  const streamControllerRef = useRef(null);

  const handleStopAgent = useCallback(async () => {
    streamControllerRef.current?.abort();
    setLoading(false);
    setCurrentStage(null);
    try {
      await killAgent(sessionId);
    } catch (err) {
      console.error("Emergency Stop request failed:", err);
    }
  }, [sessionId]);

  const handleNewChat = useCallback(() => {
    setMessages([]);
    setCurrentStage(null);
    setLoading(false);
    const newId = "session_" + Math.random().toString(36).substring(2, 9);
    setSessionId(newId);
    window.history.pushState(null, "", `#/chat?session=${newId}`);
  }, []);

  const handleSelectSession = useCallback(async (id) => {
    setSessionId(id);
    window.history.pushState(null, "", `#/chat?session=${id}`);
    setMessages([]);
    setLoading(true);
    try {
      const data = await fetchChatHistory(id);
      setMessages(data.messages || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  }, []);

  // Load initial health & indexed documents
  const loadData = async () => {
    try {
      const [health, docs] = await Promise.all([
        fetchHealth().catch(() => null),
        fetchDocuments().catch(() => []),
      ]);
      setHealthData(health);
      setDocuments(docs);
    } catch (e) {
      console.error("Initialization error:", e);
    }
  };

  useEffect(() => {
    loadData();
    
    // If there is a session in the URL on initial load, fetch its history
    if (typeof window !== "undefined" && window.location.hash.includes("session=")) {
      const id = window.location.hash.split("session=")[1];
      handleSelectSession(id);
    }
  }, []);

  const handleDeleteSession = useCallback((id) => {
    setSessions((prev) => prev.filter(s => s.id !== id));
    if (sessionId === id) {
      handleNewChat();
    }
  }, [sessionId, handleNewChat]);

  // One handler for every live SSE event (send + resume)
  const handleLiveEvent = useCallback((ev) => {
    if (ev.type === "token") {
      setDraft((d) => d + (ev.text || ""));
      return;
    }
    // Keep the last label / screenshot when an event carries only one of them
    setCurrentStage((prev) => ({ ...(prev || {}), ...ev, label: ev.label || prev?.label, image: ev.image || prev?.image }));
    if (ev.kind === "tool" || ev.kind === "progress" || ev.kind === "narration") {
      if (ev.kind === "tool") setDraft("");  // text so far was a lead-in to a tool call, not the answer
      if (ev.kind === "tool" && ev.tool === "save_note") return;  // the 'Noted: ...' progress line says it better
      setActivity((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.label === ev.label) return prev;  // no duplicate lines
        const next = [...prev, { id: prev.length, label: ev.label, kind: ev.kind }].slice(-40);
        activityRef.current = next;
        return next;
      });
    }
  }, []);

  const resetLive = () => { setActivity([]); setDraft(""); activityRef.current = []; };

  const handleSendMessage = async (text) => {
    if (!text.trim() || loading) return;

    const userMsg = { role: "user", content: text };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);
    setCurrentStage({ stage: "routing", step: "1/3", label: "Thinking..." });
    resetLive();

    const controller = new AbortController();
    streamControllerRef.current = controller;

    try {
      const res = await streamChatMessage(text, sessionId, handleLiveEvent, controller.signal);

      const botMsg = {
        role: "assistant",
        payload: res,
        activity: activityRef.current,  // shown collapsed above the answer ("Worked through 9 steps")
      };

      setMessages((prev) => [...prev, botMsg]);

      // Update sessions list if it's the first message
      setSessions((prev) => {
        if (!prev.find(s => s.id === sessionId)) {
          return [{ id: sessionId, title: text.slice(0, 30) + (text.length > 30 ? "..." : "") }, ...prev];
        }
        return prev;
      });
    } catch (err) {
      if (err.name === "AbortError") {
        // The user hit Stop - that's an intentional cancellation, not a
        // failure, so don't show an error bubble for it.
        return;
      }
      const errorMsg = {
        role: "assistant",
        payload: {
          general_section: {
            label: "⚠️ Response Notice",
            content: `Unable to retrieve response: ${err.message}`,
          },
        },
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setLoading(false);
      setCurrentStage(null);
      resetLive();
      streamControllerRef.current = null;
    }
  };

  const handleResume = async (action) => {
    if (loading) return;
    setLoading(true);
    setCurrentStage({ stage: "executing", label: action === "approved" ? "Continuing..." : "Skipping that step..." });
    resetLive();

    const controller = new AbortController();
    streamControllerRef.current = controller;

    try {
      let finalRes = null;
      await resumeChat(sessionId, action, (payload) => {
        if (payload.type === "stage" || payload.type === "token") {
          handleLiveEvent(payload);
        } else if (payload.type === "complete") {
          finalRes = payload.result;
        } else if (payload.type === "approval_needed") {
          finalRes = payload;
        }
      }, controller.signal);

      if (finalRes) {
        setMessages((prev) => {
          // Remove the previous approval message and replace it
          const updated = [...prev];
          const lastMsg = updated[updated.length - 1];
          if (lastMsg && lastMsg.payload && lastMsg.payload.type === "approval_needed") {
            updated.pop();
          }
          return [...updated, { role: "assistant", payload: finalRes, activity: activityRef.current }];
        });
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        setMessages((prev) => [...prev, {
          role: "assistant",
          payload: {
            general_section: { label: "⚠️ Error", content: `Failed to resume: ${err.message}` }
          }
        }]);
      }
    } finally {
      setLoading(false);
      setCurrentStage(null);
      resetLive();
      streamControllerRef.current = null;
    }
  };

  const handleUpload = async (file) => {
    setUploading(true);
    try {
      await uploadDocument(file);
      await loadData();
    } finally {
      setUploading(false);
    }
  };

  const handleIngestUrl = async (url) => {
    setUploading(true);
    try {
      await ingestUrl(url);
      await loadData();
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId) => {
    if (!window.confirm("Are you sure you want to delete this document from the knowledge base?")) {
      return;
    }
    try {
      await deleteDocument(docId);
      await loadData();
    } catch (err) {
      alert(`Delete failed: ${err.message}`);
    }
  };

  return (
    <div className="app-container">
      <Header
        activeTab={activeTab}
        onNavigate={handleNavigate}
        onNewChat={handleNewChat}
        healthData={healthData}
        sessionId={sessionId}
      />

      <main className="main-content">
        {activeTab === "admin" ? (
          <AdminPortal
            documents={documents}
            onUpload={handleUpload}
            onIngestUrl={handleIngestUrl}
            onDelete={handleDelete}
            uploading={uploading}
          />
        ) : (
          <>
            <Sidebar 
              sessions={sessions} 
              activeSessionId={sessionId} 
              onSelectSession={handleSelectSession} 
              onNewSession={handleNewChat}
              onDeleteSession={handleDeleteSession}
            />
            <ChatView
              messages={messages}
              onSendMessage={handleSendMessage}
              onResume={handleResume}
              onStop={handleStopAgent}
              loading={loading}
              currentStage={currentStage}
              activity={activity}
              draft={draft}
              onSelectCitation={setSelectedCitation}
              sessionId={sessionId}
            />
          </>
        )}
      </main>

      <CitationsDrawer
        citation={selectedCitation}
        onClose={() => setSelectedCitation(null)}
      />
    </div>
  );
}

