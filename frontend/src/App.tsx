import React, { useEffect, useRef, useState } from "react";
import {
  Activity, AlertTriangle, BookOpen, Calculator, CheckCircle2, ChevronDown, ChevronUp, Cpu, Database, FileText,
  FolderOpen, FolderPlus, Globe, GraduationCap, History, Loader2, Menu, MessageSquare, RefreshCw,
  RotateCcw, Send, ShieldAlert, Sparkles, ThumbsDown, ThumbsUp, Trash2, Upload, Wifi, WifiOff, X,
} from "lucide-react";

interface Citation { doc_title: string; page: number; quote: string; }
interface CourseSummary { course: string; document_count: number; chunk_count: number; files: string[]; }
interface IndexedDocument { doc_id: string; doc_title: string; filename: string; file_type: string; course: string; page_count: number; chunk_count: number; }
interface SavedQAItem { trace_id: string; question: string; answer: string; course?: string | null; language: string; citations: Citation[]; llm_model: string; prompt_tokens?: number; completion_tokens?: number; total_tokens?: number; reuse_count: number; rating: number; }
interface TokenStats {
  total_calls: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  avg_tokens_per_call: number;
  last_call?: { prompt_tokens: number; completion_tokens: number; total_tokens: number; latency_ms: number } | null;
}
interface HealthInfo {
  status: string;
  llm_model: string;
  ollama_connected?: boolean;
  ollama_models?: string[];
  mongodb_connected?: boolean;
  saved_qa_count?: number;
  indexed_documents: number;
  token_stats?: TokenStats;
}
interface ModelOption {
  name: string;
  installed: boolean;
  default: boolean;
  description: string;
}
interface ChatResponse {
  trace_id: string; prompt_version: string; llm_model: string; intent: string; route: string; language: string;
  matched_course?: string | null; normalized_query: string; answer: string; citations: Citation[]; abstained: boolean;
  tool_name?: string | null; tool_result?: Record<string, unknown> | null;
  prompt_tokens: number; completion_tokens: number; total_tokens: number; cached_tokens_saved?: number;
  latency_ms: number; retrieval_only_mode: boolean; from_cache?: boolean; cache_similarity?: number | null;
  verified?: boolean; complexity?: string; thinking_steps?: string[];
}
interface ChatMessage { id: string; role: "user" | "assistant"; text: string; promptText?: string; data?: ChatResponse; error?: boolean; }

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8080";

const LANGUAGES = [
  { code: "auto", label: "Auto" },
  { code: "en", label: "English" },
  { code: "te", label: "తెలుగు" },
  { code: "hi", label: "हिन्दी" },
  { code: "ta", label: "தமிழ்" },
  { code: "kn", label: "ಕನ್ನಡ" },
  { code: "ml", label: "മലയാളം" },
  { code: "code_mixed", label: "Tenglish / Hinglish" },
];

const DEFAULT_CARDS = [
  { tag: "AOOP · English", prompt: "Summarize the key concepts covered in AOOP Session 1 and Session 2." },
  { tag: "CNNP · English", prompt: "What are the main objectives and steps in CNNP CN-Skill-1?" },
  { tag: "GEN AI · English", prompt: "Explain the GALE course outcomes and GEN AI Week 1 topics." },
  { tag: "AOOP · తెలుగు", prompt: "AOOP కోర్సు Session 1 లో ముఖ్య అంశాలు ఏమిటి?" },
  { tag: "CNNP · हिन्दी", prompt: "CNNP कोर्स हैंडआउट के मुख्य विषय क्या हैं?" },
  { tag: "GEN AI · Tenglish", prompt: "GEN AI Week 3 lo em topics unnayi simple ga cheppandi?" },
];

interface FolderTreeNode {
  name: string;
  path: string;
  folders: Map<string, FolderTreeNode>;
  files: IndexedDocument[];
}

function buildFolderTree(docs: IndexedDocument[]): FolderTreeNode {
  const root: FolderTreeNode = { name: "", path: "", folders: new Map(), files: [] };
  for (const doc of docs) {
    const rawParts = (doc.doc_title || doc.filename).replace(/\\/g, "/").split("/").filter(Boolean);
    const parts = rawParts.length > 0 ? rawParts : [doc.course || "General", doc.filename];
    const dirParts = parts.slice(0, -1);
    let node = root;
    let curPath = "";
    for (const seg of dirParts) {
      curPath = curPath ? `${curPath}/${seg}` : seg;
      let next = node.folders.get(seg);
      if (!next) {
        next = { name: seg, path: curPath, folders: new Map(), files: [] };
        node.folders.set(seg, next);
      }
      node = next;
    }
    node.files.push(doc);
  }
  return root;
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("auto");
  const [selectedModel, setSelectedModel] = useState("llama3.2:latest");
  const [modelOptions, setModelOptions] = useState<ModelOption[]>([
    { name: "llama3.2:latest", installed: true, default: true, description: "Fast & lightweight" },
    { name: "qwen3:4b", installed: true, default: false, description: "Deeper reasoning & multilingual" },
  ]);
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarTab, setSidebarTab] = useState<"courses" | "history">("courses");
  const [courses, setCourses] = useState<CourseSummary[]>([]);
  const [selectedCourses, setSelectedCourses] = useState<string[]>([]);
  const [skipRag, setSkipRag] = useState(false);
  const [normalChat, setNormalChat] = useState(false);
  const [expandedFolders, setExpandedFolders] = useState<Record<string, boolean>>({});
  const [allDocuments, setAllDocuments] = useState<IndexedDocument[]>([]);
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [qaHistory, setQaHistory] = useState<SavedQAItem[]>([]);
  const [historySearch, setHistorySearch] = useState("");
  const [showFiles, setShowFiles] = useState(true);
  const [showFolderInput, setShowFolderInput] = useState(false);
  const [folderPath, setFolderPath] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [toast, setToast] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [openCitation, setOpenCitation] = useState<Record<string, Citation | null>>({});
  const [openThinking, setOpenThinking] = useState<Record<string, boolean>>({});
  const [feedbackMap, setFeedbackMap] = useState<Record<string, 1 | -1>>({});
  const [thinkingElapsed, setThinkingElapsed] = useState(0);
  const [activePromptNonEn, setActivePromptNonEn] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const selectedCourse = selectedCourses.length === 1 ? selectedCourses[0] : null;
  const selectedCoursesParam = selectedCourses.join(",");

  function toggleCourseSelection(courseName: string) {
    setSelectedDocId(null);
    setSkipRag(false);
    setNormalChat(false);
    setSelectedCourses((prev) =>
      prev.includes(courseName) ? prev.filter((c) => c !== courseName) : [...prev, courseName]
    );
  }

  function toggleFolderOpen(folderPathKey: string) {
    setExpandedFolders((prev) => ({ ...prev, [folderPathKey]: !prev[folderPathKey] }));
  }

  function selectAllCoursesMode() {
    setSkipRag(false);
    setNormalChat(false);
    setSelectedCourses([]);
    setSelectedDocId(null);
  }

  function selectNoneMode() {
    setSkipRag(true);
    setNormalChat(false);
    setSelectedCourses([]);
    setSelectedDocId(null);
  }

  function selectNormalChatMode() {
    setNormalChat(true);
    setSkipRag(true);
    setSelectedCourses([]);
    setSelectedDocId(null);
  }

  const showToast = (type: "ok" | "err", text: string) => {
    setToast({ type, text });
    window.setTimeout(() => setToast(null), 5000);
  };

  async function refreshAll(courseFilter: string | null = selectedCoursesParam, searchQ = historySearch) {
    try {
      const filterStr = courseFilter || "";
      const hp = new URLSearchParams({ limit: "40" });
      if (filterStr && !filterStr.includes(",")) hp.set("course", filterStr);
      if (searchQ.trim()) hp.set("search", searchQ.trim());

      const [hRes, cRes, dRes, allDRes, qaRes, mRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/api/v1/courses`),
        fetch(filterStr ? `${API_BASE}/api/v1/documents?course=${encodeURIComponent(filterStr)}` : `${API_BASE}/api/v1/documents`),
        fetch(`${API_BASE}/api/v1/documents`),
        fetch(`${API_BASE}/api/v1/history?${hp.toString()}`),
        fetch(`${API_BASE}/api/v1/models`),
      ]);
      if (hRes.ok) { setHealth(await hRes.json()); setBackendOnline(true); } else setBackendOnline(false);
      if (cRes.ok) setCourses((await cRes.json()).courses || []);
      if (dRes.ok) setDocuments((await dRes.json()).documents || []);
      if (allDRes.ok) setAllDocuments((await allDRes.json()).documents || []);
      if (qaRes.ok) setQaHistory((await qaRes.json()).items || []);
      if (mRes.ok) {
        const mData = await mRes.json();
        if (Array.isArray(mData.models) && mData.models.length > 0) {
          setModelOptions(mData.models);
        }
      }
    } catch {
      setBackendOnline(false);
      setHealth(null);
    }
  }

  useEffect(() => { void refreshAll(selectedCoursesParam, historySearch); }, [selectedCoursesParam, historySearch]);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, loading]);
  useEffect(() => {
    if (!loading) {
      setThinkingElapsed(0);
      return;
    }
    const start = Date.now();
    const id = window.setInterval(() => setThinkingElapsed((Date.now() - start) / 1000), 200);
    return () => window.clearInterval(id);
  }, [loading]);

  async function handleRescan() {
    setIngesting(true);
    try {
      const res = await fetch(`${API_BASE}/api/v1/rescan`, { method: "POST" });
      if (!res.ok) throw new Error(`Rescan failed (${res.status})`);
      const data = await res.json();
      showToast("ok", `Indexed ${data.total_documents} files (${data.total_chunks} chunks) from data/raw_pdfs.`);
      await refreshAll(selectedCourse);
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Could not reach backend.");
    } finally {
      setIngesting(false);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const files = e.target.files;
    if (!files?.length) return;
    setIngesting(true);
    try {
      const targetCourse = selectedCourse || "General";
      let totalChunks = 0;
      for (const file of Array.from(files)) {
        const form = new FormData();
        form.append("file", file);
        const res = await fetch(`${API_BASE}/api/v1/ingest?course=${encodeURIComponent(targetCourse)}`, { method: "POST", body: form });
        if (!res.ok) throw new Error(await res.text());
        totalChunks += Number((await res.json()).chunks || 0);
      }
      showToast("ok", `Added ${files.length} file(s) to ${targetCourse} (${totalChunks} chunks).`);
      await refreshAll(selectedCourse);
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setIngesting(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleFolderIndex(e: React.FormEvent) {
    e.preventDefault();
    if (!folderPath.trim()) return;
    setIngesting(true);
    try {
      const res = await fetch(`${API_BASE}/api/v1/ingest-folder`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder_path: folderPath.trim(), course: selectedCourse }),
      });
      if (!res.ok) throw new Error(await res.text());
      showToast("ok", `Indexed ${(await res.json()).files_indexed} file(s) from folder.`);
      setFolderPath("");
      setShowFolderInput(false);
      await refreshAll(selectedCourse);
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Folder indexing failed.");
    } finally {
      setIngesting(false);
    }
  }

  async function handleDeleteDocument(docId: string) {
    try {
      const res = await fetch(`${API_BASE}/api/v1/documents/${docId}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`Delete failed (${res.status})`);
      if (selectedDocId === docId) setSelectedDocId(null);
      await refreshAll(selectedCourse);
    } catch {
      showToast("err", "Failed to delete file.");
    }
  }

  async function handleDeleteHistory(traceId: string) {
    try {
      const res = await fetch(`${API_BASE}/api/v1/history/${traceId}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`Delete failed (${res.status})`);
      await refreshAll(selectedCourse, historySearch);
    } catch {
      showToast("err", "Failed to delete saved Q&A.");
    }
  }

  function loadSavedQAForRevision(item: SavedQAItem) {
    const botId = `rev-${Date.now()}`;
    const data: ChatResponse = {
      trace_id: item.trace_id, prompt_version: "v1", llm_model: item.llm_model, intent: "rag_lookup",
      route: "mongodb_qa_revision", language: item.language, matched_course: item.course, normalized_query: item.question,
      answer: item.answer, citations: item.citations || [], abstained: false,
      prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cached_tokens_saved: item.total_tokens || 0,
      latency_ms: 0, retrieval_only_mode: false, from_cache: true, cache_similarity: 1.0,
    };
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, role: "user", text: item.question },
      { id: botId, role: "assistant", text: item.answer, promptText: item.question, data },
    ]);
    if (item.citations?.length) setOpenCitation((prev) => ({ ...prev, [botId]: item.citations[0] }));
  }

  async function sendQuestion(text: string, bypassCache = false) {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    const looksNonEn =
      (language !== "en" && language !== "auto") ||
      /[^\x00-\x7F]/.test(trimmed) ||
      /\b(?:in|into|to)\s+(?:telugu|hindi|tamil|kannada|malayalam|tenglish|hinglish)\b/i.test(trimmed);
    setActivePromptNonEn(looksNonEn);
    const history = messages.filter((m) => !m.error).slice(-16).map((m) => ({ role: m.role, content: m.text }));
    setMessages((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", text: trimmed }]);
    setQuery("");
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/v1/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmed, language, model: selectedModel || undefined, course: selectedCourse, courses: selectedCourses, skip_rag: skipRag, normal_chat: normalChat, doc_id: selectedDocId, bypass_cache: bypassCache, history }),
      });
      if (!res.ok) throw new Error(`Backend error (${res.status}): ${await res.text()}`);
      const data: ChatResponse = await res.json();
      const botId = `a-${Date.now()}`;
      setMessages((prev) => [...prev, { id: botId, role: "assistant", text: data.answer, promptText: trimmed, data }]);
      if (data.citations.length > 0) setOpenCitation((prev) => ({ ...prev, [botId]: data.citations[0] }));
      setBackendOnline(true);
      void refreshAll(selectedCourse, historySearch);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { id: `e-${Date.now()}`, role: "assistant", text: err instanceof Error ? err.message : "Cannot reach backend at http://127.0.0.1:8080. Run `npm run dev` from the project root.", error: true },
      ]);
    } finally {
      setLoading(false);
    }
  }

  async function handleFeedback(traceId: string, rating: 1 | -1) {
    try {
      const res = await fetch(`${API_BASE}/api/v1/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trace_id: traceId, rating }),
      });
      if (!res.ok) throw new Error(`Feedback failed (${res.status})`);
      setFeedbackMap((prev) => ({ ...prev, [traceId]: rating }));
    } catch {
      showToast("err", "Failed to save feedback.");
    }
  }

  const sessionPromptTokens = messages.reduce((s, m) => s + (m.data?.prompt_tokens || 0), 0);
  const sessionCompletionTokens = messages.reduce((s, m) => s + (m.data?.completion_tokens || 0), 0);
  const sessionTotalTokens = sessionPromptTokens + sessionCompletionTokens;
  const tokStats = health?.token_stats;

  const activeDoc = allDocuments.find((d) => d.doc_id === selectedDocId) || documents.find((d) => d.doc_id === selectedDocId);
  const folderTree = buildFolderTree(allDocuments);
  const scopeLabel = activeDoc
    ? activeDoc.doc_title
    : normalChat
      ? "Normal Chat (Personal AI)"
      : skipRag
        ? "Links / Web Only"
        : selectedCourses.length === 1
          ? selectedCourses[0]
          : selectedCourses.length > 1
            ? `${selectedCourses.length} Selected Courses`
            : "All Courses (Auto-Detect)";

  function renderFolderChildren(node: FolderTreeNode, depth = 1): React.ReactNode {
    const subFolders = Array.from(node.folders.values()).sort((a, b) => a.name.localeCompare(b.name));
    const sortedFiles = [...node.files].sort((a, b) => a.filename.localeCompare(b.filename));
    return (
      <div className="space-y-0.5 pl-3 border-l border-slate-800/80 ml-3 mt-0.5">
        {subFolders.map((sub) => {
          const isOpen = !!expandedFolders[sub.path];
          return (
            <div key={sub.path}>
              <button
                type="button"
                onClick={() => toggleFolderOpen(sub.path)}
                className="w-full flex items-center gap-1.5 px-2 py-1 rounded-lg text-[11px] text-slate-300 hover:bg-slate-800/80 hover:text-white text-left transition"
              >
                {isOpen ? <ChevronDown className="w-3 h-3 shrink-0 text-indigo-400" /> : <ChevronUp className="w-3 h-3 shrink-0 rotate-90 text-slate-500" />}
                <FolderOpen className={`w-3.5 h-3.5 shrink-0 ${isOpen ? "text-indigo-400" : "text-slate-400"}`} />
                <span className="truncate flex-1">{sub.name}</span>
              </button>
              {isOpen && renderFolderChildren(sub, depth + 1)}
            </div>
          );
        })}
        {sortedFiles.map((doc) => {
          const shortName = doc.doc_title.split("/").pop() || doc.filename;
          const isSelected = selectedDocId === doc.doc_id;
          return (
            <div
              key={doc.doc_id}
              className={`group flex items-center justify-between gap-1 px-2 py-1 rounded-lg text-[11px] transition ${
                isSelected ? "bg-indigo-600/25 border border-indigo-500/50 text-indigo-100" : "text-slate-300 hover:bg-slate-800/70 border border-transparent"
              }`}
            >
              <button
                type="button"
                onClick={() => {
                  setSkipRag(false);
                  setSelectedDocId(isSelected ? null : doc.doc_id);
                }}
                className="flex items-center gap-1.5 min-w-0 flex-1 text-left"
                title={doc.doc_title}
              >
                <span className="uppercase text-[9px] font-mono px-1 py-0.5 rounded bg-slate-800 text-indigo-300 shrink-0">{doc.file_type}</span>
                <span className="truncate">{shortName}</span>
              </button>
              <button
                type="button"
                onClick={() => void handleDeleteDocument(doc.doc_id)}
                className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-rose-400 p-0.5"
                title="Remove file"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          );
        })}
      </div>
    );
  }
  const starterCards = activeDoc
    ? [
        { tag: `${activeDoc.course} · English`, prompt: `What does ${activeDoc.filename} explain? Summarize the key points.` },
        { tag: `${activeDoc.course} · తెలుగు`, prompt: `${activeDoc.filename} లో ముఖ్య అంశాలు ఏమిటి? తెలుగులో వివరించండి.` },
        { tag: `${activeDoc.course} · हिन्दी`, prompt: `${activeDoc.filename} के मुख्य विषय हिन्दी में समझाएं।` },
        { tag: `${activeDoc.course} · Tenglish`, prompt: `${activeDoc.filename} lo main concepts simple ga cheppandi.` },
      ]
    : selectedCourse
      ? [
          { tag: `${selectedCourse} · English`, prompt: `Summarize the syllabus and key topics in ${selectedCourse}.` },
          { tag: `${selectedCourse} · తెలుగు`, prompt: `${selectedCourse} లో ముఖ్య అంశాలు ఏమిటి?` },
          { tag: `${selectedCourse} · हिन्दी`, prompt: `${selectedCourse} के मुख्य विषय क्या हैं?` },
          { tag: `${selectedCourse} · Tenglish`, prompt: `${selectedCourse} lo important topics simple ga cheppandi.` },
        ]
      : DEFAULT_CARDS;

  return (
    <div className="h-screen bg-slate-950 text-slate-100 flex overflow-hidden">
      <aside className={`${sidebarOpen ? "w-72" : "w-0"} transition-all duration-200 border-r border-slate-800/80 bg-slate-900/70 flex flex-col overflow-hidden shrink-0`}>
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="p-1.5 rounded-lg bg-indigo-600/20 border border-indigo-500/30">
              <BookOpen className="w-4 h-4 text-indigo-400" />
            </div>
            <div className="truncate">
              <div className="text-sm font-semibold tracking-tight truncate">KLH Course Copilot</div>
              <div className="text-[11px] text-violet-300 truncate">Active: {selectedModel}</div>
            </div>
          </div>
          <button type="button" onClick={() => setSidebarOpen(false)} className="p-1 rounded-md text-slate-400 hover:bg-slate-800 hover:text-slate-200 lg:hidden" aria-label="Close sidebar">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-4 py-2.5 border-b border-slate-800/80 space-y-1.5">
          <div className={`flex items-center justify-between text-xs px-2.5 py-1.5 rounded-lg border ${
            backendOnline && health?.ollama_connected ? "bg-emerald-950/40 border-emerald-800/60 text-emerald-300"
              : backendOnline ? "bg-amber-950/40 border-amber-800/60 text-amber-300" : "bg-rose-950/40 border-rose-800/60 text-rose-300"
          }`}>
            <span className="flex items-center gap-1.5 font-medium truncate">
              {backendOnline ? <Wifi className="w-3.5 h-3.5 shrink-0" /> : <WifiOff className="w-3.5 h-3.5 shrink-0" />}
              <span className="truncate">
                {backendOnline && health?.ollama_connected
                  ? (modelOptions.find((m) => m.name === selectedModel)?.installed !== false
                    ? `${selectedModel} Ready`
                    : `${selectedModel} Not Pulled`)
                  : backendOnline ? "Backend On · Ollama Offline" : "Backend Offline"}
              </span>
            </span>
            <button type="button" onClick={() => void refreshAll(selectedCourse, historySearch)} className="opacity-75 hover:opacity-100 shrink-0" title="Refresh connection">
              <RefreshCw className="w-3 h-3" />
            </button>
          </div>

          <div className={`flex items-center justify-between text-[11px] px-2.5 py-1 rounded-lg border ${
            health?.mongodb_connected ? "bg-indigo-950/40 border-indigo-800/50 text-indigo-300" : "bg-slate-900 border-slate-800 text-slate-400"
          }`}>
            <span className="flex items-center gap-1.5 truncate">
              <Database className="w-3 h-3 shrink-0" />
              {health?.mongodb_connected ? `MongoDB · ${health.saved_qa_count ?? qaHistory.length} Saved Q&As` : "Local Q&A Memory"}
            </span>
          </div>

          {/* Live Selected Model Token Meter */}
          <div className="rounded-lg border border-violet-800/50 bg-violet-950/25 px-2.5 py-1.5 text-[11px] text-violet-200 space-y-0.5">
            <div className="flex items-center justify-between font-medium">
              <span className="flex items-center gap-1.5 truncate">
                <Activity className="w-3 h-3 text-violet-400 shrink-0" />
                <span className="truncate">{selectedModel} Tokens</span>
              </span>
              <span className="font-mono text-violet-100">
                {(tokStats?.total_tokens ?? sessionTotalTokens).toLocaleString()} tok
              </span>
            </div>
            <div className="flex items-center justify-between text-[10px] text-slate-400 font-mono">
              <span>In: {(tokStats?.total_prompt_tokens ?? sessionPromptTokens).toLocaleString()}</span>
              <span>Out: {(tokStats?.total_completion_tokens ?? sessionCompletionTokens).toLocaleString()}</span>
              <span>{tokStats?.total_calls ?? 0} calls</span>
            </div>
            {sessionTotalTokens > 0 && (
              <div className="text-[10px] text-violet-300/90 font-mono pt-0.5 border-t border-violet-800/30">
                This chat: {sessionPromptTokens} in + {sessionCompletionTokens} out = {sessionTotalTokens}
              </div>
            )}
          </div>
        </div>

        <div className="px-3 pt-2.5">
          <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-slate-950/70 border border-slate-800 text-xs">
            <button type="button" onClick={() => setSidebarTab("courses")} className={`py-1.5 rounded-lg font-medium flex items-center justify-center gap-1.5 transition ${sidebarTab === "courses" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"}`}>
              <GraduationCap className="w-3.5 h-3.5" /> Courses
            </button>
            <button type="button" onClick={() => setSidebarTab("history")} className={`py-1.5 rounded-lg font-medium flex items-center justify-center gap-1.5 transition ${sidebarTab === "history" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"}`}>
              <History className="w-3.5 h-3.5" /> Revise ({qaHistory.length})
            </button>
          </div>
        </div>

        {sidebarTab === "history" ? (
          <div className="p-3 space-y-2 overflow-y-auto flex-1">
            <input type="text" value={historySearch} onChange={(e) => setHistorySearch(e.target.value)} placeholder="Search saved Q&As to revise..." className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500" />
            {qaHistory.length === 0 ? (
              <p className="px-1 py-4 text-xs text-slate-500 text-center">Questions you ask are automatically saved in MongoDB here for instant revision and similar-question reuse.</p>
            ) : (
              <div className="space-y-1.5">
                {qaHistory.map((item) => (
                  <div key={item.trace_id} className="group rounded-xl border border-slate-800 bg-slate-950/60 hover:border-indigo-500/50 p-2.5 transition">
                    <div className="flex items-start justify-between gap-1.5">
                      <button type="button" onClick={() => loadSavedQAForRevision(item)} className="text-left flex-1 min-w-0 space-y-1">
                        <div className="text-xs font-medium text-slate-200 line-clamp-2">{item.question}</div>
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-slate-400">
                          {item.course && <span className="px-1.5 py-0.5 rounded bg-indigo-600/20 text-indigo-300">{item.course}</span>}
                          <span>{item.language}</span>
                          {(item.total_tokens ?? 0) > 0 && <span className="font-mono text-violet-300">{item.total_tokens} tok</span>}
                          {item.reuse_count > 0 && <span className="text-emerald-400">reused {item.reuse_count}×</span>}
                        </div>
                      </button>
                      <button type="button" onClick={() => void handleDeleteHistory(item.trace_id)} className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-rose-400 p-0.5" title="Delete from MongoDB history">
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="p-3 space-y-1.5 overflow-y-auto flex-1">
            <div className="px-2 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center justify-between">
              <span className="flex items-center gap-1.5"><GraduationCap className="w-3.5 h-3.5" /> Courses</span>
              <button type="button" disabled={ingesting} onClick={handleRescan} className="text-indigo-400 hover:text-indigo-300 normal-case font-medium flex items-center gap-1" title="Rescan data/raw_pdfs">
                <RefreshCw className={`w-3 h-3 ${ingesting ? "animate-spin" : ""}`} /> Rescan
              </button>
            </div>

            <label className={`w-full flex items-center justify-between px-3 py-2 rounded-xl text-xs font-medium transition cursor-pointer ${!skipRag && selectedCourses.length === 0 ? "bg-indigo-600 text-white shadow-sm" : "text-slate-300 hover:bg-slate-800"}`}>
              <span className="flex items-center gap-2 truncate">
                <input
                  type="checkbox"
                  checked={!skipRag && selectedCourses.length === 0}
                  onChange={selectAllCoursesMode}
                  className="w-3.5 h-3.5 rounded border-slate-500 accent-indigo-400 cursor-pointer shrink-0"
                  aria-label="Select All Courses"
                />
                <Sparkles className="w-3.5 h-3.5 shrink-0" /> All Courses
              </span>
              <span className="text-[11px] opacity-80">{health?.indexed_documents ?? allDocuments.length}</span>
            </label>

            <label className={`w-full flex items-center justify-between px-3 py-1.5 rounded-xl text-xs font-medium transition cursor-pointer ${skipRag && !normalChat ? "bg-emerald-600/80 text-white shadow-sm ring-1 ring-emerald-400/50" : "text-slate-300 hover:bg-slate-800"}`}>
              <span className="flex items-center gap-2 truncate">
                <input
                  type="checkbox"
                  checked={skipRag && !normalChat}
                  onChange={() => (skipRag && !normalChat ? selectAllCoursesMode() : selectNoneMode())}
                  className="w-3.5 h-3.5 rounded border-slate-500 accent-emerald-400 cursor-pointer shrink-0"
                  aria-label="None (Links and Web only)"
                />
                <Globe className="w-3.5 h-3.5 shrink-0" /> None (Links / Web)
              </span>
            </label>

            <label className={`w-full flex items-center justify-between px-3 py-1.5 rounded-xl text-xs font-medium transition cursor-pointer ${normalChat ? "bg-sky-600/85 text-white shadow-sm ring-1 ring-sky-400/50" : "text-slate-300 hover:bg-slate-800"}`}>
              <span className="flex items-center gap-2 truncate">
                <input
                  type="checkbox"
                  checked={normalChat}
                  onChange={() => (normalChat ? selectAllCoursesMode() : selectNormalChatMode())}
                  className="w-3.5 h-3.5 rounded border-slate-500 accent-sky-400 cursor-pointer shrink-0"
                  aria-label="Normal Chat (Personal AI without folders)"
                />
                <MessageSquare className="w-3.5 h-3.5 shrink-0" /> Normal Chat
              </span>
            </label>

            {courses.map((c) => {
              const checked = !skipRag && selectedCourses.includes(c.course);
              const isOpen = !!expandedFolders[c.course];
              const courseNode = folderTree.folders.get(c.course);
              return (
                <div key={c.course} className="space-y-0.5">
                  <div className={`w-full flex items-center justify-between px-2.5 py-2 rounded-xl text-xs font-medium transition ${checked ? "bg-indigo-600/85 text-white shadow-sm ring-1 ring-indigo-400/50" : "text-slate-300 hover:bg-slate-800"}`}>
                    <div className="flex items-center gap-2 min-w-0 flex-1">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleCourseSelection(c.course)}
                        className="w-3.5 h-3.5 rounded border-slate-500 accent-indigo-400 cursor-pointer shrink-0"
                        aria-label={`Select ${c.course}`}
                      />
                      <button
                        type="button"
                        onClick={() => toggleFolderOpen(c.course)}
                        className="flex items-center gap-1.5 min-w-0 flex-1 text-left"
                        title={`Open ${c.course} folder`}
                      >
                        <FolderOpen className={`w-3.5 h-3.5 shrink-0 ${isOpen ? "text-indigo-200" : ""}`} />
                        <span className="truncate">{c.course}</span>
                        {isOpen ? <ChevronDown className="w-3 h-3 shrink-0 opacity-80" /> : <ChevronUp className="w-3 h-3 shrink-0 rotate-90 opacity-60" />}
                      </button>
                    </div>
                    <span className="text-[11px] opacity-80 shrink-0 pl-1">{c.document_count}</span>
                  </div>
                  {isOpen && courseNode && renderFolderChildren(courseNode)}
                  {isOpen && !courseNode && (
                    <div className="pl-6 py-1 text-[11px] text-slate-500">Empty folder</div>
                  )}
                </div>
              );
            })}

            <div className="pt-3 mt-2 border-t border-slate-800/80">
              <button type="button" onClick={() => setShowFiles((v) => !v)} className="w-full px-2 pb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center justify-between hover:text-slate-200">
                <span>Files ({documents.length})</span>
                {showFiles ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              </button>
              {showFiles && (
                <div className="space-y-1 max-h-56 overflow-y-auto pr-0.5">
                  {documents.length === 0 ? (
                    <p className="px-2 py-2 text-xs text-slate-500">No files in this folder yet. Upload files below.</p>
                  ) : (
                    documents.map((doc) => {
                      const shortName = doc.doc_title.split("/").pop() || doc.filename;
                      return (
                        <div key={doc.doc_id} className={`group flex items-center justify-between gap-1 px-2.5 py-1.5 rounded-lg text-xs transition ${selectedDocId === doc.doc_id ? "bg-indigo-600/20 border border-indigo-500/40 text-indigo-200" : "text-slate-300 hover:bg-slate-800/70 border border-transparent"}`}>
                          <button type="button" onClick={() => setSelectedDocId(selectedDocId === doc.doc_id ? null : doc.doc_id)} className="flex items-center gap-2 min-w-0 flex-1 text-left" title={doc.doc_title}>
                            <span className="uppercase text-[9px] font-mono px-1 py-0.5 rounded bg-slate-800 text-indigo-300 shrink-0">{doc.file_type}</span>
                            <span className="truncate">{shortName}</span>
                          </button>
                          <button type="button" onClick={() => void handleDeleteDocument(doc.doc_id)} className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-rose-400 p-0.5" title="Remove file">
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        <div className="p-3 border-t border-slate-800 space-y-2 bg-slate-900/90">
          <input ref={fileInputRef} type="file" multiple accept=".pdf,.doc,.docx,.pptx,.xlsx,.csv,.txt,.md,.json" onChange={handleFileUpload} className="hidden" />
          <div className="grid grid-cols-2 gap-2">
            <button type="button" disabled={ingesting} onClick={() => fileInputRef.current?.click()} className="px-2.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-50">
              <Upload className="w-3.5 h-3.5 text-indigo-400" /> Upload
            </button>
            <button type="button" onClick={() => setShowFolderInput((v) => !v)} className="px-2.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium flex items-center justify-center gap-1.5 transition">
              <FolderPlus className="w-3.5 h-3.5 text-emerald-400" /> Folder
            </button>
          </div>
          {showFolderInput && (
            <form onSubmit={handleFolderIndex} className="space-y-1.5 pt-1">
              <input type="text" value={folderPath} onChange={(e) => setFolderPath(e.target.value)} placeholder="C:\Users\Sai\...\Folder" className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500" />
              <button type="submit" disabled={ingesting || !folderPath.trim()} className="w-full py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-xs font-medium">
                {ingesting ? "Indexing..." : "Index Windows Folder"}
              </button>
            </form>
          )}
        </div>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-slate-800 bg-slate-900/50 backdrop-blur px-4 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button type="button" onClick={() => setSidebarOpen((v) => !v)} className="p-2 rounded-lg text-slate-400 hover:bg-slate-800 hover:text-slate-100" aria-label="Toggle courses sidebar">
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 min-w-0">
              <span className="text-xs text-slate-400 hidden sm:inline">Studying:</span>
              <span className="px-2.5 py-1 rounded-full bg-indigo-600/20 border border-indigo-500/40 text-indigo-200 text-xs font-medium truncate max-w-[220px]">{scopeLabel}</span>
              {selectedDocId && (
                <button type="button" onClick={() => setSelectedDocId(null)} className="text-xs text-slate-400 hover:text-slate-200" title="Clear single-file filter">
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5" title="Choose local Ollama model">
              <Cpu className="w-3.5 h-3.5 text-violet-400" />
              <select
                aria-label="LLM Model"
                value={selectedModel}
                onChange={(e) => {
                  const next = e.target.value;
                  setSelectedModel(next);
                  void fetch(`${API_BASE}/api/v1/models/warm`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ model: next }),
                  }).catch(() => {});
                  showToast("ok", `Switched active model to ${next} (pre-warming in background).`);
                }}
                className="bg-transparent text-xs font-medium text-slate-200 focus:outline-none cursor-pointer"
              >
                {modelOptions.map((m) => (
                  <option key={m.name} value={m.name} className="bg-slate-900 text-slate-100">
                    {m.name}{m.installed ? "" : " (not pulled)"}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5">
              <Globe className="w-3.5 h-3.5 text-indigo-400" />
              <select aria-label="Response language" value={language} onChange={(e) => setLanguage(e.target.value)} className="bg-transparent text-xs font-medium text-slate-200 focus:outline-none cursor-pointer">
                {LANGUAGES.map((lang) => (
                  <option key={lang.code} value={lang.code} className="bg-slate-900 text-slate-100">{lang.label}</option>
                ))}
              </select>
            </div>
            {messages.length >= 2 && (
              <button type="button" disabled={loading} onClick={() => void sendQuestion("Make a complete summary of this entire conversation covering every question asked and how it was answered.")} className="px-2.5 py-1.5 rounded-lg border border-indigo-500/40 bg-indigo-600/15 text-xs text-indigo-200 hover:bg-indigo-600/25 disabled:opacity-40">
                Summarize Chat
              </button>
            )}
            {messages.length > 0 && (
              <button type="button" onClick={() => { setMessages([]); setOpenCitation({}); }} className="px-2.5 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-300 hover:bg-slate-800">
                New Chat
              </button>
            )}
          </div>
        </header>

        {toast && (
          <div className={`px-4 py-2 text-xs text-center border-b ${toast.type === "ok" ? "bg-emerald-950/60 border-emerald-800 text-emerald-200" : "bg-rose-950/60 border-rose-800 text-rose-200"}`}>
            {toast.text}
          </div>
        )}

        {backendOnline === false && (
          <div className="bg-amber-950/50 border-b border-amber-800/70 px-4 py-2.5 text-xs text-amber-200 flex flex-wrap items-center justify-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>Backend is not running yet. Open PowerShell in <code className="px-1.5 py-0.5 rounded bg-slate-900 text-amber-100">campus-policy-copilot</code> and run <code className="px-1.5 py-0.5 rounded bg-slate-900 text-amber-100">npm run dev</code>.</span>
          </div>
        )}

        <main className="flex-1 overflow-y-auto px-4 py-6">
          <div className="max-w-3xl mx-auto space-y-6">
            {messages.length === 0 ? (
              <div className="pt-8 pb-4 space-y-6 text-center">
                <div className="inline-flex items-center justify-center w-12 h-12 rounded-2xl bg-indigo-600/20 border border-indigo-500/30 mx-auto">
                  <Sparkles className="w-6 h-6 text-indigo-400" />
                </div>
                <div className="space-y-1.5">
                  <h2 className="text-2xl font-semibold tracking-tight">Ask anything about your courses</h2>
                  <p className="text-sm text-slate-400 max-w-lg mx-auto">
                    Powered by local <span className="text-slate-200 font-medium">Ollama {selectedModel}</span>. Ask any course, policy, calculation, or general question in English, తెలుగు, हिन्दी, தமிழ், ಕನ್ನಡ, or Tenglish/Hinglish.
                  </p>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left pt-2">
                  {starterCards.map((card) => (
                    <button key={card.prompt} type="button" onClick={() => void sendQuestion(card.prompt)} className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 hover:border-indigo-500/60 hover:bg-slate-900 transition group">
                      <div className="text-[11px] font-semibold text-indigo-400 mb-1">{card.tag}</div>
                      <div className="text-xs text-slate-200 group-hover:text-white leading-relaxed">{card.prompt}</div>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) =>
                msg.role === "user" ? (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[82%] rounded-2xl rounded-tr-sm bg-indigo-600 text-white px-4 py-3 text-sm leading-relaxed shadow-sm">{msg.text}</div>
                  </div>
                ) : (
                  <div key={msg.id} className="flex justify-start">
                    <div className={`w-full rounded-2xl rounded-tl-sm border p-4 space-y-3 ${msg.error ? "border-rose-800 bg-rose-950/40 text-rose-200" : "border-slate-800 bg-slate-900/70 text-slate-100"}`}>
                      {msg.data && (
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <div className="flex items-center gap-2">
                            {msg.data.abstained ? <ShieldAlert className="w-4 h-4 text-amber-400" /> : msg.data.tool_result ? <Calculator className="w-4 h-4 text-sky-400" /> : <Sparkles className="w-4 h-4 text-indigo-400" />}
                            {msg.data.matched_course && <span className="px-2 py-0.5 rounded-md bg-indigo-600/20 border border-indigo-500/30 text-indigo-300 font-medium">{msg.data.matched_course}</span>}
                            {msg.data.verified && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-emerald-950/50 border border-emerald-700/50 text-emerald-300 text-[11px] font-medium">
                                <CheckCircle2 className="w-3 h-3" /> Verified{msg.data.complexity ? ` · ${msg.data.complexity}` : ""}
                              </span>
                            )}
                            <span className="text-slate-400">{msg.data.llm_model}</span>
                          </div>
                          <span className="font-mono text-[11px] px-2 py-0.5 rounded-md bg-slate-950/80 border border-slate-800 text-violet-300">
                            {msg.data.total_tokens > 0
                              ? `${msg.data.prompt_tokens} in + ${msg.data.completion_tokens} out = ${msg.data.total_tokens} tok · ${msg.data.latency_ms}ms`
                              : msg.data.from_cache
                                ? `0 new tok${msg.data.cached_tokens_saved ? ` (saved ${msg.data.cached_tokens_saved} tok)` : ""} · ${msg.data.latency_ms}ms`
                                : `0 LLM tok · ${msg.data.latency_ms}ms`}
                          </span>
                        </div>
                      )}

                      {msg.data?.from_cache && (
                        <div className="rounded-lg border border-emerald-800/60 bg-emerald-950/30 px-3 py-1.5 text-xs text-emerald-200 flex flex-wrap items-center justify-between gap-2">
                          <span className="flex items-center gap-1.5">
                            <Database className="w-3.5 h-3.5 shrink-0" />
                            Instant revision from MongoDB memory{msg.data.cache_similarity ? ` (${Math.round(msg.data.cache_similarity * 100)}% match)` : ""}
                          </span>
                          {msg.promptText && (
                            <button type="button" onClick={() => void sendQuestion(msg.promptText!, true)} className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700">
                              <RotateCcw className="w-3 h-3" /> Re-ask {selectedModel} fresh
                            </button>
                          )}
                        </div>
                      )}

                      {msg.data?.retrieval_only_mode && (
                        <div className="rounded-lg border border-amber-700/50 bg-amber-950/40 px-3 py-1.5 text-xs text-amber-200 flex items-center gap-1.5">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0" /> Showing fallback ({msg.data.llm_model || selectedModel} unavailable, rate-limited, or budget capped).
                        </div>
                      )}

                      {msg.data?.thinking_steps && msg.data.thinking_steps.length > 0 && (
                        <div className="text-[11px]">
                          <button
                            type="button"
                            onClick={() => setOpenThinking((prev) => ({ ...prev, [msg.id]: !prev[msg.id] }))}
                            className="inline-flex items-center gap-1 text-slate-400 hover:text-indigo-300 transition"
                          >
                            {openThinking[msg.id] ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                            <span>Read → Thought → Verified ({msg.data.thinking_steps.length} steps)</span>
                          </button>
                          {openThinking[msg.id] && (
                            <ul className="mt-1.5 space-y-1 pl-3 border-l border-indigo-500/40 text-slate-400">
                              {msg.data.thinking_steps.map((step, i) => (
                                <li key={i}>{i + 1}. {step}</li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}

                      <div className="text-sm leading-relaxed whitespace-pre-wrap">{msg.text}</div>

                      {msg.data?.tool_result && (
                        <div className="rounded-xl border border-sky-800/50 bg-sky-950/25 p-3 space-y-2">
                          <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-300">Tool Calculation ({msg.data.tool_name})</div>
                          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs">
                            {Object.entries(msg.data.tool_result)
                              .filter(([k, v]) => k !== "summary" && v !== null && v !== undefined)
                              .map(([k, v]) => (
                                <div key={k} className="rounded-lg bg-slate-950/70 border border-slate-800 px-2.5 py-1.5">
                                  <div className="text-[10px] text-slate-400">{k}</div>
                                  <div className="font-mono text-slate-100">{String(v)}</div>
                                </div>
                              ))}
                          </div>
                        </div>
                      )}

                      {msg.data && msg.data.citations.length > 0 && (
                        <div className="space-y-2 pt-1">
                          <div className="flex flex-wrap gap-1.5">
                            {msg.data.citations.map((cite, idx) => {
                              const active = openCitation[msg.id] === cite;
                              return (
                                <button key={`${cite.doc_title}-${cite.page}-${idx}`} type="button" onClick={() => setOpenCitation((prev) => ({ ...prev, [msg.id]: active ? null : cite }))} className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border transition ${active ? "bg-indigo-600/25 border-indigo-500 text-indigo-200" : "bg-slate-800/80 border-slate-700 text-slate-300 hover:border-slate-500"}`}>
                                  <FileText className="w-3 h-3" />
                                  <span>{cite.doc_title}</span>
                                  <span className="opacity-70">p.{cite.page}</span>
                                </button>
                              );
                            })}
                          </div>
                          {openCitation[msg.id] && (
                            <blockquote className="rounded-xl bg-slate-950/90 border border-slate-800 p-3 text-xs text-slate-300 leading-relaxed">
                              <div className="text-[11px] font-medium text-indigo-300 mb-1">Source: {openCitation[msg.id]?.doc_title} — Page/Sheet {openCitation[msg.id]?.page}</div>
                              &ldquo;{openCitation[msg.id]?.quote}&rdquo;
                            </blockquote>
                          )}
                        </div>
                      )}

                      {msg.data && (
                        <div className="pt-2 border-t border-slate-800/80 flex items-center gap-2 text-xs text-slate-500">
                          <span>Helpful?</span>
                          <button type="button" onClick={() => void handleFeedback(msg.data!.trace_id, 1)} className={`p-1 rounded border transition ${feedbackMap[msg.data.trace_id] === 1 ? "border-emerald-500 text-emerald-400 bg-emerald-950/40" : "border-slate-800 hover:border-slate-600 hover:text-slate-300"}`} aria-label="Thumbs up">
                            <ThumbsUp className="w-3.5 h-3.5" />
                          </button>
                          <button type="button" onClick={() => void handleFeedback(msg.data!.trace_id, -1)} className={`p-1 rounded border transition ${feedbackMap[msg.data.trace_id] === -1 ? "border-rose-500 text-rose-400 bg-rose-950/40" : "border-slate-800 hover:border-slate-600 hover:text-slate-300"}`} aria-label="Thumbs down">
                            <ThumbsDown className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                )
              )
            )}

            {loading && (
              <div className="rounded-xl border border-indigo-800/50 bg-indigo-950/20 px-3.5 py-2.5 text-xs text-slate-300 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-2 font-medium text-indigo-200">
                    <Loader2 className="w-4 h-4 animate-spin text-indigo-400 shrink-0" />
                    {thinkingElapsed < 3
                      ? "1/3 Reading your entire question..."
                      : thinkingElapsed < (activePromptNonEn ? 25 : 14)
                        ? `2/3 Understanding & analyzing ${scopeLabel} with ${selectedModel}...`
                        : activePromptNonEn
                          ? `3/3 Polishing multilingual response with ${selectedModel}...`
                          : `3/3 Finalizing answer with ${selectedModel}...`}
                  </span>
                  <span className="font-mono text-[11px] text-indigo-300">{thinkingElapsed.toFixed(1)}s</span>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>
        </main>

        <footer className="border-t border-slate-800 bg-slate-900/60 backdrop-blur p-4 shrink-0">
          <form onSubmit={(e) => { e.preventDefault(); void sendQuestion(query); }} className="max-w-3xl mx-auto flex gap-2.5">
            <input type="text" value={query} onChange={(e) => setQuery(e.target.value)} placeholder={`Ask about ${scopeLabel} in any language...`} className="flex-1 rounded-xl bg-slate-950 border border-slate-700 px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            <button type="submit" disabled={loading || !query.trim()} className="px-5 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-sm font-medium flex items-center gap-2 transition shrink-0">
              <Send className="w-4 h-4" /> Ask
            </button>
          </form>
        </footer>
      </div>
    </div>
  );
}
