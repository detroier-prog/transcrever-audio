import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { AtaPanel } from "@/components/AtaPanel";
import { ContextPanel } from "@/components/ContextPanel";
import type { AtaInfo } from "@/lib/ata";
import { autoCorrect, buildHint, contextTerms, parseRules, type Correction } from "@/lib/autocorrect";
import { applyReview, type ReviewItem } from "@/lib/word-review";
import { buildMarks, doubtsForReview, wordsToCheck, type Mark, type PlacedDoubt } from "@/lib/marks";
import { checkWords, type SpellResult } from "@/lib/spell";
import { loadHearing, participantNames, saveHearing } from "@/lib/hearing";
import { compressSpeech } from "@/lib/audio-compress";
import { buildTranscriptHtml } from "@/lib/export-transcript";
import {
  BYTES_PER_SECOND,
  blobToPcm,
  decodeToPcm,
  extractAudioParts,
  isAudioFile,
  isVideoFile,
  readMediaDuration,
  splitPcmIntoParts,
  type AudioPart,
} from "@/lib/extract-audio";
import {
  MODELS,
  TranscriptionCancelled,
  detectCapabilities,
  isModelCached,
  transcriber,
  type Capabilities,
  type ModelKey,
  type SpeakerProfile,
  type SpeakerTurn,
  type Stage,
} from "@/lib/transcriber";
import {
  PART_HEADER_RE,
  TIMESTAMP_GLOBAL_RE,
  TIMESTAMP_RE,
  applySpeakerNames,
  firstAppearance,
  formatStamp,
  paragraphsPerSpeaker,
  restoreSpeakerLabels,
  segmentsToText,
  setLineSpeaker,
  speakerLabel,
  speakersIn,
  stampToSeconds,
} from "@/lib/transcript-format";

type Tab = "video" | "upload" | "record";
/** `offset`: where this audio starts in the full recording (seconds). */
type PlaySource = { url: string; label: string; blob: Blob; offset: number };
type Status = "idle" | "recording" | "extracting" | "transcribing" | "done" | "error";

/** What the progress panel shows while the app works. */
type Progress =
  | { kind: "extract"; stage: "loading" | "decoding" | "splitting"; ratio?: number }
  | {
      kind: "transcribe";
      stage: Stage;
      part: number;
      parts: number;
      done: number;
      total: number;
      loaded: number;
      bytes: number;
    };

/** A piece of audio to transcribe and play back. */
type Source = { blob: Blob; label: string; name: string; pcm?: Float32Array; offset?: number };

const AUDIO_ACCEPTED = ".mp3,.wav,.m4a,.webm,.ogg,.opus,.aac,.flac,.wma,.amr,audio/*";
const VIDEO_ACCEPTED = ".mp4,.mov,.m4v,.webm,.mkv,.avi,.wmv,.flv,.3gp,.mpeg,.mpg,.ogv,.ts,video/*";

const MAX_VIDEO_BYTES = 2 * 1024 * 1024 * 1024;
const MAX_FILE_BYTES = 1024 * 1024 * 1024;

const LANGUAGES: { code: string; label: string }[] = [
  { code: "pt", label: "Português" },
  { code: "auto", label: "Detectar automaticamente" },
  { code: "en", label: "Inglês" },
  { code: "es", label: "Espanhol" },
  { code: "fr", label: "Francês" },
  { code: "it", label: "Italiano" },
  { code: "de", label: "Alemão" },
  { code: "ja", label: "Japonês" },
  { code: "zh", label: "Chinês" },
  { code: "ru", label: "Russo" },
  { code: "ar", label: "Árabe" },
];

const LANGUAGE_NAMES: Record<string, string> = {
  pt: "português",
  en: "inglês",
  es: "espanhol",
  fr: "francês",
  it: "italiano",
  de: "alemão",
  ja: "japonês",
  zh: "chinês",
  ru: "russo",
  ar: "árabe",
  gl: "galego",
  ca: "catalão",
  nl: "holandês",
  pl: "polonês",
  ko: "coreano",
  tr: "turco",
  uk: "ucraniano",
};

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/** Longest part offered. Parts keep the transcript organized and the speakers consistent. */
const MAX_PART_SECONDS = 10 * 60;

/** Equal-length parts as close to the maximum as possible, so the AI keeps context. */
function suggestPartSeconds(duration: number) {
  if (duration <= MAX_PART_SECONDS) return MAX_PART_SECONDS;
  const count = Math.ceil(duration / MAX_PART_SECONDS);
  return Math.ceil(duration / count);
}

function partBytesFor(seconds: number) {
  return Math.round(seconds * BYTES_PER_SECOND) + 44;
}

function formatTime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60)
    .toString()
    .padStart(2, "0");
  const s = (total % 60).toString().padStart(2, "0");
  return h > 0 ? `${h}:${m}:${s}` : `${m}:${s}`;
}

/* Pick the first audio container the browser can actually record. */
function pickMimeType(): string {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  if (typeof MediaRecorder === "undefined") return "";
  for (const c of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(c)) return c;
    } catch {
      /* ignore */
    }
  }
  return "";
}

function extFor(mime: string) {
  if (mime.includes("mp4")) return "m4a";
  if (mime.includes("ogg")) return "ogg";
  return "webm";
}

function readSetting<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const v = localStorage.getItem(key) as T | null;
    return v && allowed.includes(v) ? v : fallback;
  } catch {
    return fallback;
  }
}

function saveSetting(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
}

function downloadBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export default function App() {
  const [tab, setTab] = useState<Tab>("video");
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  /** Text exactly as the AI produced it (plus manual edits); the shown text may be auto-corrected. */
  const [rawTranscript, setTranscript] = useState("");
  const [copied, setCopied] = useState(false);
  const [diarize, setDiarize] = useState(false);
  const [speakerCount, setSpeakerCount] = useState<string>(() =>
    readSetting("transcrever.speakers", ["auto", "2", "3", "4", "5", "6"], "auto"),
  );
  const chooseSpeakerCount = (v: string) => {
    setSpeakerCount(v);
    saveSetting("transcrever.speakers", v);
  };
  /** Voices already recognized in this video/audio, so separate runs keep the same numbers. */
  const speakerRegistryRef = useRef<SpeakerProfile[]>([]);
  const [speakerNotice, setSpeakerNotice] = useState<string | null>(null);
  /** Names the user gave to "Falante 1", "Falante 2"… */
  const [speakerNames, setSpeakerNames] = useState<Record<number, string>>({});
  const forgetSpeakers = useCallback(() => {
    speakerRegistryRef.current = [];
    setSpeakerNames({});
  }, []);
  /** Manual correction of the text. */
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  /** Names and terms the user expects in the audio (helps the AI spell them). */
  const [vocabulary, setVocabulary] = useState<string>(() => {
    try {
      return localStorage.getItem("transcrever.vocabulary") ?? "";
    } catch {
      return "";
    }
  });
  const chooseVocabulary = (v: string) => {
    setVocabulary(v);
    saveSetting("transcrever.vocabulary", v);
  };

  /* ----- Context of the hearing (before transcribing) and automatic corrections ----- */
  const [hearing, setHearing] = useState<AtaInfo>(loadHearing);
  useEffect(() => saveHearing(hearing), [hearing]);
  const readText = (key: string) => {
    try {
      return localStorage.getItem(key) ?? "";
    } catch {
      return "";
    }
  };
  const [contextNotes, setContextNotes] = useState(() => readText("transcrever.contextNotes"));
  const chooseContextNotes = (v: string) => {
    setContextNotes(v);
    saveSetting("transcrever.contextNotes", v);
  };
  const [autoCorrectOn, setAutoCorrectOn] = useState(() => readText("transcrever.autoCorrect") === "1");
  const chooseAutoCorrect = (v: boolean) => {
    setAutoCorrectOn(v);
    saveSetting("transcrever.autoCorrect", v ? "1" : "0");
  };
  const [correctionRules, setCorrectionRules] = useState(() => readText("transcrever.rules"));
  const chooseRules = (v: string) => {
    setCorrectionRules(v);
    saveSetting("transcrever.rules", v);
  };
  const [reviewOn, setReviewOn] = useState(() => readText("transcrever.review") === "1");
  const chooseReview = (v: boolean) => {
    setReviewOn(v);
    saveSetting("transcrever.review", v ? "1" : "0");
  };
  /** Result of the word review (words that do not exist or do not make sense). */
  const [review, setReview] = useState<{ items: ReviewItem[]; base: string } | null>(null);
  const [reviewUndone, setReviewUndone] = useState<Set<string>>(() => new Set());
  const [reviewState, setReviewState] = useState({ running: false, done: 0, total: 0, loaded: 0, bytes: 0, error: "" });
  const autoReviewPending = useRef(false);
  /** Words the speech AI was unsure of (with the part and second of their sentence). */
  const [doubts, setDoubts] = useState<PlacedDoubt[]>([]);
  /** Dictionary answers for the words of the text (to show the ones that do not exist). */
  const [spell, setSpell] = useState<{ results: Map<string, SpellResult>; checking: boolean; error: string }>(() => ({
    results: new Map(),
    checking: false,
    error: "",
  }));
  const [marksOn, setMarksOn] = useState(() => readText("transcrever.marks") !== "0");
  const chooseMarks = (v: boolean) => {
    setMarksOn(v);
    saveSetting("transcrever.marks", v ? "1" : "0");
  };
  /** Corrections the user undid. */
  const [undoneCorrections, setUndoneCorrections] = useState<Set<string>>(() => new Set());
  /** After a manual edit of the text, corrections are part of it and no longer re-applied. */
  const [correctionsFrozen, setCorrectionsFrozen] = useState(false);
  const participants = useMemo(() => participantNames(hearing), [hearing]);
  const [progress, setProgress] = useState<Progress | null>(null);

  const terms = useMemo(() => contextTerms(participants, vocabulary), [participants, vocabulary]);
  /** Names and terms the user typed: never changed nor marked. */
  const keepTerms = useMemo(
    () => [
      ...participants,
      ...vocabulary
        .split(/[,;\n]/)
        .map((t) => t.trim())
        .filter(Boolean),
    ],
    [participants, vocabulary],
  );
  const rules = useMemo(() => parseRules(correctionRules), [correctionRules]);
  const correction = useMemo((): { text: string; all: Correction[] } => {
    if (!autoCorrectOn || correctionsFrozen || status === "transcribing" || !rawTranscript) {
      return { text: rawTranscript, all: [] };
    }
    const full = autoCorrect(rawTranscript, terms, rules);
    const text = undoneCorrections.size ? autoCorrect(rawTranscript, terms, rules, undoneCorrections).text : full.text;
    return { text, all: full.corrections };
  }, [autoCorrectOn, correctionsFrozen, status, rawTranscript, terms, rules, undoneCorrections]);
  const reviewActive = autoCorrectOn && reviewOn && !correctionsFrozen && status !== "transcribing";
  const transcript = useMemo(
    () => (reviewActive && review ? applyReview(correction.text, review.items, reviewUndone) : correction.text),
    [reviewActive, review, correction.text, reviewUndone],
  );

  /* ----- Transcription engine settings ----- */
  const [model, setModel] = useState<ModelKey>(() =>
    readSetting<ModelKey>("transcrever.model", ["base", "small", "turbo"], "small"),
  );
  /** Model of the transcription on screen (the choice may change afterwards). */
  const [usedModel, setUsedModel] = useState<ModelKey | null>(null);
  const [language, setLanguage] = useState<string>(() =>
    readSetting("transcrever.language", LANGUAGES.map((l) => l.code), "pt"),
  );
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [cached, setCached] = useState<Record<ModelKey, boolean>>({ base: false, small: false, turbo: false });
  const [detectedLanguage, setDetectedLanguage] = useState<string | null>(null);

  useEffect(() => {
    void detectCapabilities().then((c) => {
      setCaps(c);
      if (!c.webgpu || !c.fp16) setModel((m) => (MODELS[m].needsWebGPU ? "small" : m));
    });
  }, []);

  const refreshCached = useCallback(() => {
    void Promise.all((Object.keys(MODELS) as ModelKey[]).map(async (k) => [k, await isModelCached(k, caps)] as const)).then(
      (entries) => setCached(Object.fromEntries(entries) as Record<ModelKey, boolean>),
    );
  }, [caps]);
  useEffect(refreshCached, [refreshCached]);

  const chooseModel = (m: ModelKey) => {
    setModel(m);
    saveSetting("transcrever.model", m);
  };
  const chooseLanguage = (code: string) => {
    setLanguage(code);
    saveSetting("transcrever.language", code);
  };

  /* ----- Playback of the transcribed audio (click a timestamp to listen) ----- */
  const [sources, setSources] = useState<PlaySource[]>([]);
  const [sourceIndex, setSourceIndex] = useState(0);
  const sourcesRef = useRef<PlaySource[]>([]);
  const playerRef = useRef<HTMLAudioElement | null>(null);
  const pendingSeekRef = useRef<number | null>(null);

  const setPlaybackSources = useCallback((list: { blob: Blob; label: string; offset?: number }[]) => {
    sourcesRef.current.forEach((s) => URL.revokeObjectURL(s.url));
    const next = list.map((item) => ({
      url: URL.createObjectURL(item.blob),
      label: item.label,
      blob: item.blob,
      offset: item.offset ?? 0,
    }));
    sourcesRef.current = next;
    setSources(next);
    setSourceIndex(0);
    pendingSeekRef.current = null;
  }, []);

  useEffect(() => () => sourcesRef.current.forEach((s) => URL.revokeObjectURL(s.url)), []);

  const shownTranscript = useMemo(() => applySpeakerNames(transcript, speakerNames), [transcript, speakerNames]);

  /* ----- Words to check (in red): words that do not exist and words the AI was unsure of ----- */
  const transcribing = status === "transcribing";
  useEffect(() => {
    if (transcribing || !transcript.trim()) return;
    let current = true;
    const timer = setTimeout(() => {
      setSpell((s) => ({ ...s, checking: true, error: "" }));
      checkWords(wordsToCheck(transcript, doubts, keepTerms))
        .then((results) => current && setSpell({ results, checking: false, error: "" }))
        .catch((e: unknown) => {
          if (current) setSpell((s) => ({ ...s, checking: false, error: e instanceof Error ? e.message : String(e) }));
        });
    }, 400);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [transcribing, transcript, doubts, keepTerms]);
  const marks = useMemo(
    () => (transcribing || !transcript ? [] : buildMarks(transcript, doubts, spell.results, keepTerms)),
    [transcribing, transcript, doubts, spell.results, keepTerms],
  );

  /** Name and length of the recording that was transcribed (used in the minutes). */
  const [recording, setRecording] = useState({ name: "", duration: 0 });
  const [ataOpen, setAtaOpen] = useState(false);

  const [exporting, setExporting] = useState(false);
  const exportInteractive = async () => {
    setExporting(true);
    try {
      const date = new Date().toISOString().slice(0, 10);
      // Opus is ~10× smaller than WAV, so long recordings still fit in one file.
      const parts = [];
      for (const s of sourcesRef.current) parts.push({ label: s.label, blob: await compressSpeech(s.blob) });
      // The words to check, moved to the text with the speakers' names.
      const plain = transcript.split("\n");
      const named = shownTranscript.split("\n");
      const exportMarks = (marksOn ? marks : []).flatMap((m) => {
        const shift = (named[m.line]?.length ?? 0) - (plain[m.line]?.length ?? 0);
        const start = m.start + shift;
        const end = m.end + shift;
        if (named[m.line]?.slice(start, end) !== m.word) return [];
        return [{ line: m.line, start, end, part: m.part, seconds: m.seconds, title: markTitle(m) }];
      });
      const html = await buildTranscriptHtml({
        title: `Transcrição ${date}`,
        transcript: shownTranscript,
        parts,
        marks: exportMarks,
      });
      downloadBlob(new Blob([html], { type: "text/html;charset=utf-8" }), `transcricao-${date}.html`);
    } finally {
      setExporting(false);
    }
  };

  const downloadText = () => {
    const date = new Date().toISOString().slice(0, 10);
    downloadBlob(new Blob([shownTranscript.trim() + "\n"], { type: "text/plain;charset=utf-8" }), `transcricao-${date}.txt`);
  };

  const applySeek = useCallback((seconds: number) => {
    const el = playerRef.current;
    if (!el) return;
    try {
      el.currentTime = seconds;
      void el.play();
    } catch {
      /* ignore */
    }
  }, []);

  const seekTo = useCallback(
    (partIndex: number, seconds: number) => {
      const index = sources[partIndex] ? partIndex : 0;
      if (!sources[index]) return;
      if (index !== sourceIndex) {
        pendingSeekRef.current = seconds;
        setSourceIndex(index);
        return;
      }
      applySeek(seconds);
    },
    [applySeek, sourceIndex, sources],
  );

  /** Plays the recording at a second of the FULL recording (used by the minutes). */
  const seekAbsolute = useCallback(
    (seconds: number) => {
      let index = 0;
      sources.forEach((s, i) => {
        if (s.offset <= seconds + 0.001) index = i;
      });
      seekTo(index, Math.max(0, seconds - (sources[index]?.offset ?? 0)));
    },
    [seekTo, sources],
  );

  const handlePlayerLoaded = useCallback(() => {
    const pending = pendingSeekRef.current;
    if (pending != null) {
      pendingSeekRef.current = null;
      applySeek(pending);
    }
  }, [applySeek]);

  /* ----- Extraction tab ----- */
  const [videoName, setVideoName] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const [parts, setParts] = useState<AudioPart[]>([]);
  const [partUrls, setPartUrls] = useState<string[]>([]);
  const [activePart, setActivePart] = useState<number | null>(null);
  const videoInputRef = useRef<HTMLInputElement>(null);
  const [draggingVideo, setDraggingVideo] = useState(false);
  const [pendingVideo, setPendingVideo] = useState<{ file: File; duration: number } | null>(null);
  const [partSeconds, setPartSeconds] = useState(MAX_PART_SECONDS);

  /* ----- Upload tab ----- */
  const [file, setFile] = useState<File | null>(null);
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const [fileHint, setFileHint] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [draggingAudio, setDraggingAudio] = useState(false);

  /* ----- Record tab ----- */
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const recTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [recSeconds, setRecSeconds] = useState(0);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const [recordedName, setRecordedName] = useState("gravacao.webm");
  const recordedBlobRef = useRef<Blob | null>(null);

  const reset = useCallback(() => {
    setTranscript("");
    setError(null);
    setStatus("idle");
    setProgress(null);
    setDetectedLanguage(null);
  }, []);

  /* ---------- Transcription core (runs in the browser) ---------- */

  const cancelledRef = useRef(false);

  /**
   * With speaker identification on, the voices of ALL parts are found first and grouped
   * together, so the same person keeps the same number in every part. Then each part is
   * transcribed.
   */
  const findSpeakers = useCallback(
    async (items: Source[], freshSpeakers: boolean): Promise<(SpeakerTurn[] | undefined)[]> => {
      const found: { turns: { start: number; end: number; voice: number; local?: number }[]; base: number; voiceprints: boolean }[] = [];
      const embeddings: Float32Array[] = [];
      const durations: number[] = [];

      for (let i = 0; i < items.length; i++) {
        if (cancelledRef.current) throw new TranscriptionCancelled();
        const item = items[i]!;
        setActivePart(items.length > 1 ? i : null);
        setProgress({ kind: "transcribe", stage: "diarizing", part: i, parts: items.length, done: 0, total: 0, loaded: 0, bytes: 0 });
        const pcm = item.pcm ?? (await blobToPcm(item.blob, item.name));
        const result = await transcriber.diarize(pcm, {
          onDownload: (loaded, bytes) => setProgress((p) => (p?.kind === "transcribe" ? { ...p, loaded, bytes } : p)),
          onProgress: (done, total) => setProgress((p) => (p?.kind === "transcribe" ? { ...p, done, total } : p)),
        });
        found.push({ turns: result.turns, base: embeddings.length, voiceprints: result.voiceprints });
        embeddings.push(...result.embeddings);
        durations.push(...result.durations);
      }

      let labels: number[] = [];
      if (embeddings.length > 0) {
        setProgress({ kind: "transcribe", stage: "grouping", part: 0, parts: items.length, done: 0, total: 0, loaded: 0, bytes: 0 });
        if (freshSpeakers) forgetSpeakers();
        const grouped = await transcriber.cluster(
          embeddings,
          durations,
          speakerCount === "auto" ? null : Number(speakerCount),
          speakerRegistryRef.current,
        );
        labels = grouped.labels;
        speakerRegistryRef.current = grouped.registry;
      }

      if (found.some((f) => !f.voiceprints)) {
        setSpeakerNotice(
          "Não foi possível baixar o reconhecedor de vozes; os falantes foram numerados separadamente em cada parte.",
        );
      }

      return found.map((f) =>
        f.turns.flatMap((t) => {
          const speaker = f.voiceprints ? (t.voice >= 0 ? labels[f.base + t.voice] : undefined) : t.local;
          return speaker ? [{ start: t.start, end: t.end, speaker }] : [];
        }),
      );
    },
    [forgetSpeakers, speakerCount],
  );

  const transcribeSources = useCallback(
    async (
      items: Source[],
      { freshSpeakers = false, recordingName = "" }: { freshSpeakers?: boolean; recordingName?: string } = {},
    ) => {
      if (items.length === 0) return;
      cancelledRef.current = false;
      setError(null);
      setSpeakerNotice(null);
      setTranscript("");
      setEditing(false);
      setAtaOpen(false);
      setCorrectionsFrozen(false);
      setUndoneCorrections(new Set());
      setReview(null);
      setReviewUndone(new Set());
      setReviewState({ running: false, done: 0, total: 0, loaded: 0, bytes: 0, error: "" });
      autoReviewPending.current = false;
      setDoubts([]);
      setDetectedLanguage(null);
      setPlaybackSources(items.map((s) => ({ blob: s.blob, label: s.label, offset: s.offset })));
      setRecording({ name: recordingName || items[0]!.name, duration: 0 });
      setUsedModel(model);
      setStatus("transcribing");

      const capabilities = caps ?? (await detectCapabilities());
      let device: "webgpu" | "wasm" = capabilities.webgpu ? "webgpu" : "wasm";
      let lang = language;
      let combined = "";
      let context = "";
      // Who takes part and what it is about: helps the AI with names, terms and subject.
      const hint = buildHint({
        names: participants,
        vocabulary,
        subject: hearing.subject,
        process: hearing.process,
        notes: contextNotes,
      });

      try {
        const turnsPerItem = diarize ? await findSpeakers(items, freshSpeakers) : items.map(() => undefined);

        for (let i = 0; i < items.length; i++) {
          if (cancelledRef.current) throw new TranscriptionCancelled();
          const item = items[i]!;
          const header = items.length > 1 ? `${i === 0 ? "" : "\n\n"}— Parte ${i + 1} —\n` : "";
          const prefix = combined;
          setActivePart(items.length > 1 ? i : null);
          setProgress({ kind: "transcribe", stage: "loading", part: i, parts: items.length, done: 0, total: 0, loaded: 0, bytes: 0 });

          const pcm = item.pcm ?? (await blobToPcm(item.blob, item.name));
          const end = (item.offset ?? 0) + pcm.length / 16000;
          setRecording((r) => ({ ...r, duration: Math.max(r.duration, end) }));
          if (pcm.length < 16000 * 0.3) continue;

          const { segments, language: used, context: nextContext } = await transcriber.transcribe(
            pcm,
            {
              model,
              device,
              fp16: capabilities.fp16,
              language: lang,
              turns: turnsPerItem[i],
              vocabulary: hint,
              context,
            },
            {
              onStage: (stage) => setProgress((p) => (p?.kind === "transcribe" ? { ...p, stage } : p)),
              onDownload: (loaded, bytes) =>
                setProgress((p) => (p?.kind === "transcribe" ? { ...p, loaded, bytes } : p)),
              onDevice: (d) => {
                device = d;
                setCaps({ webgpu: false, fp16: false });
              },
              onLanguage: (l) => setDetectedLanguage(l),
              onProgress: (done, total) =>
                setProgress((p) => (p?.kind === "transcribe" ? { ...p, stage: "transcribing", done, total } : p)),
              onUpdate: (segs, partial) => {
                const body = segmentsToText(segs, diarize);
                const live = partial?.text ? `${body ? "\n\n" : ""}${formatStamp(partial.start)} ${partial.text}` : "";
                setTranscript(`${prefix}${header}${body}${live}`);
              },
            },
          );
          // Keep the language found in the first part for the next ones, and continue the text.
          if (lang === "auto") lang = used;
          context = nextContext;
          const part = items.length > 1 ? i : 0;
          const found = segments.flatMap((s) =>
            (s.doubts ?? []).map((d) => ({ ...d, part, seconds: s.start, end: s.end })),
          );
          if (found.length) setDoubts((prev) => [...prev, ...found]);
          combined = `${prefix}${header}${segmentsToText(segments, diarize)}`;
          setTranscript(combined);
        }

        refreshCached();
        setProgress(null);
        setActivePart(null);
        if (combined.replace(/— Parte \d+ —/g, "").trim()) {
          autoReviewPending.current = true;
          setStatus("done");
        } else {
          setError("Não foi possível reconhecer fala neste áudio. Tente um áudio mais limpo ou outra qualidade.");
          setStatus("error");
        }
      } catch (e) {
        setProgress(null);
        setActivePart(null);
        refreshCached();
        if (e instanceof TranscriptionCancelled) {
          setStatus(combined.trim() ? "done" : "idle");
          return;
        }
        setError(e instanceof Error ? e.message : "Erro ao transcrever o áudio.");
        setStatus("error");
      }
    },
    [
      caps,
      contextNotes,
      diarize,
      findSpeakers,
      hearing.process,
      hearing.subject,
      language,
      model,
      participants,
      refreshCached,
      setPlaybackSources,
      vocabulary,
    ],
  );

  /** Reviews the words of the (already corrected) transcript in the background. */
  const runReview = useCallback(async () => {
    const text = correction.text;
    if (!text.trim()) return;
    setReviewState({ running: true, done: 0, total: 0, loaded: 0, bytes: 0, error: "" });
    try {
      const items = await transcriber.review(text, keepTerms, doubtsForReview(text, doubts), {
        onDownload: (loaded, bytes) => setReviewState((s) => ({ ...s, loaded, bytes })),
        onProgress: (done, total) => setReviewState((s) => ({ ...s, done, total })),
      });
      setReview({ items, base: text });
      setReviewUndone(new Set());
      setReviewState((s) => ({ ...s, running: false }));
    } catch (e) {
      const message = e instanceof TranscriptionCancelled ? "" : e instanceof Error ? e.message : "Erro na revisão.";
      setReviewState((s) => ({ ...s, running: false, error: message }));
    }
  }, [correction.text, keepTerms, doubts]);

  useEffect(() => {
    if (!autoReviewPending.current || status !== "done") return;
    autoReviewPending.current = false;
    if (autoCorrectOn && reviewOn && !correctionsFrozen) void runReview();
  }, [status, autoCorrectOn, reviewOn, correctionsFrozen, runReview]);

  const cancelWork = useCallback(() => {
    cancelledRef.current = true;
    transcriber.cancel();
  }, []);

  const runTranscription = useCallback(
    async (audio: Blob, name: string) => {
      if (audio.size < 2048) {
        setError("O áudio ficou muito curto ou vazio. Tente novamente.");
        setStatus("error");
        return;
      }
      await transcribeSources([{ blob: audio, label: "Áudio", name }], { recordingName: name });
    },
    [transcribeSources],
  );

  /* ---------- Extraction tab ---------- */

  const clearParts = useCallback(() => {
    setPartUrls((prev) => {
      prev.forEach((u) => URL.revokeObjectURL(u));
      return [];
    });
    setParts([]);
    setActivePart(null);
  }, []);

  const handleVideo = useCallback(
    async (f: File | null) => {
      if (!f) return;

      if (!isVideoFile(f)) {
        setError("Selecione um arquivo de vídeo (MP4, MOV, WEBM, MKV, AVI…).");
        setStatus("error");
        return;
      }
      if (f.size > MAX_VIDEO_BYTES) {
        setError(`Vídeo muito grande (${formatBytes(f.size)}). O limite é 2 GB.`);
        setStatus("error");
        return;
      }

      clearParts();
      setVideoName(f.name);
      setVideoDuration(0);
      forgetSpeakers();
      reset();
      const duration = await readMediaDuration(f, "video");
      setPartSeconds(duration > 0 ? suggestPartSeconds(duration) : MAX_PART_SECONDS);
      setPendingVideo({ file: f, duration });
    },
    [clearParts, forgetSpeakers, reset],
  );

  const startExtraction = useCallback(async (f: File, seconds: number, duration: number) => {
    setPendingVideo(null);
    setError(null);
    setStatus("extracting");
    setProgress({ kind: "extract", stage: "decoding" });
    try {
      const { parts: newParts, durationSeconds } = await extractAudioParts(f, seconds, {
        duration: duration || undefined,
        onProgress: (info) => setProgress({ kind: "extract", ...info }),
      });
      setParts(newParts);
      setPartUrls(newParts.map((p) => URL.createObjectURL(p.blob)));
      setVideoDuration(durationSeconds);
      setStatus("idle");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Não foi possível extrair o áudio deste vídeo.");
      setStatus("error");
    } finally {
      setProgress(null);
    }
  }, []);

  const transcribePart = useCallback(
    (index: number) => {
      const part = parts[index];
      if (!part) return;
      setActivePart(index);
      void transcribeSources([{ blob: part.blob, label: "Áudio", name: part.name, offset: part.startSeconds }], {
        recordingName: videoName ?? part.name,
      });
    },
    [parts, transcribeSources, videoName],
  );

  const transcribeAllParts = useCallback(() => {
    if (parts.length === 0) return;
    void transcribeSources(
      parts.map((p, i) => ({ blob: p.blob, label: `Parte ${i + 1}`, name: p.name, offset: p.startSeconds })),
      { freshSpeakers: true, recordingName: videoName ?? "" },
    );
  }, [parts, transcribeSources, videoName]);

  /* ---------- Upload tab ---------- */

  const handleAudioFile = useCallback(
    (f: File | null) => {
      if (!f) return;
      const looksAudio = isAudioFile(f);

      if (isVideoFile(f) && !looksAudio) {
        setError('Este é um vídeo — use a aba "Extrair de vídeo" para separar o áudio primeiro.');
        setStatus("error");
        return;
      }
      if (!looksAudio) {
        setError("Selecione um arquivo de áudio (MP3, WAV, M4A, OGG, AAC, FLAC…).");
        setStatus("error");
        return;
      }
      if (f.size > MAX_FILE_BYTES) {
        setError(`Arquivo muito grande (${formatBytes(f.size)}). O limite é 1 GB.`);
        setStatus("error");
        return;
      }

      setFile(f);
      setFileHint(null);
      forgetSpeakers();
      setFileUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(f);
      });
      reset();
    },
    [forgetSpeakers, reset],
  );

  const transcribeUpload = useCallback(async () => {
    if (!file) return;
    setError(null);
    setTranscript("");
    setStatus("extracting");
    setProgress({ kind: "extract", stage: "decoding" });
    let items: Source[];
    try {
      const pcm = await decodeToPcm(file, { onProgress: (info) => setProgress({ kind: "extract", ...info }) });
      const duration = pcm.length / 16000;
      if (duration > MAX_PART_SECONDS * 1.1) {
        // Long audio: split into parts, like the video tab.
        setProgress({ kind: "extract", stage: "splitting" });
        await new Promise((r) => setTimeout(r, 0));
        const fileParts = splitPcmIntoParts(pcm, file.name, suggestPartSeconds(duration));
        items = fileParts.map((p, i) => ({ blob: p.blob, label: `Parte ${i + 1}`, name: p.name, offset: p.startSeconds }));
        setFileHint(`${formatTime(duration)} · dividido em ${fileParts.length} partes`);
      } else {
        items = [{ blob: file, label: "Áudio", name: file.name, pcm }];
      }
    } catch (e) {
      setProgress(null);
      setError(e instanceof Error ? e.message : "Não foi possível processar este arquivo de áudio.");
      setStatus("error");
      return;
    }
    await transcribeSources(items, { recordingName: file.name });
  }, [file, transcribeSources]);

  const sendPartToUpload = useCallback(
    (index: number) => {
      const part = parts[index];
      if (!part) return;
      const audioFile = new File([part.blob], part.name, { type: "audio/wav" });
      setFile(audioFile);
      setFileHint(videoName ? `áudio extraído de ${videoName}` : null);
      setFileUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(part.blob);
      });
      reset();
      setTab("upload");
    },
    [parts, reset, videoName],
  );

  /* ---------- Record tab ---------- */

  const stopStream = useCallback(() => {
    if (recTimerRef.current) {
      clearInterval(recTimerRef.current);
      recTimerRef.current = null;
    }
    try {
      if (recorderRef.current && recorderRef.current.state !== "inactive") {
        recorderRef.current.stop();
      }
    } catch {
      /* ignore */
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    recorderRef.current = null;
  }, []);

  const startRecording = useCallback(async () => {
    setError(null);
    setTranscript("");
    if (typeof MediaRecorder === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setError("Este navegador não permite gravar áudio. Envie um arquivo de áudio.");
      setStatus("error");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      streamRef.current = stream;

      const mimeType = pickMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      recorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = () => {
        if (recTimerRef.current) {
          clearInterval(recTimerRef.current);
          recTimerRef.current = null;
        }
        streamRef.current?.getTracks().forEach((t) => t.stop());
        streamRef.current = null;

        const type = recorder.mimeType || mimeType || "audio/webm";
        const blob = new Blob(chunksRef.current, { type });
        const ext = extFor(type);
        const now = new Date();
        const pad = (n: number) => String(n).padStart(2, "0");
        const name = `gravacao-${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}-${pad(now.getHours())}h${pad(now.getMinutes())}.${ext}`;

        // Save the recording first so it is never lost.
        recordedBlobRef.current = blob;
        setRecordedName(name);
        setRecordedUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return URL.createObjectURL(blob);
        });

        // Auto-download so the file lives on the user's machine immediately.
        try {
          downloadBlob(blob, name);
        } catch {
          /* download is best-effort */
        }

        if (blob.size < 2048) {
          setError("A gravação ficou muito curta ou vazia. Tente novamente.");
          setStatus("error");
          return;
        }
        void runTranscription(blob, name);
      };

      recorder.onerror = () => {
        setError("Ocorreu um erro durante a gravação. Tente novamente.");
        setStatus("error");
      };

      recorder.start(1000);
      forgetSpeakers();
      setRecSeconds(0);
      recTimerRef.current = setInterval(() => setRecSeconds((s) => s + 1), 1000);
      setStatus("recording");
    } catch {
      setError("Não foi possível acessar o microfone. Permita o acesso ao microfone e tente novamente.");
      setStatus("error");
    }
  }, [forgetSpeakers, runTranscription]);

  const stopRecording = useCallback(() => {
    const recorder = recorderRef.current;
    if (recTimerRef.current) {
      clearInterval(recTimerRef.current);
      recTimerRef.current = null;
    }
    if (!recorder || recorder.state === "inactive") {
      stopStream();
      setError("Gravação vazia. Tente novamente.");
      setStatus("error");
      return;
    }
    setStatus("transcribing");
    try {
      recorder.requestData?.();
    } catch {
      /* ignore */
    }
    recorder.stop(); // onstop saves the audio and starts the transcription
  }, [stopStream]);

  const retryTranscription = useCallback(() => {
    const blob = recordedBlobRef.current;
    if (blob) void runTranscription(blob, recordedName);
  }, [recordedName, runTranscription]);

  /* ---------- Helpers ---------- */

  const copyTranscript = useCallback(async () => {
    if (!transcript) return;
    try {
      await navigator.clipboard.writeText(shownTranscript.trim());
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* ignore */
    }
  }, [shownTranscript]);

  const busy = status === "transcribing" || status === "recording" || status === "extracting";

  useEffect(() => () => stopStream(), [stopStream]);

  const switchTab = (next: Tab) => {
    if (busy || next === tab) return;
    setTab(next);
    reset();
  };

  const wordCount = transcript
    .replace(/\[\d{1,2}:\d{2}(?::\d{2})?\]/g, "")
    .replace(/Falante \d+:/g, "")
    .replace(/— Parte \d+ —/g, "")
    .split(/\s+/)
    .filter(Boolean).length;
  // Many unclear words: the recording is hard for the model used (tests: ~1 in 4 words with
  // "Equilibrada" on spontaneous speech, far fewer mistakes with "Máxima").
  const marksAdvice =
    wordCount >= 60 && marks.length > 0.15 * wordCount
      ? usedModel !== "turbo" && caps?.webgpu && caps.fp16
        ? `Muitas palavras ficaram pouco claras: este áudio é difícil para a qualidade “${MODELS[usedModel ?? model].label}”. Transcreva de novo com a qualidade “Máxima”, que erra bem menos em falas espontâneas, sotaques e gravações ruins.`
        : usedModel !== "turbo"
          ? `Muitas palavras ficaram pouco claras: este áudio é difícil para a qualidade “${MODELS[usedModel ?? model].label}”. Num computador com placa de vídeo compatível, a qualidade “Máxima” erra bem menos.`
          : "Muitas palavras ficaram pouco claras: o áudio é difícil (baixo, com ruído ou falas ao mesmo tempo). Confira o texto com atenção."
      : "";

  return (
    <div className="paper-grain min-h-screen w-full">
      <div className="mx-auto flex min-h-screen max-w-3xl flex-col px-4 py-10 sm:px-8 sm:py-16">
        {/* Header */}
        <header className="mb-8 sm:mb-12">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-border bg-card/70 px-3 py-1 text-xs text-muted-foreground">
            <span className="inline-block size-1.5 rounded-full bg-primary" />
            Grátis, sem limites e sem enviar seus arquivos
          </div>
          <h1 className="text-4xl leading-[1.05] text-foreground sm:text-6xl">
            Extraia o áudio,
            <br />
            transforme em <span className="italic text-primary">texto</span>.
          </h1>
          <p className="mt-4 max-w-xl text-sm leading-relaxed text-muted-foreground sm:text-base">
            Separe o áudio de vídeos — ele é dividido em partes automaticamente — e transcreva cada
            parte, um arquivo de áudio ou uma gravação do microfone. A inteligência artificial roda no
            seu próprio navegador: nada é enviado para servidores e não há créditos nem limites.
          </p>
        </header>

        <EngineSettings
          model={model}
          onModel={chooseModel}
          language={language}
          onLanguage={chooseLanguage}
          caps={caps}
          cached={cached}
          disabled={busy}
        />

        <ContextPanel
          info={hearing}
          onInfo={setHearing}
          notes={contextNotes}
          onNotes={chooseContextNotes}
          vocabulary={vocabulary}
          onVocabulary={chooseVocabulary}
          autoCorrect={autoCorrectOn}
          onAutoCorrect={chooseAutoCorrect}
          review={reviewOn}
          onReview={chooseReview}
          rules={correctionRules}
          onRules={chooseRules}
          disabled={busy}
        />

        {/* Tabs */}
        <div className="mb-5 grid w-full grid-cols-3 items-center gap-1 rounded-2xl border border-border bg-card p-1 sm:inline-flex sm:w-fit sm:rounded-full">
          <TabButton active={tab === "video"} onClick={() => switchTab("video")}>
            Extrair de vídeo
          </TabButton>
          <TabButton active={tab === "upload"} onClick={() => switchTab("upload")}>
            Transcrever arquivo
          </TabButton>
          <TabButton active={tab === "record"} onClick={() => switchTab("record")}>
            Gravar áudio
          </TabButton>
        </div>

        {/* Main panel */}
        <Card className="overflow-hidden border-border bg-card/80 p-5 shadow-sm backdrop-blur-sm sm:p-8">
          {tab === "video" && (
            <div className="space-y-5">
              <DropZone
                dragging={draggingVideo}
                setDragging={setDraggingVideo}
                onFile={handleVideo}
                onClick={() => videoInputRef.current?.click()}
                disabled={busy}
                title="Arraste um vídeo aqui ou clique para escolher"
                lines={[
                  "MP4, MOV, M4V, WEBM, MKV, AVI, WMV, MPEG · até 2 GB",
                  "Antes de extrair, o app sugere o tamanho ideal de cada parte",
                ]}
              >
                <input
                  ref={videoInputRef}
                  type="file"
                  accept={VIDEO_ACCEPTED}
                  className="hidden"
                  onChange={(e) => {
                    void handleVideo(e.target.files?.[0] ?? null);
                    e.target.value = "";
                  }}
                />
              </DropZone>

              {pendingVideo && status !== "extracting" && (
                <PartSizeSuggestion
                  name={pendingVideo.file.name}
                  duration={pendingVideo.duration}
                  value={partSeconds}
                  onChange={setPartSeconds}
                  onCancel={() => {
                    setPendingVideo(null);
                    setVideoName(null);
                  }}
                  onConfirm={() => void startExtraction(pendingVideo.file, partSeconds, pendingVideo.duration)}
                />
              )}

              {parts.length > 0 && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-foreground">{videoName}</p>
                      <p className="text-xs text-muted-foreground">
                        {formatTime(videoDuration)} de áudio ·{" "}
                        {parts.length === 1 ? "1 parte" : `${parts.length} partes`}
                      </p>
                    </div>
                    {!busy && (
                      <button
                        onClick={() => {
                          clearParts();
                          setVideoName(null);
                          reset();
                        }}
                        className="text-xs text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                      >
                        Remover
                      </button>
                    )}
                  </div>

                  <div className="space-y-3">
                    {parts.map((part, i) => (
                      <div key={part.name} className="space-y-2 rounded-xl border border-border bg-muted/40 px-4 py-3">
                        <div className="flex items-center justify-between gap-3">
                          <div className="flex min-w-0 items-center gap-3">
                            <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
                              <AudioIcon className="size-4" />
                            </span>
                            <div className="min-w-0">
                              <p className="truncate text-sm font-medium text-foreground">{part.name}</p>
                              <p className="text-xs text-muted-foreground">
                                {formatBytes(part.blob.size)} · {formatTime(part.startSeconds)} –{" "}
                                {formatTime(part.endSeconds)}
                              </p>
                            </div>
                          </div>
                          {activePart === i && status === "transcribing" && (
                            <span className="shrink-0 text-xs text-primary">transcrevendo…</span>
                          )}
                        </div>
                        {partUrls[i] && <audio src={partUrls[i]} controls preload="none" className="w-full" />}
                        <div className="flex flex-wrap gap-3">
                          {partUrls[i] && (
                            <a
                              href={partUrls[i]}
                              download={part.name}
                              className="text-xs text-primary underline underline-offset-2"
                            >
                              Baixar WAV
                            </a>
                          )}
                          <button
                            onClick={() => transcribePart(i)}
                            disabled={busy}
                            className="text-xs text-muted-foreground underline underline-offset-2 hover:text-foreground disabled:opacity-50"
                          >
                            Transcrever esta parte
                          </button>
                          <button
                            onClick={() => sendPartToUpload(i)}
                            disabled={busy}
                            className="text-xs text-muted-foreground underline underline-offset-2 hover:text-foreground disabled:opacity-50"
                          >
                            Enviar para a aba de transcrição
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>

                  <SpeakerToggle checked={diarize} onChange={setDiarize} count={speakerCount} onCount={chooseSpeakerCount} participants={participants.length} disabled={busy} />

                  <Button onClick={transcribeAllParts} disabled={busy} className="w-full" size="lg">
                    {status === "transcribing"
                      ? "Transcrevendo…"
                      : parts.length > 1
                        ? `Transcrever todas as ${parts.length} partes`
                        : "Transcrever o áudio"}
                  </Button>
                </div>
              )}
            </div>
          )}

          {tab === "upload" && (
            <div className="space-y-5">
              <DropZone
                dragging={draggingAudio}
                setDragging={setDraggingAudio}
                onFile={handleAudioFile}
                onClick={() => fileInputRef.current?.click()}
                disabled={busy}
                title="Arraste um áudio aqui ou clique para escolher"
                lines={[
                  "MP3, WAV, M4A, OGG, OPUS, AAC, FLAC · até 1 GB",
                  "Áudios com mais de 10 minutos são divididos em partes automaticamente",
                ]}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept={AUDIO_ACCEPTED}
                  className="hidden"
                  onChange={(e) => {
                    handleAudioFile(e.target.files?.[0] ?? null);
                    e.target.value = "";
                  }}
                />
              </DropZone>

              {file && (
                <div className="space-y-3 rounded-xl border border-border bg-muted/40 px-4 py-3">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
                        <AudioIcon className="size-4" />
                      </span>
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-foreground">{file.name}</p>
                        <p className="text-xs text-muted-foreground">
                          {formatBytes(file.size)}
                          {fileHint ? ` · ${fileHint}` : ""}
                        </p>
                      </div>
                    </div>
                    {!busy && (
                      <button
                        onClick={() => {
                          setFile(null);
                          setFileHint(null);
                          setFileUrl((prev) => {
                            if (prev) URL.revokeObjectURL(prev);
                            return null;
                          });
                          reset();
                        }}
                        className="text-xs text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                      >
                        Remover
                      </button>
                    )}
                  </div>
                  {fileUrl && <audio src={fileUrl} controls preload="metadata" className="w-full" />}
                </div>
              )}

              <SpeakerToggle checked={diarize} onChange={setDiarize} count={speakerCount} onCount={chooseSpeakerCount} participants={participants.length} disabled={busy} />

              <Button onClick={() => void transcribeUpload()} disabled={!file || busy} className="w-full" size="lg">
                {status === "extracting"
                  ? "Preparando…"
                  : status === "transcribing"
                    ? "Transcrevendo…"
                    : "Transcrever áudio"}
              </Button>
            </div>
          )}

          {tab === "record" && (
            <div className="flex flex-col items-center space-y-6 py-6">
              <SpeakerToggle checked={diarize} onChange={setDiarize} count={speakerCount} onCount={chooseSpeakerCount} participants={participants.length} disabled={busy} />

              <div className="relative flex size-28 items-center justify-center">
                <button
                  onClick={status === "recording" ? stopRecording : startRecording}
                  disabled={status === "transcribing" || status === "extracting"}
                  className={`relative z-10 flex size-20 items-center justify-center rounded-full transition-all focus:outline-none focus-visible:ring-4 focus-visible:ring-ring/30 disabled:opacity-50 ${
                    status === "recording"
                      ? "bg-destructive text-destructive-foreground"
                      : "bg-primary text-primary-foreground hover:scale-105"
                  }`}
                  aria-label={status === "recording" ? "Parar gravação" : "Iniciar gravação"}
                >
                  {status === "recording" ? (
                    <span className="block size-6 rounded-[4px] bg-white" />
                  ) : (
                    <MicIcon className="size-7" />
                  )}
                </button>
                {status === "recording" && (
                  <span className="recorder-pulse absolute inset-0 rounded-full bg-destructive/20" />
                )}
              </div>

              <div className="text-center">
                {status === "recording" ? (
                  <>
                    <p className="font-mono text-2xl text-foreground tabular-nums">{formatTime(recSeconds)}</p>
                    <p className="mt-1 text-xs text-muted-foreground">Gravando… toque para parar</p>
                  </>
                ) : status === "transcribing" ? (
                  <p className="text-sm text-muted-foreground">Transcrevendo sua gravação…</p>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    Toque no botão para começar a gravar pelo microfone
                  </p>
                )}
              </div>

              {status === "recording" && (
                <Button onClick={stopRecording} variant="destructive" size="lg">
                  Parar gravação
                </Button>
              )}

              {recordedUrl && status !== "recording" && (
                <div className="w-full space-y-3 rounded-xl border border-border bg-muted/40 p-4">
                  <p className="text-xs text-muted-foreground">
                    Gravação salva — você pode ouvir, baixar ou transcrever novamente.
                  </p>
                  <audio src={recordedUrl} controls className="w-full" />
                  <div className="flex flex-wrap gap-3">
                    <a href={recordedUrl} download={recordedName} className="text-xs text-primary underline underline-offset-2">
                      Baixar áudio
                    </a>
                    <button
                      onClick={retryTranscription}
                      disabled={busy}
                      className="text-xs text-muted-foreground underline underline-offset-2 hover:text-foreground disabled:opacity-50"
                    >
                      Transcrever novamente
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {progress && (
            <ProgressPanel
              progress={progress}
              modelLabel={MODELS[model].label}
              onCancel={progress.kind === "transcribe" ? cancelWork : undefined}
            />
          )}
        </Card>

        {/* Error */}
        {error && (
          <div
            role="alert"
            className="mt-4 whitespace-pre-line break-words rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive"
          >
            {error}
          </div>
        )}

        {/* Result */}
        {(transcript || status === "transcribing") && (
          <div className="mt-6">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-medium uppercase tracking-wide text-muted-foreground">Transcrição</h2>
              {transcript && status !== "transcribing" && (
                <div className="flex flex-wrap items-center gap-4">
                  <button
                    onClick={copyTranscript}
                    className="inline-flex items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
                  >
                    {copied ? <CheckIcon className="size-3.5" /> : <CopyIcon className="size-3.5" />}
                    {copied ? "Copiado!" : "Copiar"}
                  </button>
                  <button
                    onClick={() => {
                      setDraft(shownTranscript);
                      setEditing(true);
                    }}
                    disabled={editing}
                    className="text-xs text-muted-foreground transition-colors hover:text-foreground disabled:opacity-50"
                  >
                    Corrigir texto
                  </button>
                  <button
                    onClick={downloadText}
                    className="text-xs text-muted-foreground transition-colors hover:text-foreground"
                  >
                    Baixar .txt
                  </button>
                  {sources.length > 0 && (
                    <button
                      onClick={() => void exportInteractive()}
                      disabled={exporting}
                      className="text-xs text-primary underline-offset-2 hover:underline disabled:opacity-50"
                    >
                      {exporting ? "Gerando…" : "Baixar transcrição interativa"}
                    </button>
                  )}
                </div>
              )}
            </div>
            {autoCorrectOn && status !== "transcribing" && rawTranscript && (
              <CorrectionsPanel
                all={correction.all}
                undone={undoneCorrections}
                frozen={correctionsFrozen}
                onToggle={(key) =>
                  setUndoneCorrections((prev) => {
                    const next = new Set(prev);
                    if (next.has(key)) next.delete(key);
                    else next.add(key);
                    return next;
                  })
                }
              />
            )}
            {reviewActive && rawTranscript && (
              <ReviewPanel
                review={review}
                state={reviewState}
                undone={reviewUndone}
                stale={!!review && review.base !== correction.text}
                multipart={sources.length > 1}
                onRun={() => void runReview()}
                onStop={() => transcriber.stopReview()}
                onListen={(item) => item.seconds !== null && seekTo(item.part, item.seconds)}
                onToggle={(key) =>
                  setReviewUndone((prev) => {
                    const next = new Set(prev);
                    if (next.has(key)) next.delete(key);
                    else next.add(key);
                    return next;
                  })
                }
                onReport={() =>
                  downloadBlob(
                    new Blob([correctionReport(recording.name, correction.all, undoneCorrections, review, reviewUndone, sources.length > 1)], {
                      type: "text/plain;charset=utf-8",
                    }),
                    `relatorio-correcoes-${new Date().toISOString().slice(0, 10)}.txt`,
                  )
                }
              />
            )}
            {status !== "transcribing" && transcript.trim() && (
              <MarksPanel
                marks={marks}
                on={marksOn}
                onToggle={chooseMarks}
                checking={spell.checking}
                error={spell.error}
                multipart={sources.length > 1}
                clickable={sources.length > 0}
                advice={marksAdvice}
                onListen={(m) => m.seconds !== null && seekTo(m.part, m.seconds)}
                onReport={() =>
                  downloadBlob(
                    new Blob([marksReport(recording.name, marks, sources.length > 1)], { type: "text/plain;charset=utf-8" }),
                    `palavras-a-conferir-${new Date().toISOString().slice(0, 10)}.txt`,
                  )
                }
              />
            )}
            {status !== "transcribing" && speakersIn(transcript).length > 0 && (
              <SpeakerNamesPanel
                speakers={speakersIn(transcript)}
                counts={paragraphsPerSpeaker(transcript)}
                names={speakerNames}
                onName={(n, name) => setSpeakerNames((prev) => ({ ...prev, [n]: name }))}
                onListen={(n) => {
                  const at = firstAppearance(transcript, n);
                  if (at) seekTo(at.part, at.seconds);
                }}
              />
            )}
            {sources.length > 0 && (
              <div className="mb-4 space-y-2 rounded-2xl border border-border bg-muted/40 p-4">
                <p className="text-xs text-muted-foreground">
                  Clique em um horário como <span className="font-medium">[00:12]</span> no texto para ouvir
                  esse trecho do áudio.
                </p>
                <audio
                  ref={playerRef}
                  src={sources[sourceIndex]?.url}
                  onLoadedMetadata={handlePlayerLoaded}
                  controls
                  className="w-full"
                />
                {sources.length > 1 && (
                  <div className="flex flex-wrap gap-2">
                    {sources.map((s, i) => (
                      <button
                        key={s.url}
                        onClick={() => seekTo(i, 0)}
                        className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                          i === sourceIndex
                            ? "border-primary bg-primary/10 text-primary"
                            : "border-border text-muted-foreground hover:text-foreground"
                        }`}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
            <div className="rounded-2xl border border-border bg-card/80 p-5 shadow-sm backdrop-blur-sm sm:p-8">
              {editing ? (
                <div className="space-y-3">
                  <p className="text-xs text-muted-foreground">
                    Corrija palavras à vontade. Mantenha os horários entre colchetes, como [00:12], para que continuem
                    clicáveis.
                  </p>
                  <textarea
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                    aria-label="Texto da transcrição"
                    className="min-h-[24rem] w-full rounded-xl border border-border bg-background p-3 font-sans text-[15px] leading-relaxed text-foreground focus:outline-none focus-visible:ring-4 focus-visible:ring-ring/30"
                  />
                  <div className="flex justify-end gap-2">
                    <Button variant="ghost" size="sm" onClick={() => setEditing(false)}>
                      Cancelar
                    </Button>
                    <Button
                      size="sm"
                      onClick={() => {
                        setTranscript(restoreSpeakerLabels(draft, speakerNames));
                        if (autoCorrectOn) setCorrectionsFrozen(true);
                        setEditing(false);
                      }}
                    >
                      Salvar correções
                    </Button>
                  </div>
                </div>
              ) : (
              <div className="text-[15px] leading-relaxed text-foreground">
                <TranscriptText
                  transcript={transcript}
                  marks={marksOn ? marks : []}
                  clickable={sources.length > 0}
                  onSeek={seekTo}
                  names={speakerNames}
                  onChangeSpeaker={
                    status === "transcribing" ? undefined : (line, n) => setTranscript((t) => setLineSpeaker(t, line, n))
                  }
                />
                {status === "transcribing" && transcript && (
                  <span className="caret-blink ml-0.5 inline-block font-bold text-primary">▋</span>
                )}
              </div>
              )}
              {status === "transcribing" && !transcript && (
                <p className="text-sm text-muted-foreground">Ouvindo o áudio…</p>
              )}
            </div>
            {status === "done" && speakerNotice && (
              <p className="mt-3 text-center text-xs text-destructive">{speakerNotice}</p>
            )}
            {status === "done" && (
              <p className="mt-3 text-center text-xs text-muted-foreground">
                Pronto! {wordCount} palavras
                {detectedLanguage ? ` · idioma detectado: ${LANGUAGE_NAMES[detectedLanguage] ?? detectedLanguage}` : ""}.
              </p>
            )}
            {status === "done" && transcript && !ataOpen && (
              <div className="mt-6 flex flex-col items-center gap-2 rounded-2xl border border-dashed border-primary/40 bg-primary/5 p-5 text-center">
                <p className="text-sm text-foreground">Esta transcrição é de uma audiência?</p>
                <Button onClick={() => setAtaOpen(true)}>Transformar em ata de audiência</Button>
                <p className="text-xs text-muted-foreground">
                  Com data, horário, comissão, presentes e encerramento — mantendo cada frase ligada ao segundo exato da
                  gravação.
                </p>
              </div>
            )}
            {status === "done" && transcript && ataOpen && (
              <AtaPanel
                info={hearing}
                onInfo={setHearing}
                transcript={transcript}
                names={speakerNames}
                onName={(n, name) => setSpeakerNames((prev) => ({ ...prev, [n]: name }))}
                sources={sources.map((s) => ({ label: s.label, blob: s.blob, offset: s.offset }))}
                recording={recording}
                onSeek={seekAbsolute}
                onListenSpeaker={(n) => {
                  const at = firstAppearance(transcript, n);
                  if (at) seekTo(at.part, at.seconds);
                }}
              />
            )}
          </div>
        )}

        <footer className="mt-auto pt-12 text-center text-xs text-muted-foreground">
          Transcrição por IA (Whisper) executada no seu navegador · seus arquivos não saem do seu computador
        </footer>
      </div>
    </div>
  );
}

/* ---------- Engine settings ---------- */

function EngineSettings({
  model,
  onModel,
  language,
  onLanguage,
  caps,
  cached,
  disabled,
}: {
  model: ModelKey;
  onModel: (m: ModelKey) => void;
  language: string;
  onLanguage: (code: string) => void;
  caps: Capabilities | null;
  cached: Record<ModelKey, boolean>;
  disabled: boolean;
}) {
  const device = caps?.webgpu ? "webgpu" : "wasm";
  const keys = Object.keys(MODELS) as ModelKey[];
  const current = MODELS[model];

  return (
    <section className="mb-6 space-y-4 rounded-2xl border border-border bg-card/70 p-4 sm:p-5">
      <div className="grid gap-4 sm:grid-cols-[1fr_auto] sm:items-end">
        <div>
          <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
            Qualidade da transcrição
          </p>
          <div className="grid grid-cols-3 gap-1 rounded-xl border border-border bg-muted/40 p-1" role="radiogroup">
            {keys.map((k) => {
              // "Máxima" needs a GPU with 16-bit support; otherwise it would need a 2.4 GB model.
              const unavailable = !!MODELS[k].needsWebGPU && caps !== null && (!caps.webgpu || !caps.fp16);
              return (
                <button
                  key={k}
                  type="button"
                  role="radio"
                  aria-checked={model === k}
                  disabled={disabled || unavailable}
                  onClick={() => onModel(k)}
                  title={unavailable ? "Precisa de placa de vídeo compatível (WebGPU)" : MODELS[k].hint}
                  className={`rounded-lg px-2 py-1.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                    model === k ? "bg-card text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {MODELS[k].label}
                </button>
              );
            })}
          </div>
        </div>
        <label className="block">
          <span className="mb-2 block text-xs font-medium uppercase tracking-wide text-muted-foreground">Idioma</span>
          <select
            value={language}
            disabled={disabled}
            onChange={(e) => onLanguage(e.target.value)}
            className="h-10 w-full rounded-xl border border-border bg-card px-3 text-sm text-foreground disabled:opacity-50 sm:w-56"
          >
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="text-xs leading-relaxed text-muted-foreground">
        <span className="font-medium text-foreground">{current.label}</span> — {current.hint}.{" "}
        {cached[model]
          ? "Modelo já baixado neste navegador."
          : `Na primeira vez o modelo é baixado (${current.size[device]}) e fica salvo no navegador.`}{" "}
        {caps === null
          ? ""
          : caps.webgpu
            ? "Usando a placa de vídeo (WebGPU) — rápido."
            : "Sem placa de vídeo compatível: usa o processador, o que pode levar mais ou menos o tempo do próprio áudio."}
        {caps?.webgpu && caps.fp16 && model !== "turbo"
          ? " Sua placa de vídeo aceita a qualidade Máxima, que erra menos (download maior)."
          : ""}
      </p>
    </section>
  );
}

function ProgressPanel({
  progress,
  modelLabel,
  onCancel,
}: {
  progress: Progress;
  modelLabel: string;
  onCancel?: () => void;
}) {
  let label = "";
  let ratio: number | null = null;

  if (progress.kind === "extract") {
    if (progress.stage === "loading") label = "Carregando o extrator de áudio (≈ 30 MB, só na primeira vez)…";
    else if (progress.stage === "splitting") label = "Dividindo o áudio em partes…";
    else {
      label = "Extraindo o áudio… arquivos longos podem levar alguns minutos.";
      ratio = progress.ratio ?? null;
    }
  } else {
    const partLabel = progress.parts > 1 ? ` · parte ${progress.part + 1} de ${progress.parts}` : "";
    if (progress.stage === "loading") {
      if (progress.bytes > 0 && progress.loaded < progress.bytes) {
        label = `Baixando o modelo de IA “${modelLabel}” (só na primeira vez) · ${formatBytes(progress.loaded)} de ${formatBytes(progress.bytes)}`;
        ratio = progress.loaded / progress.bytes;
      } else {
        label = "Carregando o modelo de IA…";
      }
    } else if (progress.stage === "diarizing") {
      if (progress.bytes > 0 && progress.loaded < progress.bytes) {
        label = `Baixando o reconhecedor de vozes (só na primeira vez) · ${formatBytes(progress.loaded)} de ${formatBytes(progress.bytes)}`;
        ratio = progress.loaded / progress.bytes;
      } else {
        ratio = progress.total > 0 ? progress.done / progress.total : null;
        label = `Reconhecendo as vozes${partLabel}${ratio !== null ? ` · ${Math.round(ratio * 100)}%` : "…"}`;
      }
    } else if (progress.stage === "grouping") {
      label = progress.parts > 1 ? "Juntando as vozes de todas as partes…" : "Juntando as vozes…";
    } else if (progress.stage === "detecting") {
      label = "Detectando o idioma…";
    } else {
      ratio = progress.total > 0 ? progress.done / progress.total : 0;
      label = `Transcrevendo${partLabel} · ${Math.round((ratio ?? 0) * 100)}%`;
    }
  }

  return (
    <div className="mt-5 space-y-2 rounded-xl border border-primary/30 bg-primary/5 p-4" aria-live="polite">
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm text-foreground">{label}</p>
        {onCancel && (
          <Button variant="ghost" size="sm" onClick={onCancel}>
            Parar
          </Button>
        )}
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-muted">
        {ratio === null ? (
          <div className="h-full w-1/3 animate-pulse rounded-full bg-primary/60" />
        ) : (
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-300"
            style={{ width: `${Math.max(2, Math.min(100, ratio * 100))}%` }}
          />
        )}
      </div>
    </div>
  );
}

function DropZone({
  dragging,
  setDragging,
  onFile,
  onClick,
  disabled,
  title,
  lines,
  children,
}: {
  dragging: boolean;
  setDragging: (v: boolean) => void;
  onFile: (f: File | null) => void;
  onClick: () => void;
  disabled?: boolean;
  title: string;
  lines: string[];
  children?: ReactNode;
}) {
  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled}
      onClick={() => !disabled && onClick()}
      onKeyDown={(e) => {
        if (!disabled && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          onClick();
        }
      }}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!disabled) onFile(e.dataTransfer.files?.[0] ?? null);
      }}
      className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition-colors ${
        disabled
          ? "cursor-not-allowed border-border opacity-60"
          : dragging
            ? "cursor-pointer border-primary bg-primary/5"
            : "cursor-pointer border-border hover:border-primary/50 hover:bg-muted/40"
      }`}
    >
      <UploadIcon className="size-8 text-muted-foreground" />
      <p className="mt-3 text-sm font-medium text-foreground">{title}</p>
      {lines.map((l) => (
        <p key={l} className="mt-1 text-xs text-muted-foreground">
          {l}
        </p>
      ))}
      {children}
    </div>
  );
}

function SpeakerToggle({
  checked,
  onChange,
  count,
  onCount,
  participants = 0,
  disabled,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  count: string;
  onCount: (v: string) => void;
  /** People listed in the context of the hearing. */
  participants?: number;
  disabled?: boolean;
}) {
  return (
    <div
      className={`w-full max-w-md space-y-3 rounded-xl border border-border bg-muted/40 px-4 py-3 text-sm transition-colors ${
        disabled ? "opacity-50" : "hover:border-primary/50"
      }`}
    >
      <label className={`flex items-start gap-2.5 ${disabled ? "cursor-not-allowed" : "cursor-pointer"}`}>
        <input
          type="checkbox"
          checked={checked}
          disabled={disabled}
          onChange={(e) => onChange(e.target.checked)}
          className="mt-0.5 size-4 accent-primary"
        />
        <span>
          <span className="font-medium text-foreground">Identificar falantes</span>
          <span className="block text-xs text-muted-foreground">
            Reconhece cada voz no áudio inteiro: a mesma pessoa mantém o mesmo número (Falante 1, Falante 2…)
            em todas as partes.
          </span>
        </span>
      </label>
      {checked && (
        <label className="flex flex-wrap items-center gap-2 pl-6.5 text-xs text-muted-foreground">
          Quantas pessoas falam?
          <select
            value={count}
            disabled={disabled}
            onChange={(e) => onCount(e.target.value)}
            className="h-8 rounded-lg border border-border bg-card px-2 text-xs text-foreground"
          >
            <option value="auto">Detectar automaticamente</option>
            {["2", "3", "4", "5", "6"].map((n) => (
              <option key={n} value={n}>
                {n} pessoas
              </option>
            ))}
          </select>
          <span className="basis-full">Se você souber, informar deixa a separação mais precisa.</span>
          {count === "auto" && participants >= 2 && participants <= 6 && (
            <button
              type="button"
              disabled={disabled}
              onClick={() => onCount(String(participants))}
              className="basis-full text-left text-primary underline-offset-2 hover:underline"
            >
              Usar {participants} pessoas (participantes informados no contexto)
            </button>
          )}
        </label>
      )}
    </div>
  );
}

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      className={`rounded-xl px-2 py-2 text-[13px] font-medium leading-tight transition-colors sm:rounded-full sm:px-4 sm:py-1.5 sm:text-sm ${
        active ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"
      }`}
    >
      {children}
    </button>
  );
}

/* ---------- Icons (inline, no dependency) ---------- */

function UploadIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 16V4" />
      <path d="m7 9 5-5 5 5" />
      <path d="M5 16v3a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-3" />
    </svg>
  );
}

function MicIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10a7 7 0 0 0 14 0" />
      <path d="M12 17v5" />
    </svg>
  );
}

function AudioIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M9 18V6l11-2v12" />
      <circle cx="6" cy="18" r="3" />
      <circle cx="17" cy="16" r="3" />
    </svg>
  );
}

function CopyIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15V5a2 2 0 0 1 2-2h10" />
    </svg>
  );
}

function CheckIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <path d="m20 6-11 11-5-5" />
    </svg>
  );
}

/* ---------- Transcript with clickable timestamps ---------- */

const speakerColor = (n: number) => `var(--sp${((n - 1) % 6) + 1})`;

function markTitle(m: Mark) {
  const options = m.options.length ? ` Pode ser: ${m.options.join(", ")}.` : "";
  const sure = m.prob !== null ? ` A IA teve ${Math.round(m.prob * 100)}% de certeza.` : "";
  return m.kind === "inexistente"
    ? `Palavra não encontrada no dicionário.${options}${sure} Confira no áudio.`
    : `A IA não ouviu esta palavra com clareza.${sure}${options} Confira no áudio.`;
}

function TranscriptText({
  transcript,
  clickable,
  onSeek,
  names,
  onChangeSpeaker,
  marks = [],
}: {
  transcript: string;
  clickable: boolean;
  onSeek: (partIndex: number, seconds: number) => void;
  names: Record<number, string>;
  /** When set, clicking a speaker name lets the user give that paragraph to someone else. */
  onChangeSpeaker?: (lineIndex: number, speaker: number) => void;
  /** Words to check, shown in red (clicking one plays its sentence). */
  marks?: Mark[];
}) {
  const [menuLine, setMenuLine] = useState<number | null>(null);
  const lines = transcript.split("\n");
  const marksByLine = new Map<number, Mark[]>();
  for (const m of marks) marksByLine.set(m.line, [...(marksByLine.get(m.line) ?? []), m]);
  /** A piece of line `li` (starting at column `from`) with its words to check in red. */
  const withMarks = (li: number, text: string, from: number): ReactNode => {
    const list = marksByLine.get(li)?.filter((m) => m.start >= from && m.end <= from + text.length);
    if (!list?.length) return text;
    const out: ReactNode[] = [];
    let at = 0;
    for (const m of list) {
      out.push(text.slice(at, m.start - from));
      const word = text.slice(m.start - from, m.end - from);
      const className =
        "rounded-sm font-medium text-destructive underline decoration-destructive/60 decoration-wavy decoration-1 underline-offset-[3px]";
      out.push(
        clickable && m.seconds !== null ? (
          <button
            key={`m${m.start}`}
            type="button"
            onClick={() => onSeek(m.part, m.seconds!)}
            title={`${markTitle(m)} Clique para ouvir.`}
            className={`${className} hover:bg-destructive/10`}
          >
            {word}
          </button>
        ) : (
          <span key={`m${m.start}`} title={markTitle(m)} className={className}>
            {word}
          </span>
        ),
      );
      at = m.end - from;
    }
    out.push(text.slice(at));
    return out;
  };
  const speakers = speakersIn(transcript);
  const newSpeaker = (speakers.at(-1) ?? 0) + 1;
  let partIndex = 0;

  return (
    <div className="space-y-1.5">
      {lines.map((line, li) => {
        const header = line.trim().match(PART_HEADER_RE);
        if (header) {
          partIndex = Number(header[1]) - 1;
          return (
            <p key={li} className="pt-3 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {line.trim()}
            </p>
          );
        }

        const match = line.match(TIMESTAMP_RE);
        if (match && match.index !== undefined) {
          const seconds = stampToSeconds(match[1]!, match[2]!, match[3]);
          const before = line.slice(0, match.index);
          let after = line.slice(match.index + match[0].length);
          let afterAt = match.index + match[0].length;
          const thisPart = partIndex;

          let who: ReactNode = null;
          const sp = after.match(/^(\s*)Falante (\d+):/);
          if (sp) {
            const n = Number(sp[2]);
            after = after.slice(sp[0].length);
            afterAt += sp[0].length;
            const label = speakerLabel(n, names);
            who =
              menuLine === li && onChangeSpeaker ? (
                <select
                  autoFocus
                  value={n}
                  aria-label="Quem disse este trecho"
                  onChange={(e) => {
                    onChangeSpeaker(li, Number(e.target.value));
                    setMenuLine(null);
                  }}
                  onBlur={() => setMenuLine(null)}
                  className="mx-1 h-7 rounded-md border border-border bg-card px-1 text-sm text-foreground"
                >
                  {speakers.map((k) => (
                    <option key={k} value={k}>
                      {speakerLabel(k, names)}
                    </option>
                  ))}
                  <option value={newSpeaker}>+ Novo falante (Falante {newSpeaker})</option>
                </select>
              ) : onChangeSpeaker ? (
                <button
                  type="button"
                  onClick={() => setMenuLine(li)}
                  title="Clique para trocar quem disse este trecho"
                  className="ml-1 font-semibold underline decoration-dotted decoration-1 underline-offset-4 hover:decoration-solid"
                  style={{ color: speakerColor(n) }}
                >
                  {label}:
                </button>
              ) : (
                <span className="ml-1 font-semibold" style={{ color: speakerColor(n) }}>
                  {label}:
                </span>
              );
          }

          // Times inside the paragraph (one per sentence) are clickable too.
          const inline: ReactNode[] = [];
          let last = 0;
          for (const m of after.matchAll(TIMESTAMP_GLOBAL_RE)) {
            inline.push(<Fragment key={`s${last}`}>{withMarks(li, after.slice(last, m.index), afterAt + last)}</Fragment>);
            const at = stampToSeconds(m[1]!, m[2]!, m[3]);
            inline.push(
              clickable ? (
                <button
                  key={`t${m.index}`}
                  type="button"
                  onClick={() => onSeek(thisPart, at)}
                  title="Ouvir a partir desta frase"
                  className="mx-0.5 rounded px-0.5 font-mono text-[0.72em] text-primary/70 transition-colors hover:bg-primary/10 hover:text-primary"
                >
                  {m[0]}
                </button>
              ) : (
                <span key={`t${m.index}`} className="font-mono text-[0.72em] text-muted-foreground">
                  {m[0]}
                </span>
              ),
            );
            last = m.index! + m[0].length;
          }
          inline.push(<Fragment key={`s${last}`}>{withMarks(li, after.slice(last), afterAt + last)}</Fragment>);

          return (
            <p key={li} className="whitespace-pre-wrap">
              {before}
              {clickable ? (
                <button
                  type="button"
                  onClick={() => onSeek(thisPart, seconds)}
                  title="Ouvir a partir deste trecho"
                  className="mx-0.5 inline-flex items-center rounded-md bg-primary/10 px-1.5 py-0.5 font-mono text-[0.8em] font-medium text-primary transition-colors hover:bg-primary/20"
                >
                  {match[0]}
                </button>
              ) : (
                <span className="font-mono text-[0.8em] text-muted-foreground">{match[0]}</span>
              )}
              {who}
              {inline}
            </p>
          );
        }

        if (!line.trim()) return <div key={li} className="h-2" />;
        return (
          <p key={li} className="whitespace-pre-wrap">
            {withMarks(li, line, 0)}
          </p>
        );
      })}
    </div>
  );
}

function CorrectionsPanel({
  all,
  undone,
  frozen,
  onToggle,
}: {
  all: Correction[];
  undone: Set<string>;
  frozen: boolean;
  onToggle: (key: string) => void;
}) {
  const kinds: Record<Correction["kind"], string> = { nome: "nome", termo: "termo", regra: "sua regra" };
  if (frozen) {
    return (
      <p className="mb-4 rounded-2xl border border-border bg-muted/40 p-4 text-xs text-muted-foreground">
        As correções automáticas foram incorporadas ao texto quando você o corrigiu manualmente.
      </p>
    );
  }
  if (all.length === 0) {
    return (
      <p className="mb-4 rounded-2xl border border-border bg-muted/40 p-4 text-xs text-muted-foreground">
        Correção automática ligada: nenhuma palavra precisou ser corrigida. Informe participantes e termos no
        contexto da audiência para que ela tenha o que conferir.
      </p>
    );
  }
  const active = all.filter((c) => !undone.has(c.key)).reduce((n, c) => n + c.count, 0);
  return (
    <details className="mb-4 rounded-2xl border border-border bg-muted/40 p-4" open aria-label="Correções automáticas">
      <summary className="cursor-pointer text-sm font-medium text-foreground">
        {active} {active === 1 ? "palavra corrigida" : "palavras corrigidas"} automaticamente
        <span className="ml-2 text-xs font-normal text-muted-foreground">confira e desfaça o que não estiver certo</span>
      </summary>
      <ul className="mt-3 space-y-1.5">
        {all.map((c) => {
          const off = undone.has(c.key);
          return (
            <li key={c.key} className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
              <span className={off ? "text-foreground" : "text-muted-foreground line-through"}>{c.from}</span>
              <span aria-hidden="true" className="text-muted-foreground">→</span>
              <span className={off ? "text-muted-foreground line-through" : "font-medium text-foreground"}>{c.to}</span>
              <span className="text-xs text-muted-foreground">
                {c.count}× · {kinds[c.kind]}
              </span>
              <button
                type="button"
                onClick={() => onToggle(c.key)}
                className="ml-auto text-xs text-primary underline-offset-2 hover:underline"
              >
                {off ? "Refazer" : "Desfazer"}
              </button>
            </li>
          );
        })}
      </ul>
    </details>
  );
}

function markStamp(m: Mark, multipart: boolean) {
  const time = m.seconds === null ? "" : formatStamp(m.seconds);
  return multipart ? `Parte ${m.part + 1} ${time}`.trim() : time;
}

const MARK_KIND: Record<Mark["kind"], string> = {
  inexistente: "não existe no dicionário",
  incerta: "pouco clara no áudio",
};

/** Plain-text list of the words to check, with the time of each in the audio. */
function marksReport(file: string, marks: Mark[], multipart: boolean): string {
  const lines = [`Palavras a conferir — ${new Date().toLocaleString("pt-BR")}`];
  if (file) lines.push(`Gravação: ${file}`);
  lines.push(
    "",
    "Palavras que não existem no dicionário ou que a IA não ouviu com clareza. Ouça cada trecho e corrija se preciso.",
    "",
  );
  if (!marks.length) lines.push("(nenhuma)");
  for (const m of marks) {
    const sure = m.prob !== null ? `, ${Math.round(m.prob * 100)}% de certeza` : "";
    const options = m.options.length ? ` — pode ser: ${m.options.join(", ")}` : "";
    lines.push(`${markStamp(m, multipart) || "—"} «${m.word}» (${MARK_KIND[m.kind]}${sure})${options} — ${m.snippet}`);
  }
  return lines.join("\n") + "\n";
}

function MarksPanel({
  marks,
  on,
  onToggle,
  checking,
  error,
  multipart,
  clickable,
  onListen,
  onReport,
  advice,
}: {
  marks: Mark[];
  on: boolean;
  onToggle: (on: boolean) => void;
  checking: boolean;
  error: string;
  multipart: boolean;
  clickable: boolean;
  onListen: (m: Mark) => void;
  onReport: () => void;
  /** Shown when there are too many marks (e.g. to suggest a better model). */
  advice: string;
}) {
  const missing = marks.filter((m) => m.kind === "inexistente").length;
  const unclear = marks.length - missing;
  const box = "mb-4 space-y-3 rounded-2xl border border-border bg-muted/40 p-4";
  const toggle = (
    <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
      <input type="checkbox" checked={on} onChange={(e) => onToggle(e.target.checked)} className="h-4 w-4 accent-primary" />
      Destacar em vermelho no texto
    </label>
  );
  if (!marks.length) {
    return (
      <section className={box} aria-label="Palavras a conferir" aria-live="polite">
        <p className="text-sm text-foreground">
          {checking
            ? "Conferindo as palavras da transcrição…"
            : error
              ? `Não foi possível conferir as palavras no dicionário: ${error}`
              : "Nenhuma palavra duvidosa: todas existem no dicionário e a IA as ouviu com clareza."}
        </p>
      </section>
    );
  }
  return (
    <details className={box} aria-label="Palavras a conferir">
      <summary className="cursor-pointer text-sm font-medium text-foreground">
        <span className="text-destructive">{marks.length}</span> {marks.length === 1 ? "palavra" : "palavras"} a conferir
        <span className="ml-2 text-xs font-normal text-muted-foreground">
          {[
            missing ? `${missing} fora do dicionário` : "",
            unclear ? `${unclear} ${unclear === 1 ? "pouco clara" : "pouco claras"} no áudio` : "",
          ]
            .filter(Boolean)
            .join(" · ")}
          {checking ? " · conferindo…" : ""}
        </span>
        {advice && <span className="mt-2 block text-xs font-normal leading-relaxed text-foreground">{advice}</span>}
      </summary>
      <p className="text-xs text-muted-foreground">
        As palavras em <span className="font-medium text-destructive underline decoration-wavy">vermelho</span> não
        existem no dicionário ou não foram ouvidas com clareza pela IA.{" "}
        {clickable ? "Clique numa delas para ouvir o trecho e corrija se preciso." : "Confira-as no áudio."} Ao
        corrigir uma palavra, a marcação some.
      </p>
      {toggle}
      <ul className="max-h-80 space-y-2 overflow-y-auto pr-1">
        {marks.map((m) => (
          <li key={`${m.line}:${m.start}`} className="flex flex-wrap items-baseline gap-x-2 gap-y-1 text-sm">
            <button
              type="button"
              onClick={() => onListen(m)}
              disabled={!clickable || m.seconds === null}
              title="Ouvir este trecho"
              className="shrink-0 rounded-md bg-primary/10 px-1.5 py-0.5 font-mono text-[0.75em] text-primary hover:bg-primary/20 disabled:opacity-40"
            >
              {markStamp(m, multipart) || "—"}
            </button>
            <span className="font-medium text-destructive">{m.word}</span>
            <span className="text-xs text-muted-foreground">
              {MARK_KIND[m.kind]}
              {m.prob !== null ? ` · ${Math.round(m.prob * 100)}% de certeza` : ""}
              {m.options.length ? ` · pode ser: ${m.options.join(", ")}` : ""}
            </span>
            <span className="basis-full text-xs text-muted-foreground">{m.snippet}</span>
          </li>
        ))}
      </ul>
      <button type="button" onClick={onReport} className="text-xs text-primary underline-offset-2 hover:underline">
        Baixar lista de palavras a conferir (.txt)
      </button>
    </details>
  );
}

const REVIEW_KIND: Record<ReviewItem["kind"], string> = {
  inexistente: "palavra inexistente",
  contexto: "fora de contexto",
  incerta: "pouco clara no áudio",
  verificar: "não reconhecida — confira",
};

function stampOf(item: ReviewItem, multipart: boolean) {
  const time = item.seconds === null ? "" : formatStamp(item.seconds);
  return multipart ? `Parte ${item.part + 1} ${time}`.trim() : time;
}

/** Plain-text report of every automatic change, for checking (and keeping with the minutes). */
function correctionReport(
  file: string,
  corrections: Correction[],
  undoneCorrections: Set<string>,
  review: { items: ReviewItem[] } | null,
  undone: Set<string>,
  multipart: boolean,
): string {
  const lines = [`Relatório de correções automáticas — ${new Date().toLocaleString("pt-BR")}`];
  if (file) lines.push(`Gravação: ${file}`);
  lines.push("", "Nomes, termos e regras:");
  if (!corrections.length) lines.push("  (nenhuma)");
  for (const c of corrections) {
    lines.push(`  ${undoneCorrections.has(c.key) ? "[DESFEITA] " : ""}"${c.from}" → "${c.to}" — ${c.count}× (${c.kind})`);
  }
  lines.push("", "Revisão de palavras (inexistentes, fora de contexto ou pouco claras no áudio):");
  if (!review?.items.length) lines.push("  (nenhuma)");
  for (const item of review?.items ?? []) {
    const what = item.to ? `"${item.from}" → "${item.to}"` : `"${item.from}"`;
    lines.push(
      `  ${undone.has(item.key) ? "[DESFEITA] " : ""}${stampOf(item, multipart)} ${what} — ${REVIEW_KIND[item.kind]} — ${item.snippet}`,
    );
  }
  return lines.join("\n") + "\n";
}

function ReviewPanel({
  review,
  state,
  undone,
  stale,
  multipart,
  onRun,
  onStop,
  onListen,
  onToggle,
  onReport,
}: {
  review: { items: ReviewItem[] } | null;
  state: { running: boolean; done: number; total: number; loaded: number; bytes: number; error: string };
  undone: Set<string>;
  stale: boolean;
  multipart: boolean;
  onRun: () => void;
  onStop: () => void;
  onListen: (item: ReviewItem) => void;
  onToggle: (key: string) => void;
  onReport: () => void;
}) {
  const box = "mb-4 space-y-3 rounded-2xl border border-border bg-muted/40 p-4";
  if (state.running) {
    const downloading = state.bytes > 0 && state.loaded < state.bytes;
    const ratio = downloading ? state.loaded / state.bytes : state.total ? state.done / state.total : 0;
    return (
      <section className={box} aria-label="Revisão de palavras" aria-live="polite">
        <div className="flex items-center justify-between gap-3">
          <p className="text-sm text-foreground">
            {downloading
              ? `Baixando a IA de revisão (só na primeira vez) · ${Math.round(state.loaded / 1e6)} de ${Math.round(state.bytes / 1e6)} MB`
              : state.total
                ? `Revisando palavras · ${state.done} de ${state.total}`
                : "Preparando a revisão de palavras…"}
          </p>
          <Button variant="ghost" size="sm" onClick={onStop}>
            Parar
          </Button>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-muted">
          <div className="h-full rounded-full bg-primary transition-[width]" style={{ width: `${Math.max(2, ratio * 100)}%` }} />
        </div>
      </section>
    );
  }
  if (!review) {
    return (
      <section className={box} aria-label="Revisão de palavras">
        <p className="text-sm text-foreground">
          {state.error ? `A revisão de palavras falhou: ${state.error}` : "A revisão de palavras ainda não foi feita."}
        </p>
        <Button size="sm" variant="outline" onClick={onRun}>
          {state.error ? "Tentar de novo" : "Revisar palavras agora"}
        </Button>
      </section>
    );
  }
  const changed = review.items.filter((i) => i.to && !undone.has(i.key)).length;
  const interrupted = state.total > 0 && state.done < state.total;
  const toCheck = review.items.filter((i) => !i.to).length;
  return (
    <details className={box} open aria-label="Revisão de palavras">
      <summary className="cursor-pointer text-sm font-medium text-foreground">
        Revisão de palavras: {changed} {changed === 1 ? "trocada" : "trocadas"}
        {toCheck ? ` · ${toCheck} para conferir` : ""}
        <span className="ml-2 text-xs font-normal text-muted-foreground">clique no horário para ouvir o trecho</span>
      </summary>
      {interrupted && (
        <p className="text-xs text-muted-foreground">
          Revisão interrompida: {state.done} de {state.total} palavras conferidas (as inexistentes e as trocas menos comuns
          vêm primeiro). Use “Revisar de novo” para conferir todas.
        </p>
      )}
      {review.items.length === 0 ? (
        <p className="text-xs text-muted-foreground">Nenhuma palavra inexistente ou fora de contexto foi encontrada.</p>
      ) : (
        <ul className="space-y-2">
          {review.items.map((item) => {
            const off = undone.has(item.key);
            return (
              <li key={item.key} className="flex flex-wrap items-baseline gap-x-2 gap-y-1 text-sm">
                <button
                  type="button"
                  onClick={() => onListen(item)}
                  disabled={item.seconds === null}
                  title="Ouvir este trecho"
                  className="shrink-0 rounded-md bg-primary/10 px-1.5 py-0.5 font-mono text-[0.75em] text-primary hover:bg-primary/20 disabled:opacity-40"
                >
                  {stampOf(item, multipart) || "—"}
                </button>
                {item.to ? (
                  <span>
                    <span className={off ? "text-foreground" : "text-muted-foreground line-through"}>{item.from}</span>
                    <span aria-hidden="true" className="mx-1 text-muted-foreground">→</span>
                    <span className={off ? "text-muted-foreground line-through" : "font-medium text-foreground"}>{item.to}</span>
                  </span>
                ) : (
                  <span className="font-medium text-foreground">{item.from}</span>
                )}
                <span className={`text-xs ${item.kind === "verificar" ? "text-destructive" : "text-muted-foreground"}`}>
                  {REVIEW_KIND[item.kind]}
                </span>
                {item.to && (
                  <button
                    type="button"
                    onClick={() => onToggle(item.key)}
                    className="ml-auto text-xs text-primary underline-offset-2 hover:underline"
                  >
                    {off ? "Refazer" : "Desfazer"}
                  </button>
                )}
                <span className="basis-full text-xs text-muted-foreground">{item.snippet}</span>
              </li>
            );
          })}
        </ul>
      )}
      <div className="flex flex-wrap gap-3 pt-1">
        <button type="button" onClick={onReport} className="text-xs text-primary underline-offset-2 hover:underline">
          Baixar relatório de correções (.txt)
        </button>
        <button type="button" onClick={onRun} className="text-xs text-muted-foreground underline-offset-2 hover:underline">
          {stale ? "O texto mudou — revisar de novo" : "Revisar de novo"}
        </button>
      </div>
    </details>
  );
}

function SpeakerNamesPanel({
  speakers,
  counts,
  names,
  onName,
  onListen,
}: {
  speakers: number[];
  counts: Record<number, number>;
  names: Record<number, string>;
  onName: (n: number, name: string) => void;
  onListen: (n: number) => void;
}) {
  return (
    <section className="mb-4 space-y-3 rounded-2xl border border-border bg-muted/40 p-4" aria-label="Nomes dos falantes">
      <div>
        <p className="text-sm font-medium text-foreground">Nomes dos falantes</p>
        <p className="text-xs text-muted-foreground">
          Ouça um trecho de cada voz e escreva o nome. Para corrigir quem disse um trecho, clique no nome dele no
          texto. Dois falantes com o mesmo nome passam a ser a mesma pessoa.
        </p>
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
        {speakers.map((n) => (
          <div key={n} className="flex min-w-0 items-center gap-2 rounded-xl border border-border bg-card px-2 py-1.5">
            <button
              type="button"
              onClick={() => onListen(n)}
              aria-label={`Ouvir a voz do Falante ${n}`}
              title="Ouvir esta voz"
              className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary transition-colors hover:bg-primary/20"
            >
              <PlayIcon className="size-3.5" />
            </button>
            <span className="w-[4.5rem] shrink-0 text-xs font-semibold" style={{ color: speakerColor(n) }}>
              Falante {n}
            </span>
            <input
              type="text"
              value={names[n] ?? ""}
              maxLength={40}
              onChange={(e) => onName(n, e.target.value)}
              placeholder="Nome"
              aria-label={`Nome do Falante ${n}`}
              className="h-8 w-0 min-w-0 flex-1 rounded-lg border border-border bg-background px-2 text-sm text-foreground placeholder:text-muted-foreground/70"
            />
            <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums">
              {counts[n] ?? 0} {counts[n] === 1 ? "fala" : "falas"}
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

function PlayIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5Z" />
    </svg>
  );
}

function PartSizeSuggestion({
  name,
  duration,
  value,
  onChange,
  onCancel,
  onConfirm,
}: {
  name: string;
  duration: number;
  value: number;
  onChange: (seconds: number) => void;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const suggested = duration > 0 ? suggestPartSeconds(duration) : MAX_PART_SECONDS;
  const choices = [
    { seconds: suggested, label: "Sugerido", hint: "melhor equilíbrio entre contexto e organização" },
    { seconds: 5 * 60, label: "5 minutos", hint: "partes um pouco menores" },
    { seconds: 3 * 60, label: "3 minutos", hint: "para áudios com muito ruído ou muitas vozes" },
  ].filter((c, i, all) => all.findIndex((o) => o.seconds === c.seconds) === i);
  const count = duration > 0 ? Math.max(1, Math.ceil(duration / value)) : null;

  return (
    <div className="space-y-4 rounded-xl border border-primary/30 bg-primary/5 p-4">
      <div className="min-w-0">
        <p className="truncate text-sm font-medium text-foreground">{name}</p>
        <p className="text-xs text-muted-foreground">
          {duration > 0 ? `${formatTime(duration)} de áudio` : "Duração não identificada"}
        </p>
      </div>
      <div>
        <p className="text-sm font-medium text-foreground">Tamanho de cada parte</p>
        <p className="text-xs text-muted-foreground">
          Partes de até 10 minutos mantêm o contexto da conversa, deixam a transcrição organizada e
          os mesmos falantes por mais tempo. Os cortes são feitos numa pausa da fala.
        </p>
      </div>
      <div className="grid gap-2 sm:grid-cols-3">
        {choices.map((c) => (
          <button
            key={c.label}
            type="button"
            onClick={() => onChange(c.seconds)}
            aria-pressed={value === c.seconds}
            className={`rounded-lg border p-3 text-left transition-colors ${
              value === c.seconds ? "border-primary bg-primary/10" : "border-border bg-card hover:border-primary/50"
            }`}
          >
            <span className="block text-sm font-medium text-foreground">
              {c.label} · {formatTime(c.seconds)}
            </span>
            <span className="block text-xs text-muted-foreground">
              ≈ {formatBytes(partBytesFor(c.seconds))} · {c.hint}
            </span>
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-xs text-muted-foreground">
          {count ? (count === 1 ? "Resultado: 1 parte" : `Resultado: cerca de ${count} partes`) : ""}
        </p>
        <div className="flex gap-2">
          <Button variant="ghost" size="sm" onClick={onCancel}>
            Cancelar
          </Button>
          <Button size="sm" onClick={onConfirm}>
            Extrair áudio
          </Button>
        </div>
      </div>
    </div>
  );
}
