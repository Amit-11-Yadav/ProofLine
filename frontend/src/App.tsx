import { useRef, useState, type FormEvent } from 'react'
import {
  ArrowUpRight,
  Check,
  ChevronDown,
  CircleHelp,
  ExternalLink,
  FileSearch,
  Fingerprint,
  Globe2,
  LoaderCircle,
  LockKeyhole,
  Mic,
  MicOff,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
  Volume2,
  VolumeX,
} from 'lucide-react'

type Verdict = 'true' | 'false' | 'needs_review'
type Language = 'english' | 'hindi' | 'bengali' | 'codemix'

type Source = {
  title: string
  url: string
}

type CheckResult = {
  claim: string
  language: Language
  verdict: Verdict
  confidence?: number
  final_score?: number
  confidence_kind?: string
  support_threshold?: number
  review_threshold?: number
  evidence?: string
  sources?: Source[]
  justification?: string
  reason?: string
  error?: string
  performance_ms?: {
    local_pipeline: number
    search?: number
    page_fetch?: number
    embeddings_and_rank?: number
    retrieval_total?: number
    classifier_load?: number
    classifier_inference?: number
    justification?: number
    total: number
  }
}

const endpoint = import.meta.env.VITE_FACTCHECK_API_URL || '/api/check-claim'
const apiOrigin = /^https?:\/\//i.test(endpoint) ? new URL(endpoint).origin : ''
const speechToTextEndpoint = `${apiOrigin}/api/speech-to-text`
const textToSpeechEndpoint = `${apiOrigin}/api/text-to-speech`

const verdictCopy: Record<Verdict, { title: string; label: string }> = {
  true: { title: 'Supported by evidence', label: 'TRUE' },
  false: { title: 'Evidence contradicts claim', label: 'FALSE' },
  needs_review: { title: 'Needs a closer look', label: 'NEEDS REVIEW' },
}

function formatReason(reason: string) {
  return reason.replace(/_/g, ' ')
}

function App() {
  const [claim, setClaim] = useState('')
  const [language, setLanguage] = useState<Language>('english')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<CheckResult | null>(null)
  const [brandOpen, setBrandOpen] = useState(false)
  const [teamOpen, setTeamOpen] = useState(false)
  const [recording, setRecording] = useState(false)
  const [transcribing, setTranscribing] = useState(false)
  const [readResultsAloud, setReadResultsAloud] = useState(false)
  const [speechLoading, setSpeechLoading] = useState(false)
  const [isSpeaking, setIsSpeaking] = useState(false)
  const [speechError, setSpeechError] = useState('')
  const [speechAudioUrl, setSpeechAudioUrl] = useState('')
  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const audioChunksRef = useRef<Blob[]>([])
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const audioUrlRef = useRef('')

  function clearSpeechAudio() {
    audioRef.current?.pause()
    audioRef.current = null
    if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current)
    audioUrlRef.current = ''
    setSpeechAudioUrl('')
    setIsSpeaking(false)
  }

  async function transcribeAudio(audio: Blob) {
    setTranscribing(true)
    setSpeechError('')
    try {
      const response = await fetch(`${speechToTextEndpoint}?language=${language}`, {
        method: 'POST',
        headers: { 'Content-Type': audio.type || 'application/octet-stream' },
        body: audio,
      })
      if (!response.ok) {
        const payload = await response.json().catch(() => null) as { detail?: string } | null
        throw new Error(payload?.detail || `Transcription failed with HTTP ${response.status}.`)
      }
      const payload = await response.json() as { text?: string }
      const transcript = payload.text?.trim()
      if (!transcript) throw new Error('No speech was recognized. Try recording again.')
      setClaim((current) => `${current}${current.trim() ? ' ' : ''}${transcript}`.slice(0, 1200))
    } catch (requestError) {
      setSpeechError(requestError instanceof Error ? requestError.message : 'Speech transcription failed.')
    } finally {
      setTranscribing(false)
    }
  }

  async function toggleRecording() {
    if (recording) {
      recorderRef.current?.stop()
      return
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setSpeechError('Audio recording is not supported by this browser.')
      return
    }

    setSpeechError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4']
        .find((type) => MediaRecorder.isTypeSupported(type))
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)
      audioChunksRef.current = []
      recorder.ondataavailable = (event) => {
        if (event.data.size) audioChunksRef.current.push(event.data)
      }
      recorder.onerror = () => setSpeechError('Recording failed. Check microphone permissions and try again.')
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop())
        streamRef.current = null
        recorderRef.current = null
        setRecording(false)
        const audio = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' })
        audioChunksRef.current = []
        if (audio.size) void transcribeAudio(audio)
        else setSpeechError('No audio was recorded. Try again.')
      }
      recorderRef.current = recorder
      recorder.start()
      setRecording(true)
    } catch {
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      setSpeechError('Microphone access was denied or unavailable.')
    }
  }

  async function speakResult(check: CheckResult) {
    if (speechLoading) return
    if (isSpeaking) {
      audioRef.current?.pause()
      setIsSpeaking(false)
      return
    }
    if (speechAudioUrl && audioRef.current) {
      audioRef.current.currentTime = 0
      void audioRef.current.play().then(() => setIsSpeaking(true)).catch(() => setIsSpeaking(false))
      return
    }

    const spokenText = [
      `Verdict: ${verdictCopy[check.verdict].label}.`,
      `Claim: ${check.claim}.`,
      check.evidence ? `Evidence: ${check.evidence.replace(/\s+/g, ' ').slice(0, 1200)}` : '',
    ].filter(Boolean).join(' ')
    setSpeechLoading(true)
    setSpeechError('')
    try {
      const response = await fetch(textToSpeechEndpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: spokenText }),
      })
      if (!response.ok) {
        const payload = await response.json().catch(() => null) as { detail?: string } | null
        throw new Error(payload?.detail || `Speech generation failed with HTTP ${response.status}.`)
      }
      clearSpeechAudio()
      const url = URL.createObjectURL(await response.blob())
      const audio = new Audio(url)
      audioUrlRef.current = url
      audioRef.current = audio
      setSpeechAudioUrl(url)
      audio.onended = () => setIsSpeaking(false)
      audio.onerror = () => setIsSpeaking(false)
      try {
        await audio.play()
        setIsSpeaking(true)
      } catch {
        setSpeechError('Speech is ready. Use the audio controls to play it.')
      }
    } catch (requestError) {
      setSpeechError(requestError instanceof Error ? requestError.message : 'Text-to-speech failed.')
    } finally {
      setSpeechLoading(false)
    }
  }

  async function submitClaim(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!claim.trim() || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          claim: claim.trim(),
          language,
        }),
      })

      if (!response.ok) {
        const message = await response.text()
        throw new Error(message || `The verifier returned HTTP ${response.status}.`)
      }

      const data = (await response.json()) as CheckResult
      if (!data || !['true', 'false', 'needs_review'].includes(data.verdict)) {
        throw new Error('The verifier returned an unrecognized result. No verdict was shown.')
      }
      setResult(data)
      if (readResultsAloud) void speakResult(data)
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'Could not connect to the verifier. Check the API and try again.',
      )
    } finally {
      setLoading(false)
    }
  }

  function resetCheck() {
    clearSpeechAudio()
    setResult(null)
    setError('')
    setSpeechError('')
  }

  const verdict = result?.verdict ?? 'needs_review'
  const evaluated = result?.confidence_kind !== 'not_evaluated'
  const score = evaluated && typeof result?.final_score === 'number' ? result.final_score : null
  const scoreMagnitude = typeof result?.confidence === 'number'
    ? result.confidence
    : score === null ? null : Math.abs(score)
  const percent = scoreMagnitude === null
    ? null
    : Math.max(0, Math.min(100, scoreMagnitude * 100))
  const scorePosition = score === null ? 50 : Math.max(0, Math.min(100, ((score + 1) / 2) * 100))
  const scoreFillStyle = score === null
    ? { left: '50%', width: '0%' }
    : score >= 0
      ? { left: '50%', width: `${scorePosition - 50}%` }
      : { left: `${scorePosition}%`, width: `${50 - scorePosition}%` }

  return (
    <div className="app-shell">
      <header className="topbar">
        <button className="brand" type="button" onClick={() => setBrandOpen(true)} aria-label="About Proofline">
          <span className="brand-mark"><Fingerprint size={19} strokeWidth={2.2} /></span>
          <span>proofline<span className="brand-dot">.</span></span>
        </button>
        <div className="topbar-center"><span className="live-indicator" /> LIVE VERIFICATION</div>
        <button className="help-button" type="button" title="About us" aria-label="About us" onClick={() => setTeamOpen(true)}>
          <CircleHelp size={18} />
        </button>
      </header>

      {brandOpen && (
        <div className="modal-backdrop" onClick={() => setBrandOpen(false)}>
          <div className="about-modal" role="dialog" aria-modal="true" aria-labelledby="brand-proofline-title" onClick={(event) => event.stopPropagation()}>
            <button className="modal-close" type="button" onClick={() => setBrandOpen(false)} aria-label="Close Proofline info">
              ×
            </button>
            <p className="micro-label">ABOUT PROOFLINE</p>
            <h2 id="brand-proofline-title">Built to protect people from misinformation.</h2>
            <div className="modal-copy">
              <p><strong>Proofline exists to help people verify what they hear before they share it.</strong> In a world filled with fast-moving claims, headlines, and rumors, it is easy to mistake noise for truth.</p>
              <p>Its purpose is simple: slow down the spread of misinformation by grounding decisions in current evidence, transparent reasoning, and measurable confidence.</p>
              <p>When a claim is checked, Proofline looks for supporting or contradicting sources, surfaces the relevant evidence, and helps users decide whether to trust it, question it, or keep investigating.</p>
            </div>
          </div>
        </div>
      )}

      {teamOpen && (
        <div className="modal-backdrop" onClick={() => setTeamOpen(false)}>
          <div className="about-modal" role="dialog" aria-modal="true" aria-labelledby="team-proofline-title" onClick={(event) => event.stopPropagation()}>
            <button className="modal-close" type="button" onClick={() => setTeamOpen(false)} aria-label="Close team information">
              ×
            </button>
            <p className="micro-label">HACKNEX 2.0</p>
            <h2 id="team-proofline-title">Team Tech Titans.</h2>
            <div className="modal-copy">
              <p><strong>This project was created at HackNex 2.0 in JIS College.</strong> It was developed by Team Tech Titans, including Amit, Harsh Kumar, Harsh Dev Jha, and Dheeraj.</p>
              <p>Our goal is to make fact-checking more accessible and help people separate truth from manipulation, rumors, and misleading narratives.</p>
              <p>Our vision is to protect India from misinformation by building tools that make evidence-based thinking easier for everyone.</p>
            </div>
          </div>
        </div>
      )}

      <main id="top" className="workspace">
        <section className="intro-row" aria-labelledby="page-title">
          <div>
            <h1 id="page-title">Check what<br className="mobile-break" /> you hear.</h1>
            <p className="intro-copy">One claim. Current sources. A verdict that knows when to pause.</p>
          </div>
          <div className="privacy-note"><LockKeyhole size={14} /><span>Evidence-led, never guess-led</span></div>
        </section>

        <div className="work-grid">
          <section className="input-panel" aria-labelledby="claim-heading">
            <div className="panel-heading">
              <div className="step-number">01</div>
              <div>
                <p className="micro-label">START WITH A CLAIM</p>
                <h2 id="claim-heading">What should we verify?</h2>
              </div>
            </div>

            <form onSubmit={submitClaim}>
              <label className="sr-only" htmlFor="claim-input">Claim to verify</label>
              <div className="claim-field-wrap">
                <textarea
                  id="claim-input"
                  value={claim}
                  onChange={(event) => setClaim(event.target.value)}
                  placeholder="Write a factual claim, not a question…"
                  maxLength={1200}
                  rows={5}
                  disabled={loading}
                />
                <span className="character-count">{claim.length}/1200</span>
              </div>

              <div className="form-options">
                <div className="language-control">
                  <Globe2 size={16} aria-hidden="true" />
                  <label className="sr-only" htmlFor="language-select">Claim language</label>
                  <select
                    id="language-select"
                    value={language}
                    onChange={(event) => setLanguage(event.target.value as Language)}
                    disabled={loading}
                  >
                    <option value="english">English</option>
                    <option value="hindi">Hindi</option>
                    <option value="bengali">Bengali</option>
                    <option value="codemix">Code-mix</option>
                  </select>
                  <ChevronDown className="select-chevron" size={14} aria-hidden="true" />
                </div>
                <div className="input-voice-options">
                  <button
                    className={`voice-input-button${recording ? ' is-recording' : ''}`}
                    type="button"
                    onClick={() => void toggleRecording()}
                    disabled={loading || transcribing}
                    aria-label={recording ? 'Stop recording claim' : 'Record claim'}
                    title={recording ? 'Stop recording' : 'Speak claim'}
                  >
                    {transcribing ? <LoaderCircle className="spin" size={15} /> : recording ? <MicOff size={15} /> : <Mic size={15} />}
                    <span>{transcribing ? 'Transcribing' : recording ? 'Stop recording' : 'Speak claim'}</span>
                  </button>
                  <label className="toggle-control" title="Automatically read each verification result aloud">
                    <input
                      type="checkbox"
                      checked={readResultsAloud}
                      onChange={(event) => {
                        const enabled = event.target.checked
                        setReadResultsAloud(enabled)
                        if (enabled && result) void speakResult(result)
                      }}
                    />
                    <span className="toggle-track"><span /></span>
                    <span>Read aloud</span>
                  </label>
                </div>
              </div>
              {speechError && <div className="voice-error" role="status">{speechError}</div>}

              <button className="submit-button" type="submit" disabled={!claim.trim() || loading}>
                {loading ? <LoaderCircle className="spin" size={18} /> : <FileSearch size={18} />}
                <span>{loading ? 'Checking live sources' : 'Verify this claim'}</span>
                {!loading && <ArrowUpRight size={17} className="submit-arrow" />}
              </button>
              {loading && <p className="loading-caption">Searching the web, reviewing passages, and checking the evidence.</p>}
            </form>

            {error && (
              <div className="error-message" role="alert">
                <TriangleAlert size={17} />
                <div><strong>Couldn’t complete this check</strong><p>{error}</p></div>
              </div>
            )}

            <div className="pipeline-strip" aria-label="Verification steps">
              <div><span className="pipeline-icon"><Globe2 size={14} /></span><span>Live search</span></div>
              <span className="pipeline-connector" />
              <div><span className="pipeline-icon"><Sparkles size={14} /></span><span>Evidence</span></div>
              <span className="pipeline-connector" />
              <div><span className="pipeline-icon"><ShieldCheck size={14} /></span><span>Verdict</span></div>
            </div>
          </section>

          <section className={`result-panel ${result ? `result-${verdict}` : ''}`} aria-live="polite" aria-labelledby="result-heading">
            {loading ? (
              <div className="pending-state">
                <div className="loader-orbit"><span /><span /><span /></div>
                <p className="micro-label">FOLLOWING THE EVIDENCE</p>
                <h2 id="result-heading">Checking the record<span className="animated-ellipsis">...</span></h2>
                <p>Gathering current sources and comparing what they say.</p>
                <div className="pending-steps"><span className="complete-step"><Check size={13} /> Search started</span><span className="active-step">Reading evidence</span><span>Scoring claim</span></div>
              </div>
            ) : result ? (
              <div className="result-content">
                <div className="result-topline">
                  <p className="micro-label">VERIFICATION RESULT</p>
                  <div className="result-actions">
                    <button type="button" className="voice-output-button" onClick={() => void speakResult(result)} disabled={speechLoading} title={isSpeaking ? 'Stop reading result' : 'Read result aloud'}>
                      {speechLoading ? <LoaderCircle className="spin" size={15} /> : isSpeaking ? <VolumeX size={15} /> : <Volume2 size={15} />}
                      <span>{speechLoading ? 'Preparing audio' : isSpeaking ? 'Stop' : 'Listen'}</span>
                    </button>
                    <button type="button" className="reset-button" onClick={resetCheck} title="Start a new check"><RotateCcw size={15} /><span>New check</span></button>
                  </div>
                </div>
                <div className="verdict-lockup">
                  <span className={`verdict-stamp verdict-stamp-${verdict}`}>{verdict === 'true' ? <Check size={25} /> : verdict === 'false' ? <span className="false-mark">×</span> : <CircleHelp size={24} />}</span>
                  <div><span className={`verdict-label verdict-label-${verdict}`}>{verdictCopy[verdict].label}</span><h2 id="result-heading">{verdictCopy[verdict].title}</h2></div>
                </div>
                <div className="checked-claim"><span>CLAIM CHECKED</span><p>{result.claim || claim}</p></div>

                <div className="confidence-block">
                  <div className="confidence-heading"><span>Classifier confidence</span><strong>{percent === null ? 'Not evaluated' : `${percent}%`}</strong></div>
                  <div className="confidence-heading score-reading"><span>Signed support score</span><strong>{score === null ? 'Unavailable' : `${score >= 0 ? '+' : ''}${score}`}</strong></div>
                  <div className="confidence-track" aria-label={score === null ? 'Classifier score unavailable' : `Signed classifier score ${score}, confidence magnitude ${percent} percent`}>
                    <span className="confidence-fill" style={scoreFillStyle} />
                    <span className="confidence-zero" />
                    <span className="threshold-marker marker-negative" />
                    <span className="threshold-marker marker-positive" />
                    <span className="score-cursor" style={{ left: `${scorePosition}%` }} />
                  </div>
                  <div className="threshold-labels signed-labels"><span>−1</span><span>−0.60</span><span>0</span><span>+0.60</span><span>+1</span></div>
                </div>

                {result.reason && <p className="reason-note"><CircleHelp size={14} /> {formatReason(result.reason)}</p>}
                {speechAudioUrl && <audio className="voice-audio" controls src={speechAudioUrl} aria-label="Spoken verification result" />}

                {result.error && (
                  <div className="error-message provider-diagnostics" role="status">
                    <TriangleAlert size={17} />
                    <div>
                      <strong>Couldn’t retrieve evidence</strong>
                      <p>{result.error}</p>
                    </div>
                  </div>
                )}

                {result.performance_ms && (
                  <p className="performance-note">
                    <span>Search {((result.performance_ms.search || 0) / 1000).toFixed(1)}s</span>
                    <span>Pages {((result.performance_ms.page_fetch || 0) / 1000).toFixed(1)}s</span>
                    <span>Embeddings/rank {((result.performance_ms.embeddings_and_rank || 0) / 1000).toFixed(1)}s</span>
                    <span>Classifier load {((result.performance_ms.classifier_load || 0) / 1000).toFixed(1)}s</span>
                    <span>Inference {((result.performance_ms.classifier_inference || 0) / 1000).toFixed(1)}s</span>
                    <span>Total {((result.performance_ms.total || result.performance_ms.local_pipeline || 0) / 1000).toFixed(1)}s</span>
                  </p>
                )}

                <div className="evidence-block">
                  <div className="section-divider"><span>WHAT THE SOURCES SAY</span><span className="divider-line" /></div>
                  {result.evidence ? <p className="evidence-copy">{result.evidence}</p> : <p className="empty-evidence">No evidence summary was returned for this check.</p>}
                </div>

                {result.justification && <div className="justification-block"><div className="section-divider"><span>WHY THIS VERDICT</span><span className="divider-line" /></div><p className="evidence-copy">{result.justification}</p></div>}

                <div className="sources-block">
                  <div className="section-divider"><span>SOURCES</span><span className="source-count">{result.sources?.length ?? 0}</span></div>
                  {result.sources?.length ? <ul className="source-list">{result.sources.map((source, index) => <li key={`${source.url}-${index}`}><span className="source-index">{String(index + 1).padStart(2, '0')}</span><a href={source.url} target="_blank" rel="noreferrer">{source.title || source.url}<ExternalLink size={13} /></a></li>)}</ul> : <p className="empty-evidence">No sources were attached to this result.</p>}
                </div>
                <p className="disclaimer"><ShieldCheck size={14} /> Evidence-assisted, not a guarantee of truth.</p>
              </div>
            ) : (
              <div className="empty-result">
                <div className="result-topline"><p className="micro-label">YOUR RESULT</p><span className="awaiting-label"><span /> AWAITING CLAIM</span></div>
                <div className="empty-symbol"><ShieldCheck size={27} strokeWidth={1.5} /><span className="symbol-spark">✳</span></div>
                <h2 id="result-heading">Good checks<br />start with evidence.</h2>
                <p className="empty-description">Your sources, evidence summary, and confidence-aware verdict will appear here.</p>
                <div className="threshold-card">
                  <div className="threshold-card-heading"><span>VERDICT THRESHOLDS</span><span>CONFIDENCE</span></div>
                  <div className="threshold-row"><span className="threshold-dot dot-true" /><strong>Supported</strong><span className="threshold-range">Score ≥ +0.60</span></div>
                  <div className="threshold-row"><span className="threshold-dot dot-review" /><strong>Needs review</strong><span className="threshold-range">−0.60 to +0.60</span></div>
                  <div className="threshold-row"><span className="threshold-dot dot-false" /><strong>Contradicted</strong><span className="threshold-range">Score ≤ −0.60</span></div>
                </div>
                <div className="safety-note"><span className="safety-icon"><ShieldCheck size={15} /></span><p>Missing or irrelevant evidence always means <strong>needs review</strong>.</p></div>
              </div>
            )}
          </section>
        </div>

        <footer className="page-footer"><span>PROOFLINE <span className="footer-separator">/</span> LIVE CLAIM VERIFIER</span><span>SEARCH · CONTEXT · CONFIDENCE</span><a href="https://ollama.com" target="_blank" rel="noreferrer">LOCAL MODEL <ArrowUpRight size={12} /></a></footer>
      </main>
    </div>
  )
}

export default App