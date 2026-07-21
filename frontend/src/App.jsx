import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_URL = 'http://localhost:8000'

function Background() {
  return (
    <div className="bg-glow" aria-hidden="true">
      <span className="glow glow-a" />
      <span className="glow glow-b" />
      <span className="glow glow-c" />
    </div>
  )
}

function Landing({ onStart }) {
  return (
    <div className="landing">
      <Background />
      <div className="landing-card">
        <div className="landing-badge">AI Chat</div>
        <h1>BotX</h1>
        <p>Your local AI companion. Just talk.</p>

        <button className="start-btn" onClick={onStart}>
          Start Chatting
          <span className="arrow">→</span>
        </button>

        <div className="feature-row">
          <span>Fast</span>
          <span className="feature-dot" />
          <span>Private</span>
          <span className="feature-dot" />
          <span>Local</span>
        </div>
      </div>
    </div>
  )
}

function App() {
  const [started, setStarted] = useState(false)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [sessionId, setSessionId] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function sendMessage(e) {
    e.preventDefault()
    const text = input.trim()
    if (!text || loading) return

    setMessages((prev) => [...prev, { role: 'user', content: text }])
    setInput('')
    setLoading(true)
    setError(null)

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      })
      if (!res.ok) throw new Error(`Server error: ${res.status}`)
      const data = await res.json()
      setSessionId(data.session_id)
      setMessages((prev) => [...prev, { role: 'assistant', content: data.reply }])
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  async function resetChat() {
    if (sessionId) {
      try {
        await fetch(`${API_URL}/reset`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId }),
        })
      } catch {
        // ignore
      }
    }
    setMessages([])
    setSessionId(null)
    setError(null)
  }

  if (!started) {
    return <Landing onStart={() => setStarted(true)} />
  }

  return (
    <div className="stage">
      <Background />

      <div className="mac-window">
        <div className="mac-titlebar">
          <div className="mac-dots">
            <span className="dot dot-red" />
            <span className="dot dot-yellow" />
            <span className="dot dot-green" />
          </div>
          <div className="mac-title">BotX</div>
          <button className="reset-btn" onClick={resetChat} disabled={loading}>
            Reset
          </button>
        </div>

        <main className="chat-window">
          {messages.length === 0 && (
            <p className="empty-state">Say hello to start the conversation.</p>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`bubble ${m.role}`}>
              <span className="bubble-role">{m.role === 'user' ? 'You' : 'Bot'}</span>
              <p>{m.content}</p>
            </div>
          ))}
          {loading && (
            <div className="bubble assistant">
              <span className="bubble-role">Bot</span>
              <p className="typing">
                <span className="typing-dot" />
                <span className="typing-dot" />
                <span className="typing-dot" />
              </p>
            </div>
          )}
          {error && <p className="error-banner">{error}</p>}
          <div ref={bottomRef} />
        </main>

        <form className="chat-input" onSubmit={sendMessage}>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Type a message…"
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
      </div>
    </div>
  )
}

export default App
