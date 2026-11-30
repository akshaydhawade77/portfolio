
import { useEffect, useState } from 'react'
import { checkBackendHealth } from './services/api'
import type { HealthResponse } from './services/api'

function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    checkBackendHealth()
      .then((data) => {
        setHealth(data)
        setError(null)
      })
      .catch((err: Error) => {
        setError(err.message)
      })
      .finally(() => {
        setLoading(false)
      })
  }, [])

  return (
    <main style={{ padding: '40px', fontFamily: 'Arial' }}>
      <h1>Basic RAG Application</h1>

      <h2>System Status</h2>

      {loading && <p>Checking backend connection...</p>}

      {health && (
        <div>
          <p>Backend Status: {health.status}</p>
          <p>Service: {health.service}</p>
        </div>
      )}

      {error && (
        <p style={{ color: 'red' }}>
          Backend Error: {error}
        </p>
      )}
    </main>
  )
}

export default App
