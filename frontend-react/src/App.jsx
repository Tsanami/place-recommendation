import { useEffect, useState, useCallback } from 'react'

const EXAMPLES = [
  'уютная кофейня поработать с ноутбуком',
  'место с панорамным видом на ночной город',
  'бар с живой музыкой и танцами',
  'где крутят самую годную шавуху',
  'догфрендли кофейня пускают с большой собакой',
]
const norm = (u) => (u || '').trim().replace(/\/+$/, '')
const initialApi = () => {
  const p = new URLSearchParams(location.search).get('api')
  return norm(p || localStorage.getItem('apiUrl') || '')
}

function Card({ item, reranked }) {
  const rating = item.rating != null
    ? `★ ${item.rating}${item.reviews_count != null ? ` · ${item.reviews_count} отз.` : ''}` : ''
  const hero = reranked && item.delta >= 5 ? 'ring-2 ring-emerald-500/40' : ''
  const geo = [item.address ? `📍 ${item.address}` : '', item.metro ? `Ⓜ ${item.metro}` : '']
    .filter(Boolean).join(' · ')
  return (
    <div className={`rounded-xl border border-slate-200 dark:border-slate-800 p-3 mb-2 ${hero}`}>
      <div className="flex items-center gap-2 flex-wrap">
        <span className="opacity-40 tabular-nums">#{item.rank}</span>
        {item.title
          ? (item.url
              ? <a href={item.url} target="_blank" rel="noopener noreferrer" className="font-semibold hover:underline">{item.title}</a>
              : <span className="font-semibold">{item.title}</span>)
          : <span className="opacity-50">pid {item.pid} (нет метаданных)</span>}
        {reranked && (
          <>
            {item.delta > 0 && <span className="text-emerald-500 font-semibold text-xs">↑ поднят с #{item.retriever_rank}</span>}
            {item.delta < 0 && <span className="text-red-500 text-xs">↓ с #{item.retriever_rank}</span>}
            {item.delta === 0 && <span className="opacity-40 text-xs">= без сдвига</span>}
            <span className="text-[11px] px-1.5 py-0.5 rounded border border-slate-300 dark:border-slate-700 opacity-70">score {item.score.toFixed(2)}</span>
          </>
        )}
      </div>
      <div className="text-xs opacity-60 mt-0.5">{item.categories}</div>
      <div className="text-xs opacity-70">{rating}</div>
      {geo && <div className="text-xs opacity-60">{geo}</div>}
      <div className="text-[13px] opacity-80 mt-1 leading-snug">{item.snippet}</div>
    </div>
  )
}

function Column({ title, items, reranked }) {
  return (
    <div>
      <h3 className="text-sm font-semibold mb-2">{title}</h3>
      {items.map((it) => <Card key={it.pid} item={it} reranked={reranked} />)}
    </div>
  )
}

export default function App() {
  const [apiUrl, setApiUrl] = useState(initialApi)
  const [apiField, setApiField] = useState(initialApi)
  const [status, setStatus] = useState('')
  const [rerankers, setRerankers] = useState([])
  const [reranker, setReranker] = useState('')
  const [rrInfo, setRrInfo] = useState('')
  const [query, setQuery] = useState('')
  const [poolSize, setPoolSize] = useState(100)
  const [topN, setTopN] = useState(10)
  const [data, setData] = useState(null)
  const [msg, setMsg] = useState('')
  const [loading, setLoading] = useState(false)

  const loadRerankers = useCallback(async (api) => {
    if (!api) return
    try {
      const d = await (await fetch(api + '/rerankers')).json()
      setRerankers(d.rerankers || [])
      setReranker(d.default || (d.rerankers || [])[0] || '')
      setRrInfo(d.info || '')
    } catch { /* покажется при поиске */ }
  }, [])

  const checkHealth = useCallback(async (api) => {
    if (!api) { setStatus('укажи URL бэкенда'); return false }
    try {
      const h = await (await fetch(api + '/health')).json()
      setStatus(h.ok ? `● готов · ${h.n_places} мест · ${h.device}` : '● грузится…')
      return h.ok
    } catch { setStatus('● недоступен'); return false }
  }, [])

  useEffect(() => {
    if (apiUrl) checkHealth(apiUrl).then((ok) => { if (ok) loadRerankers(apiUrl) })
  }, [apiUrl, checkHealth, loadRerankers])

  const connect = () => {
    const u = norm(apiField)
    localStorage.setItem('apiUrl', u)
    setApiUrl(u)
  }

  const search = useCallback(async (qOverride) => {
    const q = (qOverride ?? query).trim()
    if (!apiUrl) { setMsg('Сначала укажи Backend URL.'); return }
    if (!q) { setMsg('Введите запрос.'); return }
    setLoading(true); setMsg('Считаю каскад…'); setData(null)
    try {
      const r = await fetch(apiUrl + '/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, reranker, pool_size: +poolSize, top_n: +topN }),
      })
      const d = await r.json()
      if (d.error) { setMsg('Ошибка: ' + d.error); setData(null) }
      else {
        const t = d.timing_ms || {}
        setMsg(`Запрос: «${d.query}» · пул ${d.pool_size} · реранкер ${d.reranker}`
          + (t.total != null ? ` · ⏱ ${t.total} мс (ретрив ${t.retrieval} + реранк ${t.rerank})` : ''))
        setData(d)
      }
    } catch (e) {
      setMsg('Сеть/бэкенд недоступен: ' + e.message)
    } finally { setLoading(false) }
  }, [apiUrl, query, reranker, poolSize, topN])

  const inp = 'px-3 py-1.5 rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700'

  return (
    <div className="max-w-6xl mx-auto px-4 py-6 min-h-screen">
      <header className="mb-5">
        <h1 className="text-2xl font-bold">🗺️ Рекомендация мест Москвы</h1>
        <p className="text-sm opacity-70 mt-1">
          Запрос → <b>ретривер</b> (jina-clip + BM25 + фото, слияние RRF) → <b>реранкер</b> (bge cross-encoder).
          Слева топ ретривера, справа — как его переставил реранкер.
        </p>
      </header>

      <div className="mb-4 rounded-xl border border-slate-200 dark:border-slate-800 p-3 flex flex-wrap gap-2 items-center">
        <span className="text-xs font-semibold opacity-70">Backend URL:</span>
        <input value={apiField} onChange={(e) => setApiField(e.target.value)}
               placeholder="https://xxxx.trycloudflare.com"
               className={`${inp} flex-1 min-w-[240px] text-sm`} />
        <button onClick={connect} className="px-3 py-1.5 rounded-lg bg-slate-800 text-white text-sm hover:bg-slate-700">Подключить</button>
        <span className="text-xs opacity-70">{status}</span>
      </div>

      <div className="flex flex-wrap gap-2 items-center mb-3">
        <input value={query} onChange={(e) => setQuery(e.target.value)}
               onKeyDown={(e) => { if (e.key === 'Enter') search() }} autoFocus
               placeholder="напр. уютная кофейня поработать с ноутбуком"
               className={`${inp} flex-1 min-w-[260px] px-4 py-2`} />
        <button onClick={() => search()} disabled={loading}
                className="px-5 py-2 rounded-xl bg-indigo-600 text-white font-medium hover:bg-indigo-500 disabled:opacity-50">
          {loading ? '…' : 'Искать'}
        </button>
      </div>

      <div className="flex flex-wrap gap-3 items-center mb-2 text-sm">
        <label className="flex items-center gap-1">Реранкер:
          <select value={reranker} onChange={(e) => setReranker(e.target.value)} className={inp}>
            {rerankers.map((x) => <option key={x} value={x}>{x}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-1">пул
          <input type="number" min="20" max="200" step="10" value={poolSize}
                 onChange={(e) => setPoolSize(e.target.value)} className={`${inp} w-20`} />
        </label>
        <label className="flex items-center gap-1">топ-N
          <input type="number" min="3" max="20" value={topN}
                 onChange={(e) => setTopN(e.target.value)} className={`${inp} w-16`} />
        </label>
        <span className="opacity-60 text-xs">{rrInfo}</span>
      </div>

      <div className="flex flex-wrap gap-2 mb-4 text-xs">
        {EXAMPLES.map((e) => (
          <button key={e} onClick={() => { setQuery(e); search(e) }}
                  className="px-2 py-1 rounded-lg bg-slate-200 dark:bg-slate-800 hover:opacity-80">{e}</button>
        ))}
      </div>

      <div className="text-sm opacity-70 mb-3">{msg}</div>
      {data && !data.error && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <Column title="1️⃣ Ретривер · RRF(jina+BM25+фото)" items={data.retriever} reranked={false} />
          <Column title={`2️⃣ После реранкера · ${data.reranker}`} items={data.reranked} reranked={true} />
        </div>
      )}
    </div>
  )
}
