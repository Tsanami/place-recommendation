import { useEffect, useState, useCallback } from 'react'

// Тематические подборки (онбординг): категории и сценарии из gold-запросов.
// Последняя — намеренно «трудная» (сленг/опечатки): показать, где качество проседает.
const COLLECTIONS = [
  { t: '☕ Кофе и работа', c: '#d97706', q: ['тихая спешелти кофейня поработать с ноутом', 'вкусный матча латте на кокосовом молоке', 'минималистичная кофейня в скандинавском стиле', 'недорогой кофе с собой и сэндвич', 'коворкинги и пространства для работы'] },
  { t: '🍽️ Где поесть', c: '#dc2626', q: ['где поесть стейки', 'грузинские рестораны', 'настоящая неаполитанская пицца из дровяной печи', 'где крутят самую годную шавуху', 'вегетарианская еда без мяса'] },
  { t: '🍸 Вечер и компания', c: '#7c3aed', q: ['в бар с друзьями', 'камерный бар с авторскими коктейлями без вывески', 'бары с разливным пивом и настолками у метро', 'кальянные с настольными играми', 'где поиграть в настолки с незнакомой компанией'] },
  { t: '❤️ Свидание и события', c: '#db2777', q: ['куда сходить с девушкой на свидание', 'ресторан для свидания с панорамным видом на ночной город', 'красивое место на годовщину с живой музыкой', 'где отметить день рождения с друзьями', 'где отметить корпоратив на 30 человек с красивым видом и играми'] },
  { t: '🌳 На воздухе', c: '#16a34a', q: ['тихие набережные где можно посидеть с книгой', 'парки для прогулки с собакой', 'экотропы с красивым видом', 'места где пожарить шашлык на мангале пикник', 'аквапарки в москве'] },
  { t: '🎨 Культура и досуг', c: '#2563eb', q: ['в какие музеи надо сходить', 'музей современного искусства с бесплатным входом', 'кинотеатры москва', 'компьютерные клубы', 'развлечения для туристов'] },
  { t: '✨ Необычное / вайб', c: '#0891b2', q: ['догфрендли кофейня пускают с большой собакой', 'заведения с животными и котиками', 'кофейня с розовыми стенами и неоном', 'хипстерское кафе чисто пофоткаться', 'залипательное место с красивым интерьером'] },
  { t: '🧪 Трудные (сленг/опечатки)', c: '#64748b', q: ['кофе с мерным молоком', 'матча на альтернативном молоке серф', 'ресторан с панарамным видам на центр', 'быстрый двойной чизбургер с картошкой', 'вайбовые места на ночь с друзьями'] },
]

function ShowcaseCard({ s }) {
  const badge = s.label === 'good'
    ? <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">✓ хорошо</span>
    : <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-600 dark:text-amber-400">⚠ спорно</span>
  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 text-left">
      <div className="flex items-center gap-2 mb-2 flex-wrap"><span className="text-xs font-semibold">«{s.query}»</span> {badge}</div>
      <div className="space-y-1.5">
        {(s.results || []).map((r, i) => (
          <div key={i} className="flex gap-2 items-center">
            {r.photo && <img src={r.photo} alt="" loading="lazy" onError={(e) => { e.currentTarget.remove() }}
                             className="w-9 h-9 object-cover rounded shrink-0 bg-slate-200 dark:bg-slate-800" />}
            <div className="min-w-0">
              <div className="truncate text-xs font-medium">{r.title || ''}</div>
              <div className="truncate text-[11px] opacity-60">{r.rating != null ? `★ ${r.rating} · ` : ''}{r.categories || ''}</div>
            </div>
          </div>
        ))}
      </div>
      {s.note && <div className="text-[11px] opacity-50 mt-2">{s.note}</div>}
    </div>
  )
}
const norm = (u) => (u || '').trim().replace(/\/+$/, '')
function haversine(la1, lo1, la2, lo2) {   // км между двумя точками
  const R = 6371, d = Math.PI / 180
  const dLa = (la2 - la1) * d, dLo = (lo2 - lo1) * d
  const a = Math.sin(dLa / 2) ** 2 + Math.cos(la1 * d) * Math.cos(la2 * d) * Math.sin(dLo / 2) ** 2
  return 2 * R * Math.asin(Math.sqrt(a))
}
const initialApi = () => {
  const p = new URLSearchParams(location.search).get('api')
  return norm(p || localStorage.getItem('apiUrl') || '')
}

// Вариант B: продуктовая карточка (фото слева, инфо справа), без внутренностей каскада.
function Card({ item, user }) {
  const rating = item.rating != null
    ? `★ ${item.rating}${item.reviews_count != null ? ` · ${item.reviews_count} отз.` : ''}` : ''
  let dist = ''
  if (user && item.lat != null && item.lng != null) {
    const km = haversine(user.lat, user.lng, item.lat, item.lng)
    dist = `🧭 ${km < 1 ? Math.round(km * 1000) + ' м' : km.toFixed(1) + ' км'}`
  }
  const geo = [item.address ? `📍 ${item.address}` : '', item.metro ? `Ⓜ ${item.metro}` : '', dist]
    .filter(Boolean).join(' · ')
  const photos = (item.photos && item.photos.length) ? item.photos : (item.photo ? [item.photo] : [])
  return (
    <div className="flex gap-3 rounded-xl border border-slate-200 dark:border-slate-800 p-3 mb-2">
      {photos.length > 0 && (
        <div className="hide-sb flex gap-1 overflow-x-auto snap-x shrink-0 w-28 rounded-lg">
          {photos.map((u, i) => (
            <img key={i} src={u} alt="" loading="lazy"
                 onError={(e) => { e.currentTarget.remove() }}
                 className="w-28 h-28 object-cover rounded-lg snap-start shrink-0 bg-slate-200 dark:bg-slate-800" />
          ))}
        </div>
      )}
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="opacity-40 tabular-nums">#{item.rank}</span>
          {item.title
            ? (item.url
                ? <a href={item.url} target="_blank" rel="noopener noreferrer" className="font-semibold hover:underline">{item.title}</a>
                : <span className="font-semibold">{item.title}</span>)
            : <span className="opacity-50">pid {item.pid} (нет метаданных)</span>}
        </div>
        <div className="text-xs opacity-60 mt-0.5">{item.categories}</div>
        <div className="text-xs opacity-70">{rating}</div>
        {geo && <div className="text-xs opacity-60">{geo}</div>}
        <div className="text-[13px] opacity-80 mt-1 leading-snug">{item.snippet}</div>
      </div>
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
  const [showcase, setShowcase] = useState(null)
  const [userCoords, setUserCoords] = useState(null)   // {lat,lng} после разрешения гео (остаётся в браузере)
  const [geoLabel, setGeoLabel] = useState('📍 расстояние от меня')

  useEffect(() => {   // готовые примеры выдачи (статичны, до подключения бэкенда)
    fetch('/showcase.json').then((r) => r.json()).then(setShowcase).catch(() => {})
  }, [])

  const askGeo = () => {
    if (!navigator.geolocation) { setGeoLabel('📍 гео недоступно'); return }
    setGeoLabel('📍 определяю…')
    navigator.geolocation.getCurrentPosition(
      (p) => { setUserCoords({ lat: p.coords.latitude, lng: p.coords.longitude }); setGeoLabel('📍 расстояние: вкл') },
      () => setGeoLabel('📍 доступ отклонён'))
  }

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
        const load = t.model_load ? ` +прогрев ${(t.model_load / 1000).toFixed(1)}с` : ''
        setMsg(`Запрос: «${d.query}» · пул ${d.pool_size} · реранкер ${d.reranker}`
          + (t.total != null ? ` · ⏱ ${t.total} мс (ретрив ${t.retrieval} + реранк ${t.rerank})${load}` : ''))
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
        <button onClick={askGeo} className="px-2 py-1 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800">{geoLabel}</button>
        <span className="opacity-60 text-xs">{rrInfo}</span>
      </div>

      {/* Онбординг: приветственный empty-state (пока нет результатов) */}
      {!data && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 p-6 mb-4 text-center">
          <div className="text-4xl">🗺️</div>
          <h2 className="text-lg font-semibold mt-2">Опиши место словами — подберём подходящее</h2>
          <p className="opacity-70 text-sm mt-1 max-w-xl mx-auto">
            Поиск по местам Москвы на естественном языке (кафе, бары, парки, музеи) — по смыслу запроса,
            а не по ключевым словам.
          </p>
          <div className="flex items-center justify-center gap-2 mt-4 text-xs opacity-80 flex-wrap">
            <span className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800">1 · опиши запрос</span>
            <span className="opacity-50">→</span>
            <span className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800">2 · ретривер находит кандидатов</span>
            <span className="opacity-50">→</span>
            <span className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800">3 · реранкер выбирает лучшие</span>
          </div>
          <p className="text-xs opacity-60 mt-5">Тематические подборки — нажми на пример:</p>
          <div className="text-xs mt-1">
            {COLLECTIONS.map((c) => (
              <div key={c.t} className="mt-3">
                <div className="text-xs font-semibold mb-1.5" style={{ color: c.c }}>{c.t}</div>
                <div className="flex flex-wrap gap-2 justify-center">
                  {c.q.map((q) => (
                    <button key={q} onClick={() => { setQuery(q); search(q) }}
                            className="px-2.5 py-1 rounded-full text-xs transition"
                            style={{ background: `${c.c}14`, border: `1px solid ${c.c}33`, color: c.c }}>{q}</button>
                  ))}
                </div>
              </div>
            ))}
          </div>
          {showcase && showcase.length > 0 && (
            <div className="mt-6">
              <div className="text-xs font-semibold opacity-70 mb-2 border-t border-slate-200 dark:border-slate-800 pt-4">Примеры выдачи — что находит система</div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {showcase.map((s, i) => <ShowcaseCard key={i} s={s} />)}
              </div>
            </div>
          )}
        </div>
      )}

      <div className="text-sm opacity-70 mb-3">{msg}</div>
      {data && !data.error && data.reranked.map((it) => <Card key={it.pid} item={it} user={userCoords} />)}
    </div>
  )
}
