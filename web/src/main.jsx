import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/source-sans-3'
import { Nodes } from './views.jsx'
import './styles.css'

const pages = [
  { key: 'home', url: '/', title: 'Home', icon: '🏈' },
  { key: 'historical', url: '/Historical_Data', title: 'Historical Data', icon: '📊' },
  { key: 'props', url: '/Player_Props', title: 'Player Props', icon: '🎯' },
  { key: 'parlay', url: '/Parlay_Builder', title: 'Parlay Builder', icon: '🎲' },
  { key: 'performance', url: '/Model_Performance', title: 'Model Performance', icon: '📈' },
]

function route() {
  const path = location.pathname.replace(/\/$/, '') || '/'
  const current = pages.find((page) => page.url.toLowerCase() === path.toLowerCase())
  return { current: current ?? pages[0], search: location.search }
}

function queryParameters(search) {
  const params = new URLSearchParams(search)
  return Object.fromEntries([...new Set(params.keys())].map((key) => {
    const values = params.getAll(key)
    return [key, values.length === 1 ? values[0] : values]
  }))
}

function App() {
  const [locationRoute, setRoute] = useState(route)
  const [sidebar, setSidebar] = useState(false)
  const [view, setView] = useState(null)
  const [busy, setBusy] = useState('Loading NFL data…')
  const [error, setError] = useState(null)
  const worker = useRef(null)
  const count = useRef(0)
  const latest = useRef(0)
  const downloads = useRef(new Map())
  const timers = useRef(new Map())

  function navigate(url, replace = false) {
    const next = new URL(url, window.location.href)
    if (`${next.pathname}${next.search}` === `${location.pathname}${location.search}`) return
    history[replace ? 'replaceState' : 'pushState']({}, '', next)
    setView(null)
    setBusy('Loading NFL data…')
    setRoute(route())
    window.scrollTo(0, 0)
    if (window.matchMedia('(max-width: 760px)').matches) setSidebar(false)
  }

  function request(current, search, event, label) {
    const request = ++count.current
    latest.current = request
    setError(null)
    setBusy(label ?? 'Loading NFL data…')
    worker.current?.postMessage({ type: 'render', request, page: current.key, query: queryParameters(search), event })
  }

  useEffect(() => {
    const service = new Worker('/dashboard.worker.js', { type: 'module' })
    worker.current = service
    service.onmessage = ({ data }) => {
      const node = downloads.current.get(data.request)
      downloads.current.delete(data.request)
      if (data.type === 'download' && node) {
        const bytes = Uint8Array.from(atob(data.contents), (character) => character.charCodeAt(0))
        const href = URL.createObjectURL(new Blob([bytes], { type: node.mime }))
        const anchor = document.createElement('a')
        anchor.href = href
        anchor.download = node.fileName || 'download'
        anchor.click()
        setTimeout(() => URL.revokeObjectURL(href), 1000)
      } else if ((data.type === 'error' && node) || data.request === latest.current) {
        setBusy(null)
        if (data.type === 'render') {
          setView(data.result)
          if (data.result.navigate) {
            const destination = pages.find((page) => data.result.navigate.includes(page.url.slice(1)))
            if (destination) navigate(destination.url)
          }
        } else if (data.type === 'error') setError(data.message)
      }
    }
    service.onerror = (event) => { setBusy(null); setError(event.message || 'Could not start the browser analytics worker.') }
    const onPop = () => { setRoute(route()); setView(null); setBusy('Loading NFL data…') }
    window.addEventListener('popstate', onPop)
    return () => { window.removeEventListener('popstate', onPop); service.terminate() }
  }, [])

  useEffect(() => {
    const { current, search } = locationRoute
    const pending = timers.current
    document.title = current.key === 'home' ? 'NFL Outcome Predictor' : `${current.title} · NFL Outcome Predictor`
    request(current, search, null, new URLSearchParams(search).has('run_pipeline') ? 'Generating predictions…' : undefined)
    return () => { pending.forEach(clearTimeout); pending.clear() }
  }, [locationRoute])

  function event(id, value, label, delay = 0) {
    const old = timers.current.get(id)
    if (old) clearTimeout(old)
    const send = () => {
      timers.current.delete(id)
      let status = 'Updating…'
      if (label.startsWith('Load full')) status = 'Loading historical play-by-play…'
      if (label.includes('Monte Carlo')) status = 'Running Monte Carlo search…'
      if (label.includes('Fresh Analysis')) status = 'Running fresh accuracy analysis…'
      if (label.includes('Rebuild RSS')) status = 'Generating RSS feed…'
      request(locationRoute.current, locationRoute.search, { id, value }, status)
    }
    if (delay) timers.current.set(id, setTimeout(send, delay))
    else send()
  }

  function download(node) {
    const request = ++count.current
    downloads.current.set(request, node)
    worker.current?.postMessage({ type: 'download', key: node.id, request })
  }

  function localLink(event) {
    const link = event.target.closest('a[href]')
    if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || link.download || link.target === '_blank') return
    const url = new URL(link.href)
    if (url.origin !== location.origin || url.hash || url.pathname.startsWith('/static/')) return
    event.preventDefault()
    navigate(url)
  }

  const actions = { event, download }
  const { current, search } = locationRoute
  return <div data-testid="stAppViewContainer" className={`app ${sidebar ? 'sidebar-open' : ''}`} onClick={localLink}>
    <button className="sidebar-show" aria-label="Open sidebar" aria-expanded={sidebar} aria-controls="sidebar" onClick={() => setSidebar(true)}><span aria-hidden="true">»</span></button>
    {sidebar && <button className="sidebar-backdrop" aria-label="Close sidebar" onClick={() => setSidebar(false)} />}
    <aside data-testid="stSidebar" id="sidebar" aria-label="Sidebar" inert={!sidebar}>
      <div className="sidebar-content stack">
        <div className="sidebar-top"><button className="icon-button" aria-label="Close sidebar" onClick={() => setSidebar(false)}><span aria-hidden="true">«</span></button></div>
        <nav aria-label="Pages">
          {pages.map((page, index) => <div key={page.key}>
            {index === 1 && <div className="nav-section">Pages</div>}
            <a href={page.url} aria-current={current.key === page.key ? 'page' : undefined}><span>{page.icon}</span>{page.title}</a>
          </div>)}
        </nav>
        <Nodes key={current.key} nodes={view?.sidebar} actions={actions} />
        <div className="sidebar-brand-logo"><img src="/static/files/data_files/gridiron-oracle-transparent.png" alt="Gridiron Oracle" /></div>
      </div>
    </aside>
    <main data-testid="stMain" aria-busy={!!busy}>
      <div className="block-container stack" key={current.key}>
        {busy && !view && <div className="initial-load" role="status"><span className="spinner" />{busy}</div>}
        {error && <div className="error alert" role="alert">{error} <button className="button" onClick={() => request(current, search)}>Retry</button></div>}
        <Nodes nodes={view?.main} actions={actions} />
      </div>
    </main>
    {view?.toasts?.length > 0 && <div className="notifications"><Nodes nodes={view.toasts} actions={actions} /></div>}
    {busy && view && <div className="working" role="status"><span className="spinner" />{busy}</div>}
  </div>
}

createRoot(document.getElementById('root')).render(<App />)
