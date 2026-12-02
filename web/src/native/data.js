const cache = new Map()
export const assetUrl = path => path.startsWith('/') ? path : `/static/files/${path}`
export async function loadText(path) {
  const url = assetUrl(path)
  if (!cache.has(url)) cache.set(url, fetch(url).then(async response => {
    if (!response.ok || response.headers.get('content-type')?.includes('text/html')) throw new Error(`Could not load ${path} (${response.status})`)
    return response.text()
  }).catch(error => { cache.delete(url); throw error }))
  return cache.get(url)
}
export function clearDataCache() { cache.clear() }
export async function loadJson(path) {
  // Historical analytics exports contain Python's non-finite JSON number tokens.
  // Preserve quoted text while normalizing only those bare numeric values.
  return JSON.parse((await loadText(path)).replace(/"(?:\\.|[^"\\])*"|\bNaN\b|-?\bInfinity\b/g, token => token.startsWith('"') ? token : 'null'))
}
export const loadManifest = () => loadJson('/static/manifest.json')
export function parseCsv(text, separator) {
  text = text.replace(/^\uFEFF/, '')
  separator ??= text.slice(0, text.indexOf('\n')).includes('\t') ? '\t' : ','
  const records = []; let row = [], cell = '', quoted = false
  for (let i = 0; i <= text.length; i++) {
    const c = text[i]
    if (c === '"') {
      if (quoted && text[i + 1] === '"') { cell += '"'; i++ } else quoted = !quoted
    } else if (!quoted && (c === separator || c === '\n' || c === undefined)) {
      row.push(cell.replace(/\r$/, '')); cell = ''
      if (c !== separator) { if (row.some(v => v !== '')) records.push(row); row = [] }
    } else cell += c
  }
  const columns = records.shift() ?? []
  return records.map(values => Object.fromEntries(columns.map((key, index) => {
    const raw = values[index] ?? ''
    const value = raw === '' || raw === 'NaN' ? null : /^(true)$/i.test(raw) ? true : /^(false)$/i.test(raw) ? false :
      /^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(raw) && !/(?:id|zip|gsis)/i.test(key) ? Number(raw) : raw
    return [key, value]
  })))
}
export async function loadCsv(path) { return parseCsv(await loadText(path)) }
export function csvText(rows, columns = Object.keys(rows[0] ?? {}), separator = ',') {
  const escape = value => { const text = value == null ? '' : String(value); return /[",\t\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text }
  return [columns.map(escape).join(separator), ...rows.map(row => columns.map(key => escape(row[key])).join(separator))].join('\r\n')
}
export function downloadText(text, filename, mime = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], {type: mime}))
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = filename; anchor.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
export const downloadCsv = (rows, filename = 'export.csv', columns) => downloadText(csvText(rows, columns), filename, 'text/csv;charset=utf-8')
export async function loadPlays(full = false) {
  const manifest = await loadManifest()
  const names = full ? manifest.plays : ['sample.dat']
  const rows = []
  for (const name of names) {
    const response = await fetch(`/static/plays/${name}`)
    if (!response.ok) throw new Error(`Could not load play-by-play ${name}`)
    const raw = await response.arrayBuffer()
    const gzip = new Uint8Array(raw)[0] === 31 && new Uint8Array(raw)[1] === 139
    const text = gzip ? await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).text() : new TextDecoder().decode(raw)
    const batch = parseCsv(text, '\t'); for (const row of batch) rows.push(row)
  }
  return rows
}
