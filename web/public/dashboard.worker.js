import { loadPyodide } from '/static/runtime/pyodide.mjs'

const ROOT = '/dashboard'
const STATIC = '/static'
const origin = self.location.origin
const staged = new Set()
const installedWheels = new Set()
const packages = {
  home: ['scikit-learn', 'xgboost', 'pillow', 'requests', 'jinja2', 'tzdata'],
  historical: ['jinja2'],
  props: ['scikit-learn', 'xgboost', 'jinja2'],
  parlay: [],
  performance: ['packaging', 'jinja2', 'narwhals'],
}
const extras = { home: ['reportlab-'], performance: ['plotly-'] }
let runtime
let manifest
let bridge
let queue = Promise.resolve()

async function response(path, options = {}) {
  const result = await fetch(path, options)
  if (!result.ok || result.headers.get('content-type')?.includes('text/html')) {
    throw new Error(`Could not load ${path} (${result.status})`)
  }
  return result
}

async function file(relative, url, reload = false) {
  if (staged.has(relative) && !reload) return
  const bytes = new Uint8Array(await (await response(url, { cache: reload ? 'reload' : 'default' })).arrayBuffer())
  const target = `${ROOT}/${relative}`
  runtime.FS.mkdirTree(target.slice(0, target.lastIndexOf('/')))
  runtime.FS.writeFile(target, bytes)
  if (relative === 'data_files/nfl_games_historical_with_predictions.csv') {
    const mtime = manifest.predictionsModified * 1000
    runtime.FS.utime(target, mtime, mtime)
  }
  staged.add(relative)
}

async function initialize() {
  manifest = await (await response(`${STATIC}/manifest.json`)).json()
  runtime = await loadPyodide({ indexURL: `${origin}${STATIC}/runtime/` })
  await Promise.all([
    runtime.loadPackage('pandas'),
    ...manifest.common.map((name) => file(name, `${STATIC}/files/${name}`)),
  ])
  runtime.FS.chdir(ROOT)
  bridge = runtime.pyimport('dashboard_runtime')
}

async function stage(message) {
  const { page, event } = message
  const refresh = event?.id.startsWith('home:button:🔄 Refresh Data:')
  if (refresh) manifest = await (await response(`${STATIC}/manifest.json`, { cache: 'reload' })).json()
  const wheels = manifest.runtime.wheels.filter((wheel) => extras[page]?.some((prefix) => wheel.startsWith(prefix)))
  await Promise.all([
    runtime.loadPackage(packages[page]),
    ...(page === 'home' && message.query.run_pipeline ? [runtime.loadPackage('lightgbm')] : []),
    ...wheels.map((wheel) => file(`wheels/${wheel}`, `${STATIC}/runtime/${wheel}`)),
    ...manifest[page].map((name) => file(name, `${STATIC}/files/${name}`, refresh)),
    ...(page === 'historical' ? [file('plays/sample.tsv.gz', `${STATIC}/plays/sample.dat`)] : []),
    ...(event?.id.startsWith('historical:button:Load full historical play-by-play data:')
      ? manifest.plays.map((name) => file(`plays/${name.replace(/\.dat$/, '.tsv.gz')}`, `${STATIC}/plays/${name}`)) : []),
  ])
  for (const wheel of wheels) {
    if (installedWheels.has(wheel)) continue
    runtime.globals.set('wheel_to_install', wheel)
    runtime.runPython(`
import sys
from zipfile import ZipFile
with ZipFile('wheels/' + wheel_to_install) as archive:
    archive.extractall('${ROOT}/vendor')
if '${ROOT}/vendor' not in sys.path:
    sys.path.insert(0, '${ROOT}/vendor')
del wheel_to_install
`)
    installedWheels.add(wheel)
  }
}

self.onmessage = ({ data: message }) => {
  queue = queue.then(async () => {
    if (message.type === 'download') {
      const contents = bridge.UI.download(message.key)
      self.postMessage({ type: 'download', contents, request: message.request })
      return
    }
    if (!bridge) await initialize()
    await stage(message)
    const result = bridge.render(message.page, JSON.stringify(message.query), origin, JSON.stringify(message.event ?? {}))
    self.postMessage({ type: 'render', request: message.request, result: JSON.parse(result) })
  }).catch((error) => {
    console.error(error)
    self.postMessage({ type: 'error', request: message.request, message: error.message })
  })
}
