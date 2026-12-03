import { useEffect, useId, useMemo, useRef, useState } from 'react'
import DOMPurify from 'dompurify'
import { marked } from 'marked'

export function Markdown({ body, raw = false }) {
  const content = useMemo(() => {
    const source = raw && body.trimStart().startsWith('<') ? body : marked.parse(body, { gfm: true })
    return DOMPurify.sanitize(`<div>${source}</div>`, {
      ADD_ATTR: ['target', 'download'],
      ADD_TAGS: raw ? ['style'] : [],
      ...(raw ? {} : { FORBID_TAGS: ['style'], FORBID_ATTR: ['style'] }),
    })
  }, [body, raw])
  return <div className="markdown" dangerouslySetInnerHTML={{ __html: content }} />
}

function Tabs({ node, actions }) {
  const [active, setActive] = useState(0)
  const uid = useId()
  const selected = Math.min(active, node.children.length - 1)
  return <div className="tabs">
    <div className="tab-list" role="tablist">
      {node.children.map((tab, index) => <button key={tab.label} id={`${uid}-${index}`} role="tab"
        aria-selected={index === selected} aria-controls={`${uid}-panel`} tabIndex={index === selected ? 0 : -1}
        onClick={() => setActive(index)} onKeyDown={(event) => {
          if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
          event.preventDefault()
          const last = node.children.length - 1
          const next = event.key === 'Home' ? 0 : event.key === 'End' ? last :
            (index + (event.key === 'ArrowRight' ? 1 : last)) % (last + 1)
          setActive(next)
          document.getElementById(`${uid}-${next}`)?.focus()
        }}>{tab.label}</button>)}
    </div>
    {selected >= 0 && <div role="tabpanel" id={`${uid}-panel`} aria-labelledby={`${uid}-${selected}`}>
      <Nodes key={selected} nodes={node.children[selected].children} actions={actions} />
    </div>}
  </div>
}

function Expander({ node, actions }) {
  const [open, setOpen] = useState(node.expanded)
  return <details className="expander" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>{node.label}</summary>
    {open && <Nodes nodes={node.children} actions={actions} />}
  </details>
}

export function Plot({ figure }) {
  const host = useRef(null)
  const [failure, setFailure] = useState(null)
  useEffect(() => {
    let plot
    let active = true
    const target = host.current
    import('plotly.js-dist-min').then(async ({ default: library }) => {
      if (!active) return
      plot = library
      const layout = { margin: { t: 45, r: 25, b: 52, l: 62 }, ...figure.layout, autosize: true }
      await plot.react(target, figure.data, layout, { responsive: true, displaylogo: false })
    }).catch((err) => { if (active) setFailure(err.message) })
    return () => { active = false; plot?.purge(target) }
  }, [figure])
  return failure ? <div role="alert">{failure}</div> : <div className="plot" ref={host} />
}

function formatCell(value, config) {
  if (value == null) return ''
  if (config?.kind === 'CheckboxColumn') return <span role="img" aria-label={value ? 'Yes' : 'No'} className={`table-checkbox ${value ? 'checked' : ''}`}>{value ? '✓' : ''}</span>
  const format = config?.format
  if (config?.kind === 'DateColumn' && format === 'MM/DD/YYYY' && typeof value === 'string') {
    const [year, month, day] = value.slice(0, 10).split('-')
    if (day) return `${month}/${day}/${year}`
  }
  if (typeof value !== 'number') return String(value)
  if (format === '%d') return String(Math.trunc(value))
  const decimal = format?.match(/^(\$)?%?\.(\d+)(f(?:%%)?|%)$/)
  if (decimal) {
    const [, dollar, places, unit] = decimal
    return `${dollar ?? ''}${(unit === '%' ? value * 100 : value).toFixed(Number(places))}${unit.endsWith('%') ? '%' : ''}`
  }
  return String(Number(value.toPrecision(10)))
}

export function DataTable({ node }) {
  const [sort, setSort] = useState(null)
  const [limit, setLimit] = useState(200)
  const [search, setSearch] = useState('')
  const [searching, setSearching] = useState(false)
  const [full, setFull] = useState(false)
  const widths = useMemo(() => new Map(node.styles.map(([row, column, style]) => [
    `${row}:${column}`, Object.fromEntries(Object.entries(style).map(([name, v]) => [name.replace(/-([a-z])/g, (_, c) => c.toUpperCase()), v])),
  ])), [node.styles])
  const columns = (node.order ?? node.columns).map((name) => [name, node.columns.indexOf(name), node.config[name]])
    .filter(([name, index]) => index >= 0 && node.config[name] !== null)
  const rows = useMemo(() => {
    const entries = node.rows.map((row, index) => ({ row, index })).filter(({ row }) => !search || row.some((v) => String(v ?? '').toLocaleLowerCase().includes(search.toLocaleLowerCase())))
    if (!sort) return entries
    return entries.sort((a, b) => {
      const x = sort.column === -1 ? node.indexes[a.index] : a.row[sort.column]
      const y = sort.column === -1 ? node.indexes[b.index] : b.row[sort.column]
      if (x == null || y == null) return Number(x == null) - Number(y == null)
      return sort.direction * (typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y), undefined, { numeric: true }))
    })
  }, [node.rows, node.indexes, sort, search])
  const toggleSort = (column) => setSort((previous) => ({ column, direction: previous?.column === column ? -previous.direction : 1 }))
  const header = (name, index, config) => <th key={`${name}:${index}`} scope="col" title={config?.help}
    aria-sort={sort?.column === index ? (sort.direction === 1 ? 'ascending' : 'descending') : 'none'}
    className={config?.width ? `table-${config.width}` : ''}>
    {node.fixed ? name : <button type="button" onClick={() => toggleSort(index)}>{name}{sort?.column === index ? (sort.direction === 1 ? ' ↑' : ' ↓') : ''}</button>}
  </th>
  const grid = <div className="table-frame">
    {!node.fixed && <div className="table-tools">
      {searching && <input aria-label="Search this table" type="search" value={search} onChange={(event) => { setLimit(200); setSearch(event.target.value) }} />}
      <button title="Search table" aria-label="Search table" onClick={() => { setSearching(!searching); setSearch('') }}>⌕</button>
      <button title={full ? 'Close full table' : 'Expand table'} aria-label={full ? 'Close full table' : 'Expand table'} onClick={() => setFull(!full)}>{full ? '×' : '⛶'}</button>
    </div>}
    <div className="table-scroll" style={{ maxHeight: full ? '82vh' : typeof node.height === 'number' ? node.height : 440 }}
      onScroll={(event) => {
        const { scrollTop, clientHeight, scrollHeight } = event.currentTarget
        if (scrollHeight - scrollTop - clientHeight < 250 && limit < rows.length) setLimit(limit + 200)
      }}>
      <table>
        <thead><tr>{node.indexes.length > 0 && header('', -1)}{columns.map(([name, index, config]) => header(typeof config === 'string' ? config : config?.label ?? name.replace(/([a-z])([A-Z])/g, '$1 $2').replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase()), index, config))}</tr></thead>
        <tbody>{rows.slice(0, limit).map(({ row, index }) => <tr key={index}>
          {node.indexes.length > 0 && <td className="table-index">{node.indexes[index]}</td>}
          {columns.map(([, column, config]) => <td key={column} style={widths.get(`${index}:${column}`)}
            className={typeof row[column] === 'number' || config?.kind === 'CheckboxColumn' ? 'table-number' : ''}>
            {formatCell(row[column], config)}
          </td>)}
        </tr>)}</tbody>
      </table>
      {rows.length > limit && <button className="table-more" onClick={() => setLimit(limit + 200)}>Show more rows</button>}
    </div>
  </div>
  return full ? <div className="table-overlay" role="dialog" aria-modal="true" aria-label="Expanded table" onKeyDown={(event) => { if (event.key === 'Escape') setFull(false) }}>{grid}</div> : grid
}

function MultiSelect({ node, change }) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const uid = useId()
  const input = useRef(null)
  const included = node.value ?? []
  const atLimit = node.max_selections != null && included.length >= node.max_selections
  const remaining = node.options.map((label, index) => ({ label, index }))
    .filter(({ label, index }) => !included.includes(index) && label.toLocaleLowerCase().includes(query.toLocaleLowerCase()))
  function choose(index) {
    if (atLimit) return
    change([...included, index])
    setQuery('')
    input.current?.focus()
  }
  return <div className="widget" onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false) }}>
    <label htmlFor={uid} title={node.help}>{node.label}</label>
    <div className="multi-input">
      {included.map((index) => <button className="chip" key={index} aria-label={`Remove ${node.options[index]}`} onClick={() => change(included.filter((value) => value !== index))}>{node.options[index]} ×</button>)}
      <input ref={input} id={uid} role="combobox" aria-expanded={open} aria-controls={`${uid}-options`} autoComplete="off"
        value={query} disabled={node.disabled} placeholder={included.length ? '' : node.placeholder ?? 'Choose options'}
        onFocus={() => setOpen(true)} onChange={(event) => { setQuery(event.target.value); setOpen(true) }}
        onKeyDown={(event) => {
          if (event.key === 'Escape') setOpen(false)
          if (event.key === 'Enter' && remaining.length) { event.preventDefault(); choose(remaining[0].index) }
          if (event.key === 'ArrowDown') document.getElementById(`${uid}-options`)?.querySelector('button')?.focus()
        }} />
      <button className="multi-toggle" aria-label={`Show ${node.label} options`} onClick={() => { if (!open) input.current?.focus(); setOpen(!open) }}>⌄</button>
    </div>
    {open && <div className="multi-options" id={`${uid}-options`} role="listbox" aria-label={node.label}>
      {(remaining.length === 0 || atLimit) && <span>{atLimit ? `Maximum of ${node.max_selections} options selected` : 'No options'}</span>}
      {!atLimit && remaining.slice(0, 150).map(({ label, index }) => <button key={index} role="option" aria-selected={false}
        onClick={() => choose(index)} onKeyDown={(event) => {
          if (event.key === 'ArrowDown') event.currentTarget.nextElementSibling?.focus()
          if (event.key === 'ArrowUp') (event.currentTarget.previousElementSibling ?? input.current)?.focus()
          if (event.key === 'Escape') { input.current?.focus(); setOpen(false) }
        }}>{label}</button>)}
    </div>}
  </div>
}

function Widget({ node, actions }) {
  const uid = useId()
  const [draft, setDraft] = useState(node.value)
  useEffect(() => { setDraft(node.value) }, [node.value])
  const change = (value, delay) => { setDraft(value); actions.event(node.id, value, node.label, delay) }
  const properties = { id: uid, disabled: node.disabled, placeholder: node.placeholder }
  if (node.kind === 'multiselect') return <MultiSelect node={{ ...node, value: draft }} change={change} />
  if (node.kind === 'checkbox') return <label className="check" title={node.help}><input type="checkbox" checked={!!draft}
    disabled={node.disabled} onChange={(event) => change(event.target.checked)} />{node.label}</label>
  if (node.kind === 'radio') return <fieldset className={`widget radio ${node.horizontal ? 'horizontal' : ''}`}>
    <legend title={node.help}>{node.label}</legend>
    {node.options.map((option, index) => <label className="check" key={index}><input type="radio" name={uid}
      disabled={node.disabled} checked={draft === index} onChange={() => change(index)} />{option}</label>)}
  </fieldset>
  if (['slider', 'range'].includes(node.kind)) {
    const values = node.kind === 'range' ? draft ?? node.value : [draft]
    const step = node.step ?? (Number.isInteger(node.min) && Number.isInteger(node.max) ? 1 : 0.01)
    return <fieldset className="widget slider">
      <legend title={node.help}>{node.label}</legend>
      <div className="slider-track">
        <div className="slider-value">{values[0]}{values.length > 1 ? ` – ${values[1]}` : ''}</div>
        {values.map((item, index) => <input key={index} type="range" aria-label={values.length === 1 ? node.label : `${node.label} ${index ? 'maximum' : 'minimum'}`}
          min={node.min} max={node.max} step={step} value={item} disabled={node.disabled || node.min === node.max}
          onChange={(event) => {
            const next = Number(event.target.value)
            if (values.length === 1) change(next, 150)
            else change(index === 0 ? [Math.min(next, values[1]), values[1]] : [values[0], Math.max(next, values[0])], 150)
          }} />)}
      </div>
      <div className="scale"><span>{node.min}</span><span>{node.max}</span></div>
    </fieldset>
  }
  const commit = () => {
    if (draft === node.value) return
    if (node.kind === 'number') {
      if (draft === '' || !Number.isFinite(Number(draft))) { setDraft(node.value); return }
      change(Number(draft))
    } else change(draft)
  }
  const step = node.step ?? 1
  return <div className="widget">
    <label htmlFor={uid} title={node.help}>{node.label}</label>
    {node.kind === 'select' ? <select {...properties} value={draft ?? ''} onChange={(event) => change(event.target.value === '' ? null : Number(event.target.value))}>
      {draft == null && <option value="">{node.placeholder ?? 'Choose an option'}</option>}
      {node.options.map((option, index) => <option key={index} value={index}>{option}</option>)}
    </select> : node.kind === 'textarea' ? <textarea {...properties} value={draft ?? ''} onChange={(event) => setDraft(event.target.value)} onBlur={commit} /> :
      <div className={node.kind === 'number' ? 'number-input' : undefined}>
        <input {...properties} type={node.kind} value={draft ?? ''} min={node.min} max={node.max} step={node.step}
          onChange={(event) => {
            setDraft(event.target.value)
            if (node.kind === 'text') actions.event(node.id, event.target.value, node.label, 280)
          }} onBlur={node.kind === 'number' ? commit : undefined} onKeyDown={(event) => { if (event.key === 'Enter') commit() }} />
        {node.kind === 'number' && <>
          <button aria-label={`Decrease ${node.label}`} disabled={node.disabled || (node.min != null && Number(draft) <= node.min)} onClick={() => change(Number(draft) - step)}>−</button>
          <button aria-label={`Increase ${node.label}`} disabled={node.disabled || (node.max != null && Number(draft) >= node.max)} onClick={() => change(Number(draft) + step)}>＋</button>
        </>}
      </div>}
  </div>
}

function Toast({ node }) {
  const [visible, setVisible] = useState(true)
  useEffect(() => { const timer = setTimeout(() => setVisible(false), 4500); return () => clearTimeout(timer) }, [])
  return visible && <div className="toast" role="status">
    {node.icon && <span aria-hidden="true">{node.icon}</span>}
    <Markdown body={node.body} />
    <button aria-label="Dismiss notification" onClick={() => setVisible(false)}>×</button>
  </div>
}

function View({ node, actions }) {
  switch (node.type) {
    case 'markdown': return <Markdown body={node.body} raw={node.html} />
    case 'heading': {
      const Heading = `h${node.level}`
      return <Heading>{node.body}</Heading>
    }
    case 'caption': return <div className="caption"><Markdown body={node.body} /></div>
    case 'alert': return <div className={`alert ${node.tone}`} role={node.tone === 'error' ? 'alert' : undefined}><Markdown body={node.body} /></div>
    case 'toast': return <Toast node={node} />
    case 'code': return <pre>{node.body}</pre>
    case 'divider': return <hr />
    case 'metric': return <div className="metric" title={node.help}>{node.visibility === 'visible' && <span>{node.label}</span>}<strong>{node.value}</strong>
      {node.delta && <small className={node.deltaColor === 'off' ? '' : node.delta.startsWith('-') === (node.deltaColor !== 'inverse') ? 'negative' : 'positive'}>{node.delta}</small>}
    </div>
    case 'columns': return <div className={`columns ${node.align}`} style={{ gridTemplateColumns: node.widths.map((width) => `minmax(0, ${width}fr)`).join(' ') }}>
      <Nodes nodes={node.children} actions={actions} />
    </div>
    case 'group': return node.children?.length ? <div className="stack"><Nodes nodes={node.children} actions={actions} /></div> : null
    case 'tabs': return <Tabs node={node} actions={actions} />
    case 'expander': return <Expander node={node} actions={actions} />
    case 'plot': return <Plot figure={node.figure} />
    case 'table': return <DataTable node={node} />
    case 'widget': return <Widget node={node} actions={actions} />
    case 'button': return <button className={`button ${node.primary ? 'primary' : ''} ${node.width === 'stretch' ? 'stretch' : ''}`}
      disabled={node.disabled} title={node.help} onClick={() => actions.event(node.id, true, node.label)}>{node.label}</button>
    case 'download': return <button className={`button ${node.icon ? 'export' : ''}`} onClick={() => actions.download(node)}>
      {node.icon && <img src={node.icon} alt="" />}{node.label}</button>
    case 'image': return <img className="image" src={node.url} alt={node.alt} width={node.width} />
    case 'progress': return <label>{node.text}<progress max="100" value={node.value} /></label>
    case 'iframe': return <iframe title="Dashboard content" sandbox="" srcDoc={node.html} height={node.height} />
    default: return null
  }
}

export function Nodes({ nodes, actions }) {
  return nodes?.map((node, index) => <View key={node.id ?? `${node.type}:${node.label ?? ''}:${index}`} node={node} actions={actions} />)
}
