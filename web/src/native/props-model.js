// Native inference for the saved binary XGBoost tree ensembles.
export function predictPropModel(model, features) {
  const learner = model.learner
  const names = learner.feature_names
  if (names.some(name => !(name in features))) throw new Error('Model feature mismatch')
  const base = Number(String(learner.learner_model_param.base_score).replace(/[\[\]]/g, ''))
  let margin = Math.log(base / (1 - base))
  for (const tree of learner.gradient_booster.model.trees) {
    let node = 0
    while (tree.left_children[node] !== -1) {
      const value = features[names[tree.split_indices[node]]]
      const left = value == null || Number.isNaN(value) ? tree.default_left[node] : Math.fround(value) < tree.split_conditions[node]
      node = left ? tree.left_children[node] : tree.right_children[node]
    }
    margin = Math.fround(margin + tree.split_conditions[node])
  }
  return 1 / (1 + Math.exp(-margin))
}

export const mean = (rows, key) => { const valid = rows.map(r => r[key]).filter(x => x != null && Number.isFinite(Number(x))); return valid.length ? valid.reduce((a,b) => a + Number(b), 0) / valid.length : 0 }
export function propFeatures(rows, stat, prop) {
  const result = { opponent_def_rank: 16, is_home: 1, days_rest: 7 }
  for (const n of [3,5,10]) result[`${stat}_L${n}`] = mean(rows.slice(0,n),stat)
  const auxiliary = prop.startsWith('passing') ? ['pass_tds','completions','attempts'] : prop.startsWith('rushing') ? ['rush_tds','rush_attempts'] : ['rec_tds','receptions','targets']
  for (const key of auxiliary) for (const n of prop.endsWith('_tds') ? [3,5,10] : [3,5]) result[`${key}_L${n}`] = mean(rows.slice(0,n),key)
  return result
}
export function modelTier(prop, average) {
  if (prop.startsWith('passing')) return average >= 280 ? 'elite_qb' : average >= 250 ? 'star_qb' : average >= 220 ? 'good_qb' : 'starter'
  if (prop.startsWith('rushing')) return average >= 80 ? 'elite_rb' : average >= 60 ? 'star_rb' : average >= 45 ? 'good_rb' : prop === 'rushing_yards' ? 'starter' : 'anytime'
  return average >= 55 ? 'star_wr' : average >= 40 ? 'good_wr' : prop === 'receiving_tds' ? 'anytime' : 'starter'
}
export function parlayMetrics(rows) {
  if (!rows.length) return null
  const probability = rows.reduce((p,r) => p * r.confidence,1)
  const decimal = 1 / probability
  const american = decimal >= 2 ? (decimal - 1) * 100 : -100 / (decimal - 1)
  return { probability, decimal, american, odds: `${american >= 0 ? '+' : ''}${american.toFixed(0)}`, edge: probability - 1 / decimal }
}
export function correlations(rows) {
  const warnings = [], groups = new Map(), players = new Map()
  for (const row of rows) { const key = `${row.team}|${row.opponent}`; groups.set(key,[...(groups.get(key) || []),row]); players.set(row.player_name,[...(players.get(row.player_name)||[]),row]) }
  for (const group of groups.values()) { const qb = group.find(r => r.prop_type === 'passing_yards'); if (group.length > 1 && qb?.recommendation === 'OVER') warnings.push(`QB ${qb.display_name} passing OVER may correlate with other OVERs in this game (${qb.team} vs ${qb.opponent})`) }
  const teams = [...new Set(rows.map(r=>r.team))], opponents = [...new Set(rows.map(r=>r.opponent))]
  if (teams.length === 2 && opponents.length === 2 && teams.every(t=>opponents.includes(t))) warnings.push('Legs contain opposing teams - outcomes may be negatively correlated')
  for (const group of players.values()) if (group.length > 1) warnings.push(`Multiple props for ${group[0].display_name} - outcomes are highly correlated`)
  return warnings
}
