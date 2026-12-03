import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {parseCsv} from '../src/native/data.js'
import {engineerGames} from '../src/native/feature-engineering.js'
import {kickoffUtc} from '../src/native/kickoff.js'
test('schedule kickoff preserves the Eastern calendar date in summer and winter',()=>{
 assert.equal(kickoffUtc('2026-09-10','20:15'),'2026-09-11T00:15:00.000Z')
 assert.equal(kickoffUtc('2026-12-03','20:15'),'2026-12-04T01:15:00.000Z')
})
test('upcoming games retain missing scores and cannot affect subsequent team history',()=>{
 const base={season:2026,home_team:'BUF',away_team:'NE',spread_line:3,total_line:40,home_rest:7,away_rest:7}
 const rows=engineerGames([{...base,gameday:'2026-11-22',home_score:24,away_score:14},{...base,gameday:'2026-12-06',home_score:null,away_score:null},{...base,gameday:'2026-12-13',home_score:null,away_score:null}])
 assert.equal(rows[0].game_completed,true);assert.equal(rows[1].game_completed,false);assert.equal(rows[1].home_score,null);assert.equal(rows[2].homeTeamGamesPlayed,1);assert.equal(rows[2].homeTeamAvgScore,24)
})
test('published current-season snapshot covers the schedule and has finite probabilities',async()=>{
 const date=new Date(),year=date.getMonth()<2?date.getFullYear()-1:date.getFullYear()
 const predictions=parseCsv(await readFile(new URL('../../data_files/nfl_games_historical_with_predictions.csv',import.meta.url),'utf8')).filter(row=>row.season===year)
 const schedule=parseCsv(await readFile(new URL(`../../data_files/nfl_schedule_${year}.csv`,import.meta.url),'utf8'))
 assert.ok(predictions.length>0);assert.equal(predictions.length,schedule.length)
 for(const row of predictions)for(const key of ['prob_underdogWon','prob_underdogCovered','prob_overHit'])assert.ok(Number.isFinite(row[key])&&row[key]>=0&&row[key]<=1,`${row.game_id}: ${key}`)
 for(const row of predictions.filter(row=>row.game_completed===false)){assert.equal(row.home_score,null);assert.equal(row.moneyline_bet_return,null)}
})
