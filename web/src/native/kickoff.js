// nflverse gametime is Eastern Time, including daylight saving time.
export function kickoffUtc(day, time = '12:00') {
  const [year,month,date]=String(day).split('-').map(Number),[hour,minute]=String(time||'12:00').split(':').map(Number)
  const wall=Date.UTC(year,month-1,date,hour,minute)
  const parts=Object.fromEntries(new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',year:'numeric',month:'numeric',day:'numeric',hour:'numeric',minute:'numeric',hourCycle:'h23'}).formatToParts(new Date(wall)).map(part=>[part.type,part.value]))
  const offset=Date.UTC(Number(parts.year),Number(parts.month)-1,Number(parts.day),Number(parts.hour),Number(parts.minute))-wall
  return new Date(wall-offset).toISOString()
}
