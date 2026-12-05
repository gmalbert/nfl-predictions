import {createHash} from 'node:crypto'
import {createReadStream,createWriteStream} from 'node:fs'
import {mkdir,mkdtemp,rename,rm,stat} from 'node:fs/promises'
import path from 'node:path'
import {Readable,Transform} from 'node:stream'
import {pipeline} from 'node:stream/promises'

export const playArchive = Object.freeze({
  filename: 'nfl_play_by_play_historical.csv.gz',
  url: 'https://github.com/gmalbert/nfl-predictions/releases/download/pbp-2026-12-03/nfl_play_by_play_historical.csv.gz',
  size: 142195330,
  sha256: 'bc078d1d45411d450b2d2749d2830cc25fe4864ed2334754e906490c14741604',
})

async function matches(file,{size,sha256}) {
  let info
  try { info=await stat(file) } catch(error) {
    if(error.code==='ENOENT') return false
    throw error
  }
  if(!info.isFile()||info.size!==size) return false
  const hash=createHash('sha256')
  for await(const chunk of createReadStream(file)) hash.update(chunk)
  return hash.digest('hex')===sha256
}

export async function resolvePlayArchive({dataDir,cacheDir,spec=playArchive,fetcher=fetch}) {
  const local=path.join(dataDir,spec.filename)
  if(await matches(local,spec)) return local

  const directory=path.join(cacheDir,spec.sha256)
  const cached=path.join(directory,spec.filename)
  if(await matches(cached,spec)) return cached
  await mkdir(directory,{recursive:true})
  const tempDir=await mkdtemp(path.join(directory,'download-'))
  const temp=path.join(tempDir,spec.filename)

  try {
    const response=await fetcher(spec.url,{signal:AbortSignal.timeout(180_000)})
    if(!response.ok||!response.body) {
      await response.body?.cancel()
      throw new Error('HTTP '+response.status)
    }
    const hash=createHash('sha256')
    let size=0
    const verifySize=new Transform({
      transform(chunk,encoding,done) {
        size+=chunk.length
        if(size>spec.size) return done(new Error('Archive is larger than expected'))
        hash.update(chunk)
        done(null,chunk)
      }
    })
    await pipeline(Readable.fromWeb(response.body),verifySize,createWriteStream(temp))
    if(size!==spec.size||hash.digest('hex')!==spec.sha256) throw new Error('Archive failed size or SHA-256 verification')
    await rename(temp,cached)
    return cached
  } catch(error) {
    throw new Error('Could not prepare the pinned play-by-play archive from '+spec.url+
      '. Check that the release is published, or place a matching copy at '+local+
      '. '+error.message,{cause:error})
  } finally {
    await rm(tempDir,{recursive:true,force:true})
  }
}
